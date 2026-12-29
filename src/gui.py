import ctypes
import json
import os
import queue
import subprocess
import sys
import tempfile
import threading
import tkinter as tk
from pathlib import Path
from tkinter import filedialog, messagebox, ttk
from typing import Optional

import yaml

from . import history
from .batch import EVENT_PREFIX
from .lexicon import load_hotwords
from .settings import PRESETS
from .workspace import TaskWorkspace

TOOL_ROOT = Path(__file__).resolve().parent.parent
CONFIG_PATH = TOOL_ROOT / "config" / "settings.yaml"

LANG_CHOICES = [
    ("ja", "日语 (ja)"),
    ("zh", "中文 (zh)"),
    ("en", "英语 (en)"),
    ("auto", "自动检测 (auto)"),
]
MODEL_CHOICES = ["large-v3-turbo", "large-v3", "medium", "small"]
DEVICE_CHOICES = ["auto", "cuda", "cpu"]
ENHANCED_PRESETS = {"asmr_plus", "accurate"}


def _lexicon_path(name: str) -> str:
    """Resolve YAML paths before passing them to the CLI in its own working directory."""
    if not name:
        return ""
    return str(CONFIG_PATH.parent / Path(name).expanduser())


def progress_from_line(line: str) -> tuple[float, str, str] | None:
    """Return overall percentage, completed count and status, leaving normal logs intact."""
    if not line.startswith(EVENT_PREFIX):
        return None
    try:
        event = json.loads(line[len(EVENT_PREFIX):])
        index, total = event["index"], event["total"]
        fraction = float(event["fraction"])
        if type(index) is not int or type(total) is not int or not 1 <= index <= total:
            return None
        if not 0 <= fraction <= 1:
            return None
        percent = (index - 1 + fraction) / total * 100
        count = f"{index if fraction == 1 else index - 1} / {total}"
        if total == 1 and fraction < 1:
            count = f"{percent:.1f}%"
        status = f"{event['status']} [{index}/{total}]"
        if event.get("detail"):
            status += f" · {event['detail']}"
        batch_index, batch_total = event.get("batch_index", 1), event.get("batch_total", 1)
        if type(batch_index) is not int or type(batch_total) is not int or not 1 <= batch_index <= batch_total:
            return None
        if batch_total > 1:
            percent = ((batch_index - 1) * 100 + percent) / batch_total
            count = f"{percent:.1f}%"
            status = f"队列 {batch_index}/{batch_total} · {status}"
        return percent, count, f"{status} · {event['name']}"
    except (KeyError, TypeError, ValueError, OverflowError):
        return None


def enable_high_dpi() -> None:
    if sys.platform == "win32":
        try:
            ctypes.windll.shcore.SetProcessDpiAwareness(1)
        except Exception:
            try:
                ctypes.windll.user32.SetProcessDPIAware()
            except Exception:
                pass


def load_yaml_config() -> dict:
    if CONFIG_PATH.is_file():
        with CONFIG_PATH.open("r", encoding="utf-8") as f:
            return yaml.safe_load(f) or {}
    return {}


def save_yaml_config(cfg: dict) -> None:
    from .storage import write_atomic

    write_atomic(CONFIG_PATH, yaml.safe_dump(cfg, allow_unicode=True, sort_keys=False))


class Voice2TextApp:
    def __init__(self, root: tk.Tk):
        self.root = root
        self.root.title("voice2text — 本地离线广播剧批量转录工具")

        self.cfg = load_yaml_config()
        self.proc: Optional[subprocess.Popen] = None
        self.log_queue: queue.Queue = queue.Queue()
        self.is_running = False
        self._cancelled = False

        self._closing = False
        self._setup_style()
        self._init_vars()
        self._build_ui()

        # 用实际控件尺寸适配 Windows 缩放，日志区吸收剩余空间。
        self.root.update_idletasks()
        width = max(790, self.root.winfo_reqwidth())
        height = max(585, self.root.winfo_reqheight())
        self.root.minsize(width, height)
        self.root.geometry(f"{max(930, width)}x{max(705, height)}")

        self.root.protocol("WM_DELETE_WINDOW", self._on_close)
        self.root.after(80, self._poll_queue)

    def _setup_style(self) -> None:
        style = ttk.Style(self.root)
        for theme in ("vista", "xpnative", "clam"):
            if theme in style.theme_names():
                style.theme_use(theme)
                break
        default_font = ("Microsoft YaHei UI", 9)
        self.root.option_add("*Font", default_font)
        style.configure("Title.TLabel", font=("Microsoft YaHei UI", 12, "bold"))
        style.configure("Sub.TLabel", font=("Microsoft YaHei UI", 9), foreground="#555555")
        style.configure("Accent.TButton", font=("Microsoft YaHei UI", 9, "bold"), padding=(12, 5))
        style.configure("TButton", padding=(8, 4))
        style.configure("TLabelframe.Label", font=("Microsoft YaHei UI", 9, "bold"))

    def _init_vars(self) -> None:
        self.workspace = None
        self.btn_pause = None
        self._pause_state = "running"
        self._run_id = ""
        self._batch_position = 0
        model_cfg = self.cfg.get("model", {})
        trans_cfg = self.cfg.get("transcription", {})
        audio_cfg = self.cfg.get("audio", {})
        out_cfg = self.cfg.get("output", {})

        self.var_target = tk.StringVar(value="")
        self.var_model = tk.StringVar(value=model_cfg.get("name", "large-v3-turbo"))
        self.var_device = tk.StringVar(value=model_cfg.get("device", "auto"))
        self.var_preset = tk.StringVar(value=PRESETS.get(self.cfg.get("preset"), PRESETS["custom"]))
        enhanced = self._selected_preset() in ENHANCED_PRESETS
        self.var_stable = tk.BooleanVar(value=trans_cfg.get("stable_decode", enhanced))
        self.var_retry = tk.BooleanVar(value=trans_cfg.get("retry_low_confidence", enhanced))
        self.var_lexicon = tk.StringVar(value=_lexicon_path(self.cfg.get("lexicon_file", "")))

        lang_code = trans_cfg.get("language", "ja")
        lang_label = next((lbl for code, lbl in LANG_CHOICES if code == lang_code), LANG_CHOICES[0][1])
        self.var_lang = tk.StringVar(value=lang_label)

        self.var_lrc = tk.BooleanVar(value=bool(out_cfg.get("write_lrc", True)))
        self.var_srt = tk.BooleanVar(value=bool(out_cfg.get("write_srt", True)))
        self.var_txt = tk.BooleanVar(value=bool(out_cfg.get("write_txt", False)))
        self.var_combined = tk.BooleanVar(value=bool(out_cfg.get("write_combined_txt", False)))
        self.var_review = tk.BooleanVar(value=bool(out_cfg.get("write_review", False)))
        self.var_diagnostics = tk.BooleanVar(value=bool(out_cfg.get("write_diagnostics", False)))
        self.var_smart_split = tk.BooleanVar(value=bool(self.cfg.get("quality", {}).get("smart_split", True)))
        self.var_skip = tk.BooleanVar(value=bool(out_cfg.get("skip_existing", True)))
        self.var_norm = tk.BooleanVar(value=bool(audio_cfg.get("normalize_loudness", True)))

        self.var_status = tk.StringVar(value="就绪 · 可添加多个音频或文件夹，按队列顺序处理")
        self.var_progress_text = tk.StringVar(value="0 / 0")

    def _build_ui(self) -> None:
        body = ttk.Frame(self.root, padding=12)
        body.pack(fill=tk.BOTH, expand=True)
        header = ttk.Frame(body)
        header.pack(fill=tk.X, pady=(0, 8))
        ttk.Label(header, text="voice2text  离线语音转录", style="Title.TLabel").pack(side=tk.LEFT)
        self.btn_pack = ttk.Button(header, text="打包迁移版", command=self._start_repack)
        self.btn_pack.pack(side=tk.RIGHT)
        self.btn_save = ttk.Button(header, text="保存默认设置", command=self._save_settings)
        self.btn_save.pack(side=tk.RIGHT, padx=8)
        ttk.Button(header, text="打开字幕校对…", command=lambda: self.workspace.open_file()).pack(side=tk.RIGHT)

        options = ttk.LabelFrame(body, text="识别与输出", padding=(10, 6))
        options.pack(fill=tk.X, pady=(0, 10))
        model = ttk.Frame(options)
        model.pack(fill=tk.X, pady=(0, 6))
        self.settings_controls = []
        for label, var, items, width in (
            ("语言", self.var_lang, [name for _, name in LANG_CHOICES], 14),
            ("模型", self.var_model, MODEL_CHOICES, 17),
            ("设备", self.var_device, DEVICE_CHOICES, 7),
            ("预设", self.var_preset, list(PRESETS.values()), 18),
        ):
            ttk.Label(model, text=label).pack(side=tk.LEFT)
            combo = ttk.Combobox(model, textvariable=var, values=items, state="readonly", width=width)
            combo.pack(side=tk.LEFT, padx=(4, 12))
            if var is self.var_preset:
                combo.bind("<<ComboboxSelected>>", self._on_preset_changed)
            self.settings_controls.append(combo)

        for choices in (
            [(name, var) for _, name, var in self._formats()],
            [("智能断句", self.var_smart_split), ("轻声响度归一化", self.var_norm),
             ("稳定解码", self.var_stable), ("局部复识", self.var_retry),
             ("跳过已有文件，仅补缺失格式", self.var_skip)],
        ):
            row = ttk.Frame(options)
            row.pack(fill=tk.X, pady=2)
            for label, var in choices:
                check = ttk.Checkbutton(row, text=label, variable=var)
                check.pack(side=tk.LEFT, padx=(0, 16))
                self.settings_controls.append(check)

        lexicon = ttk.Frame(options)
        lexicon.pack(fill=tk.X, pady=(4, 0))
        ttk.Label(lexicon, text="自定义词表（可选）").pack(side=tk.LEFT)
        path = ttk.Entry(lexicon, textvariable=self.var_lexicon, state="readonly", width=18)
        path.pack(side=tk.LEFT, fill=tk.X, expand=True, padx=6)
        choose = ttk.Button(lexicon, text="选择词表…", command=self._choose_lexicon, width=0)
        choose.pack(side=tk.LEFT, padx=(0, 6))
        clear = ttk.Button(lexicon, text="清除", command=lambda: self.var_lexicon.set(""), width=0)
        clear.pack(side=tk.LEFT)
        self.settings_controls.extend((path, choose, clear))

        footer = ttk.Frame(body)
        footer.pack(side=tk.BOTTOM, fill=tk.X, pady=(10, 0))
        self.btn_start = ttk.Button(footer, text="开始转录", style="Accent.TButton", command=self._start_job)
        self.btn_reexport = ttk.Button(footer, text="从缓存重导", command=lambda: self._start_job(reexport=True))
        self.btn_pause = ttk.Button(footer, text="暂停", command=self._toggle_pause, state=tk.DISABLED)
        self.btn_stop = ttk.Button(footer, text="停止", command=self._stop_job, state=tk.DISABLED)
        ttk.Label(footer, textvariable=self.var_status, width=1, style="Sub.TLabel").pack(
            side=tk.BOTTOM, fill=tk.X, pady=(6, 0))
        for btn in (self.btn_start, self.btn_reexport, self.btn_pause, self.btn_stop):
            btn.pack(side=tk.LEFT, padx=(0, 7))
        ttk.Label(footer, textvariable=self.var_progress_text, width=9, anchor="e").pack(side=tk.RIGHT)
        self.pbar = ttk.Progressbar(footer, mode="determinate", maximum=100)
        self.pbar.pack(side=tk.LEFT, fill=tk.X, expand=True, padx=5)

        self.workspace = TaskWorkspace(body, TOOL_ROOT / "logs", self.var_target, self._apply_options)
        self.workspace.pack(fill=tk.BOTH, expand=True)
        self.txt_log = self.workspace.log

    def _apply_options(self, saved: dict) -> None:
        self.var_lang.set(dict(LANG_CHOICES).get(saved.get("language"), self.var_lang.get()))
        self.var_model.set(saved.get("model", self.var_model.get()))
        self.var_device.set(saved.get("device", self.var_device.get()))
        self.var_preset.set(PRESETS.get(saved.get("preset"), PRESETS["custom"]))
        self.var_norm.set(saved.get("normalize", True))
        self.var_smart_split.set(saved.get("smart_split", True))
        # Older runs only retried under the accurate preset and used no local word list.
        self.var_stable.set(saved.get("stable_decode", False))
        self.var_retry.set(saved.get("retry_low_confidence", saved.get("preset") == "accurate"))
        self.var_lexicon.set(_lexicon_path(saved.get("lexicon_file", "")))
        self.var_skip.set(True)
        if saved.get("formats"):
            for flag, _, var in self._formats():
                key = "write_combined_txt" if flag == "combined" else "write_" + flag
                var.set(key in saved["formats"])
        self.var_status.set("已恢复任务与界面设置 · 默认保留已有文件，点击开始后执行")

    def _selected_lang_code(self) -> str:
        sel = self.var_lang.get()
        for code, lbl in LANG_CHOICES:
            if lbl == sel:
                return code
        return "ja"

    def _selected_preset(self) -> str:
        return next((key for key, label in PRESETS.items() if label == self.var_preset.get()), "custom")

    def _on_preset_changed(self, _event) -> None:
        preset = self._selected_preset()
        if preset in ("asmr", "asmr_plus"):
            self.var_norm.set(True)
        custom = self.cfg.get("transcription", {}) if preset == "custom" else {}
        self.var_stable.set(custom.get("stable_decode", preset in ENHANCED_PRESETS))
        self.var_retry.set(custom.get("retry_low_confidence", preset in ENHANCED_PRESETS))

    def _choose_lexicon(self) -> None:
        name = filedialog.askopenfilename(parent=self.root, title="选择 UTF-8 词表，每行一个词或短语",
                                          filetypes=[("词表", "*.txt"), ("所有文件", "*.*")])
        if not name:
            return
        path = Path(name)
        try:
            if not load_hotwords(path):
                raise ValueError("词表中没有可用词条，请每行填写一个词或短语。")
        except (OSError, ValueError) as exc:
            messagebox.showerror("无法使用词表", str(exc), parent=self.root)
            return
        self.var_lexicon.set(str(path))

    def _formats(self):
        return (
            ("lrc", "LRC 歌词", self.var_lrc),
            ("srt", "SRT 字幕", self.var_srt),
            ("txt", "单轨 TXT", self.var_txt),
            ("combined", "合集 TXT", self.var_combined),
            ("review", "待校对清单", self.var_review),
            ("diagnostics", "转录检查", self.var_diagnostics),
        )

    def _save_settings(self) -> None:
        if not any(var.get() for _, _, var in self._formats()):
            messagebox.showwarning("未选择输出格式", "请至少勾选一种输出格式。")
            return
        self.cfg["preset"] = self._selected_preset()
        self.cfg.setdefault("quality", {})["smart_split"] = self.var_smart_split.get()
        self.cfg.setdefault("model", {})["name"] = self.var_model.get()
        self.cfg["model"]["device"] = self.var_device.get()
        self.cfg.setdefault("transcription", {})["language"] = self._selected_lang_code()
        self.cfg["transcription"]["stable_decode"] = self.var_stable.get()
        self.cfg["transcription"]["retry_low_confidence"] = self.var_retry.get()
        self.cfg["lexicon_file"] = self.var_lexicon.get()
        self.cfg.setdefault("audio", {})["normalize_loudness"] = self.var_norm.get()
        out = self.cfg.setdefault("output", {})
        out["write_lrc"] = self.var_lrc.get()
        out["write_srt"] = self.var_srt.get()
        out["write_txt"] = self.var_txt.get()
        out["write_combined_txt"] = self.var_combined.get()
        out["write_review"] = self.var_review.get()
        out["write_diagnostics"] = self.var_diagnostics.get()
        out["skip_existing"] = self.var_skip.get()
        try:
            save_yaml_config(self.cfg)
        except OSError as exc:
            messagebox.showerror("保存失败", str(exc))
            return
        self._append_log(f"已保存默认配置到: {CONFIG_PATH}\n")
        messagebox.showinfo("已保存", "当前选项已保存为默认配置（config/settings.yaml）。")

    def _append_log(self, text: str) -> None:
        self.txt_log.configure(state=tk.NORMAL)
        self.txt_log.insert(tk.END, text)
        self.txt_log.see(tk.END)
        self.txt_log.configure(state=tk.DISABLED)

    def _start_job(self, reexport: bool = False) -> None:
        if self.is_running:
            return
        if self.workspace:
            if not self.workspace.take_pending():
                return
            targets = list(self.workspace.paths)
        else:
            target = self.var_target.get().strip().strip('"').strip("'")
            targets = [Path(target).resolve()] if target else []
        if not targets:
            messagebox.showwarning("队列为空", "请先在任务队列中添加音频或文件夹。")
            return
        if len(targets) == 1 and not targets[0].exists():
            messagebox.showerror("路径不存在", f"找不到指定路径：\n{targets[0]}")
            return
        summary = str(targets[0]) if len(targets) == 1 else f"队列中的 {len(targets)} 项"
        selected = [label for _, label, var in self._formats() if var.get()]
        if not selected:
            messagebox.showwarning("未选择输出格式", "请至少勾选一种输出格式。")
            return

        mode = "--skip-existing" if self.var_skip.get() else "--force"
        if reexport:
            mode = "--reexport"
        if mode != "--skip-existing":
            action = (
                "仅使用匹配的转录缓存重新导出，无需加载模型。"
                if reexport else "将重新识别所选音频。"
            )
            if not messagebox.askyesno(
                "确认覆盖所选格式",
                f"{action}\n\n{summary}\n\n将覆盖已有的{'、'.join(selected)}，手工修改会丢失。继续吗？",
                default=messagebox.NO,
            ):
                return

        args = [
            "src.cli", *map(str, targets), "--gui-events", "--control-stdin", mode,
            "--preset", self._selected_preset(),
            "--model", self.var_model.get(),
            "--language", self._selected_lang_code(),
            "--device", self.var_device.get(),
            "--lexicon", self.var_lexicon.get(),
        ]
        for flag, _, var in self._formats():
            args.append(f"--{flag}" if var.get() else f"--no-{flag}")
        args.append("--normalize" if self.var_norm.get() else "--no-normalize")
        args.append("--smart-split" if self.var_smart_split.get() else "--no-smart-split")
        args.append("--stable" if self.var_stable.get() else "--no-stable")
        args.append("--retry" if self.var_retry.get() else "--no-retry")
        if self.workspace:
            self.workspace.begin_run()
        if reexport:
            self._launch(args, "reexport", f"正在读取转录缓存 · {summary}")
        else:
            self._launch(args, "transcribe", f"正在扫描音频 · {summary}")

    def _start_repack(self) -> None:
        if not self.is_running:
            self._launch(["src.pack_portable", "--full"], "pack", "正在按已保存的配置打包迁移版…")

    def _set_running(self, running: bool) -> None:
        self.is_running = running
        for button in (self.btn_start, self.btn_reexport, self.btn_pack, self.btn_save):
            button.configure(state=tk.DISABLED if running else tk.NORMAL)
        self.btn_stop.configure(state=tk.NORMAL if running else tk.DISABLED)

        if self.workspace:
            self.workspace.set_locked(running)
            for control in self.settings_controls:
                control.state(["disabled" if running else "!disabled"])
        if self.btn_pause:
            self.btn_pause.configure(text="暂停", state=tk.DISABLED)

    def _launch(self, args: list[str], job_kind: str, status: str) -> None:
        py_exe = sys.executable
        if py_exe.lower().endswith("pythonw.exe"):
            candidate = Path(py_exe).with_name("python.exe")
            if candidate.is_file():
                py_exe = str(candidate)

        self._cancelled = False
        self._run_id = ""
        self._pause_state = "running"
        self._batch_position = 0
        self._current_job_kind = job_kind
        self._set_running(True)
        self.pbar["value"] = 0
        self.var_progress_text.set("0%")
        self.var_status.set(status)
        self._append_log(f"\n>>> {status}\n")
        controlled = job_kind != "pack"
        paths = []
        if controlled:
            # A Windows command line is length-limited. Pass the ordered paths in a
            # private manifest and reserve stdin for control messages only.
            split = args.index("--gui-events")
            paths = args[1:split]
            args = [args[0], *args[split:]]
        cmd = [py_exe, "-X", "utf8", "-u", "-m", *args]
        env = os.environ.copy()
        env["PYTHONPATH"] = str(TOOL_ROOT)
        env["PYTHONIOENCODING"] = "utf-8"
        threading.Thread(target=self._run_worker, args=(cmd, env, paths), daemon=True).start()

    def _run_worker(self, cmd: list, env: dict, paths: list[str]) -> None:
        flags = subprocess.CREATE_NO_WINDOW if sys.platform == "win32" else 0
        try:
            with tempfile.TemporaryDirectory(prefix="voice2text-queue-") as tmp:
                if paths:
                    manifest = Path(tmp) / "queue.json"
                    manifest.write_text(json.dumps(paths, ensure_ascii=False), encoding="utf-8")
                    cmd = [*cmd, "--queue-file", str(manifest)]
                with subprocess.Popen(
                    cmd, stdin=subprocess.PIPE if paths else subprocess.DEVNULL,
                    stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                    text=True, encoding="utf-8", errors="replace", env=env, cwd=str(TOOL_ROOT),
                    creationflags=flags,
                ) as proc:
                    self.proc = proc
                    if self._cancelled:
                        proc.terminate()
                    elif paths:
                        self.log_queue.put(("ready", None))
                    assert proc.stdout is not None
                    for line in proc.stdout:
                        self.log_queue.put(("line", line))
                    result = ("done", proc.wait())
        except Exception as exc:
            result = ("error", str(exc))
        self.proc = None
        self.log_queue.put(result)

    def _send_control(self, command: str) -> bool:
        proc = self.proc
        if proc is None or proc.stdin is None or proc.poll() is not None:
            return False
        try:
            proc.stdin.write(command + "\n")
            proc.stdin.flush()
            return True
        except (ValueError, OSError) as exc:
            self._append_log(f"\n控制命令未发送 · {exc}\n")
            return False

    def _toggle_pause(self):
        if self._cancelled or self._pause_state not in ("paused", "running"):
            return
        resume = self._pause_state == "paused"
        if self._send_control("resume" if resume else "pause"):
            self._pause_state = "resuming" if resume else "pausing"
            self.btn_pause.configure(state=tk.DISABLED)
            self.var_status.set("正在继续…" if resume else "正在请求暂停，等待当前解码或推理步骤完成…")

    def _stop_job(self) -> None:
        if not self.is_running or self._cancelled:
            return
        self._cancelled = True
        proc = self.proc
        self.btn_stop.configure(state=tk.DISABLED)
        self.btn_pause.configure(state=tk.DISABLED)
        self.var_status.set("正在停止任务，保留已完成的文件和断点…")
        if proc:
            if self._send_control("stop"):
                self.root.after(10000, lambda: self._terminate_if_running(proc))
            else:
                self._terminate_if_running(proc)

    def _terminate_if_running(self, proc):
        if self.proc is proc and proc.poll() is None:
            try:
                proc.terminate()
            except OSError as exc:
                self._cancelled = self._closing = False
                self.btn_stop.configure(state=tk.NORMAL)
                self._append_log(f"\n中止失败 · {exc}\n")

    def _finish_job(self, code: int) -> None:
        job = self._current_job_kind
        if self._cancelled:
            if self._run_id and code not in (0, 3):
                history.finish_run(TOOL_ROOT / "logs", self._run_id, "cancelled")
            self.var_status.set("已手动停止任务 · 已完成的文件和断点保留")
            return
        if code != 0:
            if job == "pack":
                self.var_status.set("离线全量包未更新，请检查已保存的模型配置和本地模型文件，详见日志。")
            elif job == "reexport":
                self.var_status.set("缓存重导未全部成功，请检查缓存与识别参数是否匹配，详见日志。")
            else:
                self.var_status.set(f"转录未全部成功（退出码 {code}），请查看日志。")
            return

        self.pbar["value"] = 100
        self.var_progress_text.set("100%")
        if job == "pack":
            dist_dir = TOOL_ROOT / "dist"
            self.var_status.set(f"迁移包已生成至 {dist_dir}")
            if dist_dir.is_dir() and hasattr(os, "startfile"):
                try:
                    os.startfile(str(dist_dir))
                except OSError as exc:
                    self._append_log(f"打开目录失败 · {exc}\n")
        else:
            action = "缓存重导" if job == "reexport" else "转录任务"
            self.var_status.set(f"{action}完成 · 在「结果与校对」中双击音轨预览字幕。")

    def _handle_line(self, line):
        if not line.startswith(EVENT_PREFIX):
            self._append_log(line)
            return
        try:
            event = json.loads(line[len(EVENT_PREFIX):])
            if not isinstance(event, dict):
                return
        except ValueError:
            return
        kind = event.get("kind")
        index = event.get("batch_index", 1)
        if kind == "run":
            self._run_id = event["run_id"]
        elif kind == "result":
            self.workspace.add_result(event["entry"])
        elif kind == "begin":
            self._batch_position = index
            self.workspace.update_job(index, "处理中", "active")
        elif kind == "end":
            failed = event["code"] != 0
            counts = event.get("counts", {})
            if failed:
                label = "有失败"
            elif len(counts) == 1 and "skipped" in counts:
                label = "已跳过"
            elif len(counts) == 1 and "cached" in counts:
                label = "缓存导出"
            else:
                label = "完成"
            self.workspace.update_job(index, label, "failed" if failed else "")
            self.pbar["value"] = index / event["batch_total"] * 100
            self.var_progress_text.set(f"{self.pbar['value']:.1f}%")
        elif self._cancelled:
            return
        elif event.get("control") in ("paused", "running"):
            self._pause_state = event["control"]
            paused = self._pause_state == "paused"
            self.btn_pause.configure(text="继续" if paused else "暂停", state=tk.NORMAL)
            self.var_status.set("已暂停 · 保留当前模型和进度" if paused else "正在继续处理任务…")
            self.workspace.update_job(self._batch_position, "已暂停" if paused else "处理中", "active")
        else:
            progress = progress_from_line(line)
            if progress is None:
                self._append_log(line)
                return
            self.pbar["value"] = progress[0]
            self.var_progress_text.set(progress[1])
            if self._pause_state == "running":
                self.var_status.set(progress[2])
                if self.workspace:
                    self.workspace.update_job(index, f"{event['status']} {event['index']}/{event['total']}", "active")

    def _poll_queue(self) -> None:
        try:
            # Bound work per frame so large queues remain responsive to pause/stop.
            for _ in range(120):
                kind, payload = self.log_queue.get_nowait()
                if kind == "ready" and not self._cancelled:
                    self.btn_pause.configure(state=tk.NORMAL)
                elif kind == "line":
                    self._handle_line(payload)
                elif kind in ("done", "error"):
                    self._set_running(False)
                    if self.workspace and self._current_job_kind != "pack":
                        self.workspace.end_run(self._cancelled)
                    if kind == "done":
                        self._finish_job(payload)
                    else:
                        self.var_status.set(f"运行出错 · {payload}")
                        self._append_log(f"\n[错误] {payload}\n")
                    if getattr(self, "_closing", False):
                        self.root.destroy()
                        return
        except queue.Empty:
            pass
        self.root.after(80 if self.log_queue.empty() else 10, self._poll_queue)

    def _on_close(self) -> None:
        from .editor import close_editors

        if self.is_running and not self._cancelled and not messagebox.askyesno(
            "确认退出", "当前仍有任务正在运行，是否中止任务并退出？", default=messagebox.NO,
        ):
            return
        if not close_editors(self.root):
            return
        if self.is_running:
            self._closing = True
            self._stop_job()
        else:
            self.root.destroy()


def main() -> None:
    enable_high_dpi()
    root = tk.Tk()
    Voice2TextApp(root)
    root.mainloop()


if __name__ == "__main__":
    main()
