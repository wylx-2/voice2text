import ctypes
import os
import queue
import re
import subprocess
import sys
import threading
import tkinter as tk
from pathlib import Path
from tkinter import filedialog, messagebox, scrolledtext, ttk
from typing import Optional

import yaml

TOOL_ROOT = Path(__file__).resolve().parent.parent
CONFIG_PATH = TOOL_ROOT / "config" / "settings.yaml"

LANG_CHOICES = [
    ("ja", "日语 (ja)"),
    ("zh", "中文 (zh)"),
    ("en", "英语 (en)"),
    ("auto", "自动检测 (auto)"),
]
MODEL_CHOICES = ["large-v3-turbo", "large-v3", "medium", "small"]
DEVICE_CHOICES = ["cuda", "cpu"]

PROGRESS_START_RE = re.compile(r"\[(\d+)/(\d+)\]\s*(正在转录|跳过|完成|失败):\s*(.+)")
SUB_PROGRESS_RE = re.compile(
    r"↳\s*进度\s+(\d+(?:\.\d+)?)%\s+\[([^\]]+)\](?:.*?预计剩余\s*([^\n|]+))?"
)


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
    CONFIG_PATH.parent.mkdir(parents=True, exist_ok=True)
    with CONFIG_PATH.open("w", encoding="utf-8") as f:
        yaml.safe_dump(cfg, f, allow_unicode=True, sort_keys=False)


class Voice2TextApp:
    def __init__(self, root: tk.Tk):
        self.root = root
        self.root.title("voice2text — 本地离线广播剧批量转录工具")
        self.root.geometry("820x640")
        self.root.minsize(740, 560)

        self.cfg = load_yaml_config()
        self.proc: Optional[subprocess.Popen] = None
        self.log_queue: queue.Queue = queue.Queue()
        self.is_running = False
        self._cur_file_idx = 0
        self._cur_file_total = 1
        self._cur_file_name = ""

        self._setup_style()
        self._init_vars()
        self._build_ui()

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
        style.configure("Accent.TButton", font=("Microsoft YaHei UI", 9, "bold"), padding=(14, 6))
        style.configure("TButton", padding=(10, 5))
        style.configure("TLabelframe.Label", font=("Microsoft YaHei UI", 9, "bold"))

    def _init_vars(self) -> None:
        model_cfg = self.cfg.get("model", {})
        trans_cfg = self.cfg.get("transcription", {})
        audio_cfg = self.cfg.get("audio", {})
        out_cfg = self.cfg.get("output", {})

        self.var_target = tk.StringVar(value="")
        self.var_model = tk.StringVar(value=model_cfg.get("name", "large-v3-turbo"))
        self.var_device = tk.StringVar(value=model_cfg.get("device", "cuda"))

        lang_code = trans_cfg.get("language", "ja")
        lang_label = next((lbl for code, lbl in LANG_CHOICES if code == lang_code), LANG_CHOICES[0][1])
        self.var_lang = tk.StringVar(value=lang_label)

        self.var_lrc = tk.BooleanVar(value=bool(out_cfg.get("write_lrc", True)))
        self.var_srt = tk.BooleanVar(value=bool(out_cfg.get("write_srt", True)))
        self.var_txt = tk.BooleanVar(value=bool(out_cfg.get("write_txt", True)))
        self.var_combined = tk.BooleanVar(value=bool(out_cfg.get("write_combined_txt", True)))
        self.var_skip = tk.BooleanVar(value=bool(out_cfg.get("skip_existing", True)))
        self.var_norm = tk.BooleanVar(value=bool(audio_cfg.get("normalize_loudness", True)))

        self.var_status = tk.StringVar(value="就绪 — 请选择广播剧文件夹或单个音频文件")
        self.var_progress_text = tk.StringVar(value="0 / 0")

    def _build_ui(self) -> None:
        container = ttk.Frame(self.root, padding=14)
        container.pack(fill=tk.BOTH, expand=True)

        # Header
        header = ttk.Frame(container)
        header.pack(fill=tk.X, pady=(0, 10))
        ttk.Label(header, text="voice2text 离线语音转录", style="Title.TLabel").pack(side=tk.LEFT)
        ttk.Label(
            header,
            text="本地 GPU 加速 · 支持 LRC / SRT / TXT 批量生成",
            style="Sub.TLabel",
        ).pack(side=tk.LEFT, padx=(12, 0), pady=(3, 0))

        # 1. Target selection
        frm_target = ttk.LabelFrame(container, text="1. 选择音频目录或文件", padding=10)
        frm_target.pack(fill=tk.X, pady=(0, 10))

        row_path = ttk.Frame(frm_target)
        row_path.pack(fill=tk.X)
        self.ent_target = ttk.Entry(row_path, textvariable=self.var_target)
        self.ent_target.pack(side=tk.LEFT, fill=tk.X, expand=True, padx=(0, 8))

        ttk.Button(row_path, text="选择文件夹", command=self._choose_folder).pack(side=tk.LEFT, padx=(0, 6))
        ttk.Button(row_path, text="选择音频", command=self._choose_file).pack(side=tk.LEFT, padx=(0, 6))
        ttk.Button(row_path, text="打开目录", command=self._open_target_dir).pack(side=tk.LEFT)

        # 2. Options
        frm_opts = ttk.LabelFrame(container, text="2. 识别与输出设置", padding=10)
        frm_opts.pack(fill=tk.X, pady=(0, 10))

        row_model = ttk.Frame(frm_opts)
        row_model.pack(fill=tk.X, pady=(0, 8))

        ttk.Label(row_model, text="语言:").pack(side=tk.LEFT)
        ttk.Combobox(
            row_model,
            textvariable=self.var_lang,
            values=[lbl for _, lbl in LANG_CHOICES],
            state="readonly",
            width=16,
        ).pack(side=tk.LEFT, padx=(4, 16))

        ttk.Label(row_model, text="模型:").pack(side=tk.LEFT)
        ttk.Combobox(
            row_model,
            textvariable=self.var_model,
            values=MODEL_CHOICES,
            state="readonly",
            width=16,
        ).pack(side=tk.LEFT, padx=(4, 16))

        ttk.Label(row_model, text="设备:").pack(side=tk.LEFT)
        ttk.Combobox(
            row_model,
            textvariable=self.var_device,
            values=DEVICE_CHOICES,
            state="readonly",
            width=8,
        ).pack(side=tk.LEFT, padx=(4, 0))

        row_fmt = ttk.Frame(frm_opts)
        row_fmt.pack(fill=tk.X, pady=(0, 4))
        ttk.Label(row_fmt, text="输出格式:").pack(side=tk.LEFT, padx=(0, 8))
        ttk.Checkbutton(row_fmt, text=".lrc 歌词（同目录）", variable=self.var_lrc).pack(side=tk.LEFT, padx=(0, 12))
        ttk.Checkbutton(row_fmt, text=".srt 字幕（同目录）", variable=self.var_srt).pack(side=tk.LEFT, padx=(0, 12))
        ttk.Checkbutton(row_fmt, text="单轨 .txt", variable=self.var_txt).pack(side=tk.LEFT, padx=(0, 12))
        ttk.Checkbutton(row_fmt, text="汇总原文合集 .txt", variable=self.var_combined).pack(side=tk.LEFT)

        row_adv = ttk.Frame(frm_opts)
        row_adv.pack(fill=tk.X)
        ttk.Label(row_adv, text="高级选项:").pack(side=tk.LEFT, padx=(0, 8))
        ttk.Checkbutton(row_adv, text="跳过已存在文件（断点续传）", variable=self.var_skip).pack(side=tk.LEFT, padx=(0, 16))
        ttk.Checkbutton(row_adv, text="ASMR 轻声响度归一化", variable=self.var_norm).pack(side=tk.LEFT)

        # 3. Actions & progress
        frm_act = ttk.Frame(container)
        frm_act.pack(fill=tk.X, pady=(0, 8))

        self.btn_start = ttk.Button(frm_act, text="开始转录", style="Accent.TButton", command=self._start_job)
        self.btn_start.pack(side=tk.LEFT, padx=(0, 8))

        self.btn_stop = ttk.Button(frm_act, text="停止任务", command=self._stop_job, state=tk.DISABLED)
        self.btn_stop.pack(side=tk.LEFT, padx=(0, 8))

        ttk.Button(frm_act, text="保存为默认配置", command=self._save_settings).pack(side=tk.LEFT, padx=(0, 8))
        self.btn_pack = ttk.Button(frm_act, text="重新打包迁移版", command=self._start_repack)
        self.btn_pack.pack(side=tk.LEFT, padx=(0, 8))
        ttk.Button(frm_act, text="清空日志", command=self._clear_log).pack(side=tk.RIGHT)

        frm_prog = ttk.Frame(container)
        frm_prog.pack(fill=tk.X, pady=(0, 8))
        self.pbar = ttk.Progressbar(frm_prog, mode="determinate", maximum=100)
        self.pbar.pack(side=tk.LEFT, fill=tk.X, expand=True, padx=(0, 10))
        ttk.Label(frm_prog, textvariable=self.var_progress_text, width=10, anchor="e").pack(side=tk.RIGHT)

        ttk.Label(container, textvariable=self.var_status, style="Sub.TLabel").pack(fill=tk.X, pady=(0, 6))

        # 4. Live log
        frm_log = ttk.LabelFrame(container, text="运行日志", padding=6)
        frm_log.pack(fill=tk.BOTH, expand=True)

        self.txt_log = scrolledtext.ScrolledText(
            frm_log,
            wrap=tk.WORD,
            font=("Consolas", 9),
            bg="#1E1E1E",
            fg="#DCDCDC",
            insertbackground="#FFFFFF",
            relief=tk.FLAT,
            state=tk.DISABLED,
        )
        self.txt_log.pack(fill=tk.BOTH, expand=True)

    def _choose_folder(self) -> None:
        initial = self.var_target.get().strip() or str(TOOL_ROOT.parent)
        folder = filedialog.askdirectory(title="选择广播剧合集文件夹", initialdir=initial if Path(initial).exists() else None)
        if folder:
            self.var_target.set(str(Path(folder)))

    def _choose_file(self) -> None:
        file_path = filedialog.askopenfilename(
            title="选择单个音频文件",
            filetypes=[
                ("音频文件", "*.wav *.mp3 *.flac *.m4a *.m4b *.ogg *.opus *.aac *.wma"),
                ("所有文件", "*.*"),
            ],
        )
        if file_path:
            self.var_target.set(str(Path(file_path)))

    def _open_target_dir(self) -> None:
        raw = self.var_target.get().strip().strip('"')
        if not raw:
            messagebox.showinfo("提示", "请先选择一个目标文件夹或音频文件。")
            return
        p = Path(raw)
        folder = p if p.is_dir() else p.parent
        if folder.is_dir():
            os.startfile(str(folder))
        else:
            messagebox.showwarning("路径不存在", f"找不到目录：\n{folder}")

    def _selected_lang_code(self) -> str:
        sel = self.var_lang.get()
        for code, lbl in LANG_CHOICES:
            if lbl == sel:
                return code
        return "ja"

    def _save_settings(self) -> None:
        self.cfg.setdefault("model", {})["name"] = self.var_model.get()
        self.cfg["model"]["device"] = self.var_device.get()
        self.cfg.setdefault("transcription", {})["language"] = self._selected_lang_code()
        self.cfg.setdefault("audio", {})["normalize_loudness"] = self.var_norm.get()
        out = self.cfg.setdefault("output", {})
        out["write_lrc"] = self.var_lrc.get()
        out["write_srt"] = self.var_srt.get()
        out["write_txt"] = self.var_txt.get()
        out["write_combined_txt"] = self.var_combined.get()
        out["skip_existing"] = self.var_skip.get()
        save_yaml_config(self.cfg)
        self._append_log(f"已保存默认配置到: {CONFIG_PATH}\n")
        messagebox.showinfo("已保存", "当前选项已保存为默认配置（config/settings.yaml）。")

    def _clear_log(self) -> None:
        self.txt_log.configure(state=tk.NORMAL)
        self.txt_log.delete("1.0", tk.END)
        self.txt_log.configure(state=tk.DISABLED)

    def _append_log(self, text: str) -> None:
        self.txt_log.configure(state=tk.NORMAL)
        self.txt_log.insert(tk.END, text)
        self.txt_log.see(tk.END)
        self.txt_log.configure(state=tk.DISABLED)

    def _start_job(self) -> None:
        if self.is_running:
            return
        target = self.var_target.get().strip().strip('"').strip("'")
        if not target:
            messagebox.showwarning("未选择路径", "请先选择要转录的文件夹或音频文件。")
            return
        if not Path(target).exists():
            messagebox.showerror("路径不存在", f"找不到指定路径：\n{target}")
            return
        if not (self.var_lrc.get() or self.var_srt.get() or self.var_txt.get()):
            messagebox.showwarning("未选择输出格式", "请至少勾选一种输出格式（.lrc / .srt / .txt）。")
            return

        py_exe = sys.executable
        if py_exe.lower().endswith("pythonw.exe"):
            candidate = Path(py_exe).with_name("python.exe")
            if candidate.is_file():
                py_exe = str(candidate)

        cmd = [
            py_exe,
            "-X",
            "utf8",
            "-u",
            "-m",
            "src.cli",
            target,
            "--model",
            self.var_model.get(),
            "--language",
            self._selected_lang_code(),
            "--device",
            self.var_device.get(),
        ]
        cmd.append("--skip-existing" if self.var_skip.get() else "--force")
        cmd.append("--lrc" if self.var_lrc.get() else "--no-lrc")
        cmd.append("--srt" if self.var_srt.get() else "--no-srt")
        cmd.append("--txt" if self.var_txt.get() else "--no-txt")
        cmd.append("--combined" if self.var_combined.get() else "--no-combined")
        cmd.append("--normalize" if self.var_norm.get() else "--no-normalize")

        self.is_running = True
        self._current_job_kind = "transcribe"
        self.btn_start.configure(state=tk.DISABLED)
        self.btn_pack.configure(state=tk.DISABLED)
        self.btn_stop.configure(state=tk.NORMAL)
        self.pbar["value"] = 0
        self.var_progress_text.set("0 / 0")
        self.var_status.set("正在启动并加载模型...")
        self._append_log(f"\n>>> 启动任务: {target}\n")

        env = os.environ.copy()
        env["PYTHONPATH"] = str(TOOL_ROOT)
        env["PYTHONIOENCODING"] = "utf-8"

        threading.Thread(target=self._run_worker, args=(cmd, env), daemon=True).start()

    def _start_repack(self) -> None:
        if self.is_running:
            return
        py_exe = sys.executable
        if py_exe.lower().endswith("pythonw.exe"):
            candidate = Path(py_exe).with_name("python.exe")
            if candidate.is_file():
                py_exe = str(candidate)

        cmd = [py_exe, "-X", "utf8", "-u", "-m", "src.pack_portable", "--full"]
        self.is_running = True
        self._current_job_kind = "pack"
        self.btn_start.configure(state=tk.DISABLED)
        self.btn_pack.configure(state=tk.DISABLED)
        self.btn_stop.configure(state=tk.NORMAL)
        self.pbar["value"] = 0
        self.var_status.set("正在重新打包跨电脑迁移分发包 (dist/)...")
        self._append_log("\n>>> 开始重新打包 voice2text 迁移分发包...\n")

        env = os.environ.copy()
        env["PYTHONPATH"] = str(TOOL_ROOT)
        env["PYTHONIOENCODING"] = "utf-8"

        threading.Thread(target=self._run_worker, args=(cmd, env), daemon=True).start()

    def _run_worker(self, cmd: list, env: dict) -> None:
        creationflags = subprocess.CREATE_NO_WINDOW if sys.platform == "win32" else 0
        try:
            self.proc = subprocess.Popen(
                cmd,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                encoding="utf-8",
                errors="replace",
                env=env,
                cwd=str(TOOL_ROOT),
                creationflags=creationflags,
            )
            assert self.proc.stdout is not None
            for line in self.proc.stdout:
                self.log_queue.put(("line", line))
            rc = self.proc.wait()
            self.log_queue.put(("done", rc))
        except Exception as exc:
            self.log_queue.put(("error", str(exc)))
        finally:
            self.proc = None

    def _stop_job(self) -> None:
        if self.proc and self.proc.poll() is None:
            try:
                self.proc.terminate()
                self._append_log("\n>>> 正在中止任务并释放显存...\n")
                self.var_status.set("任务已手动中止")
            except Exception as exc:
                self._append_log(f"\n中止失败: {exc}\n")

    def _poll_queue(self) -> None:
        try:
            while True:
                kind, payload = self.log_queue.get_nowait()
                if kind == "line":
                    self._append_log(payload)
                    m = PROGRESS_START_RE.search(payload)
                    if m:
                        idx, total, action, name = int(m.group(1)), int(m.group(2)), m.group(3), m.group(4).strip()
                        self._cur_file_idx = idx
                        self._cur_file_total = max(total, 1)
                        self._cur_file_name = name.split(" | ")[0].strip()
                        self.pbar["maximum"] = 100.0
                        if action in ("完成", "跳过", "失败"):
                            self.pbar["value"] = (idx / max(total, 1)) * 100.0
                            self.var_progress_text.set(f"{idx} / {total}")
                        else:
                            self.pbar["value"] = ((idx - 1) / max(total, 1)) * 100.0
                            self.var_progress_text.set(f"{idx - 1} / {total}")
                            self.var_status.set(f"正在转录 [{idx}/{total}]: {self._cur_file_name}")
                    else:
                        sm = SUB_PROGRESS_RE.search(payload)
                        if sm:
                            sub_pct = float(sm.group(1))
                            span_txt = sm.group(2).strip()
                            eta_txt = (sm.group(3) or "").strip()
                            total = max(self._cur_file_total, 1)
                            idx = max(1, self._cur_file_idx)
                            overall_pct = min(99.9, ((idx - 1) + sub_pct / 100.0) / total * 100.0)
                            self.pbar["maximum"] = 100.0
                            self.pbar["value"] = overall_pct
                            if total == 1:
                                self.var_progress_text.set(f"{sub_pct:.1f}%")
                            eta_part = f" · 剩余 {eta_txt}" if eta_txt else ""
                            self.var_status.set(
                                f"正在转录 [{idx}/{total}] {sub_pct:.1f}% [{span_txt}]{eta_part}: {self._cur_file_name}"
                            )
                elif kind == "done":
                    self.is_running = False
                    self.btn_start.configure(state=tk.NORMAL)
                    self.btn_pack.configure(state=tk.NORMAL)
                    self.btn_stop.configure(state=tk.DISABLED)
                    if payload == 0:
                        if getattr(self, "_current_job_kind", "transcribe") == "pack":
                            dist_dir = TOOL_ROOT / "dist"
                            self.pbar["maximum"] = 100
                            self.pbar["value"] = 100
                            self.var_status.set(f"迁移包已生成至: {dist_dir}")
                            if dist_dir.is_dir():
                                os.startfile(str(dist_dir))
                        else:
                            self.var_status.set("全部转录完成！点击「打开目录」即可查看生成的 .lrc / .srt / .txt")
                    elif payload in (-15, 1, 15):
                        self.var_status.set(f"任务已结束（退出码 {payload}）")
                    else:
                        self.var_status.set(f"任务完成但存在部分失败（退出码 {payload}），请查看日志")
                elif kind == "error":
                    self.is_running = False
                    self.btn_start.configure(state=tk.NORMAL)
                    self.btn_pack.configure(state=tk.NORMAL)
                    self.btn_stop.configure(state=tk.DISABLED)
                    self.var_status.set(f"运行出错: {payload}")
                    self._append_log(f"\n[错误] {payload}\n")
        except queue.Empty:
            pass
        self.root.after(80, self._poll_queue)

    def _on_close(self) -> None:
        if self.is_running and self.proc and self.proc.poll() is None:
            if not messagebox.askyesno("确认退出", "当前仍有转录任务正在运行，是否中止任务并退出？"):
                return
            try:
                self.proc.terminate()
            except Exception:
                pass
        self.root.destroy()


def main() -> None:
    enable_high_dpi()
    root = tk.Tk()
    Voice2TextApp(root)
    root.mainloop()


if __name__ == "__main__":
    main()
