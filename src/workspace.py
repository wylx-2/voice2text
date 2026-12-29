"""Desktop task queue, per-track results, log and local history views."""

import os
import tkinter as tk
from pathlib import Path
from tkinter import filedialog, messagebox, scrolledtext, ttk

from . import history
from .settings import EXTENSIONS, PRESETS

OUTPUT_LABELS = {"srt": "SRT", "lrc": "LRC", "txt": "TXT", "review": "校对清单",
                 "diagnostics": "转录检查", "combined": "合集"}
TRACK_STATES = {"done": "已转录", "cached": "缓存导出", "skipped": "已跳过",
                "failed": "失败", "collection": "合集"}
RUN_STATES = {"done": "完成", "cancelled": "已停止", "failed": "有失败", "running": "未结束"}
MODES = {"skip": "补导", "force": "重新识别", "reexport": "缓存重导"}


def unique_paths(names):
    """Keep the first occurrence and preserve the order selected in the queue."""
    return list(dict.fromkeys(Path(s).expanduser().resolve() for s in names))


def open_folder(path: Path):
    folder = path if path.is_dir() else path.parent
    try:
        if not folder.is_dir():
            raise FileNotFoundError(f"找不到 {folder}")
        os.startfile(str(folder))
    except (OSError, AttributeError) as exc:
        messagebox.showerror("无法打开目录", str(exc))


def matching_audio(path: Path) -> Path | None:
    """Offer audition only if the matching recording is unambiguous."""
    if path.suffix.lower() not in (".srt", ".lrc"):
        return None
    base = path.with_suffix("")
    if base.suffix.lower() in EXTENSIONS and base.is_file():
        return base
    candidates = [base.parent / (base.name + suffix) for suffix in EXTENSIONS]
    matches = [p for p in candidates if p.is_file()]
    return matches[0] if len(matches) == 1 else None


def matching_review(path: Path) -> Path | None:
    """Mirror Track.plan's transcripts/<relative>.txt under reviews/."""
    if path.suffix.lower() == ".txt":
        for folder in path.parents:
            if folder.name.lower() in ("diagnostics", "reviews"):
                return None
            if folder.name.lower() == "transcripts":
                review = folder.parent / "reviews" / path.relative_to(folder)
                return review if review.is_file() else None
        return None
    review = path.parent / "reviews" / (path.stem + ".txt")
    return review if review.is_file() else None


def _row(frame, bottom=False):
    row = ttk.Frame(frame)
    row.pack(side=tk.BOTTOM if bottom else tk.TOP, fill=tk.X, pady=(6, 0) if bottom else (0, 6))
    return row


def _button(row, text, command):
    btn = ttk.Button(row, text=text, command=command, width=0)
    btn.pack(side=tk.LEFT, padx=(0, 6))
    return btn


def _table(frame, columns):
    box = ttk.Frame(frame)
    box.pack(fill=tk.BOTH, expand=True)
    table = ttk.Treeview(box, columns=[k for k, *_ in columns], show="headings", height=5, selectmode="browse")
    for key, label, width, flexible in columns:
        table.heading(key, text=label, anchor=tk.W)
        table.column(key, width=width, minwidth=35, stretch=flexible)
    scroll = ttk.Scrollbar(box, orient=tk.VERTICAL, command=table.yview)
    scroll.pack(side=tk.RIGHT, fill=tk.Y)
    table.configure(yscrollcommand=scroll.set)
    table.pack(fill=tk.BOTH, expand=True)
    table.tag_configure("failed", foreground="#ac2626")
    table.tag_configure("active", foreground="#0054a0")
    return table


class TaskWorkspace(ttk.Notebook):
    def __init__(self, parent, log_dir: Path, pending, apply_options):
        super().__init__(parent)
        self.log_dir = log_dir
        self.pending = pending
        self.apply_options = apply_options
        self.paths: list[Path] = []
        self.entries = {}
        self.runs = {}
        self.locked = False
        self.edit_controls = []
        self.limit = 100
        self.queue_page = self._page("任务队列")
        self.result_page = self._page("结果与校对")
        self.log_page = self._page("运行日志")
        self.history_page = self._page("历史记录")
        self._build_queue()
        self._build_results()
        self._build_history()
        _button(_row(self.log_page), "清空显示", lambda: self.set_log(""))
        self.log = scrolledtext.ScrolledText(
            self.log_page, wrap=tk.WORD, width=30, height=6, font=("Consolas", 9),
            bg="#1d2530", fg="#e3edf8", relief=tk.FLAT, state=tk.DISABLED,
        )
        self.log.pack(fill=tk.BOTH, expand=True)
        self.bind("<<NotebookTabChanged>>", self._tab_changed)

    def _page(self, text):
        page = ttk.Frame(self, padding=9)
        self.add(page, text=text)
        return page

    def _tab_changed(self, _):
        if self.select() == str(self.history_page):
            self.refresh_history()

    def _build_queue(self):
        top = _row(self.queue_page)
        self.edit_controls.append(_button(top, "添加音频（多选）", self._add_files))
        self.edit_controls.append(_button(top, "添加文件夹", self._add_folder))
        self.entry = ttk.Entry(top, textvariable=self.pending, width=16)
        self.entry.pack(side=tk.LEFT, fill=tk.X, expand=True, padx=6)
        self.entry.bind("<Return>", lambda _: self.take_pending())
        self.edit_controls.extend([self.entry, _button(top, "加入路径", self.take_pending)])
        below = _row(self.queue_page, bottom=True)
        for text, callback in (("上移", lambda: self._move(-1)), ("下移", lambda: self._move(1)),
                               ("移除", self._remove), ("清空队列", self._clear)):
            self.edit_controls.append(_button(below, text, callback))
        _button(below, "打开目录", self._queue_folder)
        self.count = ttk.Label(below, text="请选择音频或粘贴路径", style="Sub.TLabel")
        self.count.pack(side=tk.RIGHT)
        self.queue = _table(self.queue_page, [
            ("n", "序号", 58, False), ("name", "音频或文件夹", 230, True),
            ("state", "状态", 145, False), ("folder", "所在目录", 260, True),
        ])
        self.queue.bind("<Delete>", lambda _: self._remove())
        self.queue.bind("<Double-1>", lambda _: self._queue_folder())

    def _add_files(self):
        names = filedialog.askopenfilenames(
            parent=self, title="添加音频，可用 Ctrl 或 Shift 多选",
            filetypes=[("音频文件", " ".join("*" + ext for ext in EXTENSIONS)), ("所有文件", "*.*")],
        )
        if names:
            self.add_paths(names)

    def _add_folder(self):
        path = filedialog.askdirectory(parent=self, title="添加音频文件夹")
        if path:
            self.add_paths([path])

    def take_pending(self):
        path = self.pending.get().strip().strip('"').strip("'")
        if self.locked or not path:
            return True
        if not Path(path).expanduser().exists():
            messagebox.showerror("路径不存在", f"找不到 {path}", parent=self)
            return False
        self.add_paths([path])
        self.pending.set("")
        return True

    def add_paths(self, paths):
        if self.locked:
            return
        existing = set(self.paths)
        last = None
        for path in unique_paths(paths):
            if path not in existing:
                existing.add(path)
                self.paths.append(path)
                last = self.queue.insert("", "end", values=(len(self.paths), path.name, "等待中", path.parent))
        self._queue_count()
        if last:
            self.queue.selection_set(last)
            self.queue.see(last)
        self.select(self.queue_page)

    def _queue_count(self):
        self.count.configure(text=f"共 {len(self.paths)} 项" if self.paths else "请选择音频或粘贴路径")
        self.tab(self.queue_page, text=f"任务队列  {len(self.paths)}" if self.paths else "任务队列")

    def _queue_index(self):
        selected = self.queue.selection()
        return self.queue.index(selected[0]) if selected else None

    def _queue_folder(self):
        idx = self._queue_index()
        if idx is not None:
            open_folder(self.paths[idx])

    def _move(self, step):
        idx = self._queue_index()
        if self.locked or idx is None or not 0 <= idx + step < len(self.paths):
            return
        self.paths.insert(idx + step, self.paths.pop(idx))
        row = self.queue.selection()[0]
        self.queue.move(row, "", idx + step)
        self.queue.see(row)
        for i in (idx, idx + step):
            self.queue.set(self.queue.get_children()[i], "n", i + 1)

    def _remove(self):
        idx = self._queue_index()
        if self.locked or idx is None:
            return
        self.paths.pop(idx)
        self.queue.delete(self.queue.selection()[0])
        rows = self.queue.get_children()
        for i, row in enumerate(rows, 1):
            self.queue.set(row, "n", i)
        if rows:
            self.queue.selection_set(rows[min(idx, len(rows) - 1)])
        self._queue_count()

    def _clear(self):
        if not self.locked:
            self.queue.delete(*self.queue.get_children())
            self.paths.clear()
            self.pending.set("")
            self._queue_count()

    def set_locked(self, locked):
        self.locked = locked
        for widget in self.edit_controls:
            widget.configure(state=tk.DISABLED if locked else tk.NORMAL)

    def begin_run(self):
        self._clear_results()
        self._rows = self.queue.get_children()
        for row in self._rows:
            self.queue.set(row, "state", "等待中")
            self.queue.item(row, tags=())
        self.select(self.queue_page)

    def update_job(self, index, status, tag=""):
        if 1 <= index <= len(self._rows):
            row = self._rows[index - 1]
            self.queue.set(row, "state", status)
            self.queue.item(row, tags=(tag,) if tag else ())
            self.queue.see(row)

    def end_run(self, cancelled=False):
        for row in self._rows:
            if "active" in self.queue.item(row, "tags"):
                self.queue.set(row, "state", "已停止" if cancelled else "未完成")
                self.queue.item(row, tags=())
        if self.entries and self.select() == str(self.queue_page):
            self.select(self.result_page)
        if self.select() == str(self.history_page):
            self.refresh_history()

    def _build_results(self):
        bar = _row(self.result_page)
        self.open_buttons = {}
        for kind, label in OUTPUT_LABELS.items():
            btn = _button(bar, "打开 " + label, lambda k=kind: self.open_result(k))
            btn.configure(state=tk.DISABLED)
            self.open_buttons[kind] = btn
        _button(bar, "打开目录", self._result_folder)
        self.result_info = ttk.Label(self.result_page, text="双击结果即可预览和校对。", width=1, style="Sub.TLabel")
        self.result_info.pack(side=tk.BOTTOM, pady=(5, 0), fill=tk.X)
        self.results = _table(self.result_page, [
            ("name", "音轨 / 合集", 230, True), ("status", "处理结果", 105, False),
            ("review", "待校对", 85, False), ("files", "可用输出", 225, True),
        ])
        self.results.bind("<<TreeviewSelect>>", lambda _: self._result_selected())
        self.results.bind("<Double-1>", lambda _: self.open_result())
        self.results.bind("<Return>", lambda _: self.open_result())

    def _clear_results(self):
        self.results.delete(*self.results.get_children())
        self.entries.clear()
        self.tab(self.result_page, text="结果与校对")
        self._result_selected()

    def add_result(self, entry):
        state, outputs = entry["status"], entry["outputs"]
        name = entry.get("audio") or outputs.get("combined") or entry["target"]
        formats = " · ".join(label for key, label in OUTPUT_LABELS.items() if key in outputs)
        review = entry.get("review")
        row = self.results.insert("", "end", values=(
            Path(name).name, TRACK_STATES.get(state, state), "—" if review is None else review, formats or "—",
        ), tags=(state,))
        self.entries[row] = entry
        if len(self.entries) == 1:
            self.results.selection_set(row)
            self._result_selected()
        self.tab(self.result_page, text=f"结果与校对  {len(self.entries)}")

    def _selected_result(self):
        return self.entries.get(next(iter(self.results.selection()), None), {})

    def _result_selected(self):
        entry = self._selected_result()
        outputs = entry.get("outputs", {})
        info = entry.get("error") or entry.get("audio") or outputs.get("combined")
        self.result_info.configure(text=info or "双击结果即可预览和校对。")
        for key, button in self.open_buttons.items():
            button.configure(state=tk.NORMAL if key in outputs else tk.DISABLED)

    def _result_folder(self):
        item = self._selected_result()
        if item:
            path = next(iter(item["outputs"].values()), None) or item.get("audio") or item["target"]
            open_folder(Path(path))

    def open_result(self, kind=None):
        from .editor import open_editor

        entry = self._selected_result()
        if not entry:
            return
        outputs = entry["outputs"]
        kind = kind or next((k for k in OUTPUT_LABELS if k in outputs), None)
        if not kind:
            messagebox.showinfo("处理详情", entry.get("error") or "该音轨没有单独的输出文件，请查看合集。", parent=self)
            return
        caption = kind in ("srt", "lrc", "txt")
        audio = entry.get("audio") if caption else None
        review = outputs.get("review") if caption else None
        open_editor(self.winfo_toplevel(), Path(outputs[kind]), audio_path=Path(audio) if audio else None,
                    review_path=Path(review) if review and Path(review).is_file() else None,
                    review_times=entry.get("review_times") if caption else None,
                    review_indices=entry.get("review_indices") if caption else None)

    def open_file(self):
        from .editor import open_editor

        name = filedialog.askopenfilename(parent=self, title="打开已有字幕或文本",
                                          filetypes=[("字幕和文本", "*.srt *.lrc *.txt")])
        if name:
            path = Path(name)
            open_editor(self.winfo_toplevel(), path, audio_path=matching_audio(path),
                        review_path=matching_review(path))

    def _build_history(self):
        bar = _row(self.history_page)
        for text, command in (("查看结果", self._show_results), ("恢复队列", self._restore),
                              ("重试失败项", lambda: self._restore(failed=True)), ("查看日志", self._show_log),
                              ("删除记录", self._delete_history)):
            self.edit_controls.append(_button(bar, text, command))
        _button(bar, "刷新", self.refresh_history)
        _button(bar, "显示更多", self._more_history)
        self.history_info = ttk.Label(self.history_page, text="", width=1, style="Sub.TLabel")
        self.history_info.pack(side=tk.BOTTOM, pady=(5, 0), fill=tk.X)
        self.history_table = _table(self.history_page, [
            ("time", "开始时间", 175, False), ("name", "首项 / 队列长度", 185, True),
            ("state", "状态", 88, False), ("counts", "成功 / 失败", 112, False), ("preset", "识别预设", 145, True),
        ])
        self.history_table.bind("<<TreeviewSelect>>", lambda _: self._history_selected())
        self.history_table.bind("<Double-1>", lambda _: self._show_results())

    def refresh_history(self):
        table = self.history_table
        selected = next(iter(table.selection()), None)
        table.delete(*table.get_children())
        self.runs = {run["id"]: run for run in history.list_runs(self.log_dir, self.limit)}
        for rid, run in self.runs.items():
            targets, opts = run["targets"], run["options"]
            title = Path(targets[0]).name if targets else "—"
            table.insert("", "end", iid=rid, values=(
                run["started"], f"{title}  /  {len(targets)} 项", RUN_STATES.get(run["status"], "未结束"),
                f"{run['success']} / {run['failed']}", PRESETS.get(opts.get("preset"), "自定义"),
            ), tags=(run["status"],))
        if self.runs:
            table.selection_set(selected if selected in self.runs else next(iter(self.runs)))
        self._history_selected()

    def _more_history(self):
        self.limit += 100
        self.refresh_history()

    def _selected_run(self):
        return self.runs.get(next(iter(self.history_table.selection()), None))

    def _history_selected(self):
        run = self._selected_run()
        info = "处理任务后可在这里查看记录。"
        if run and run["targets"]:
            opts = run["options"]
            info = " · ".join([MODES.get(run["mode"], ""), opts.get("model", ""), opts.get("language", ""),
                               run["targets"][0]])
        self.history_info.configure(text=info)

    def _show_results(self):
        run = self._selected_run()
        if not run or self.locked:
            return
        self._clear_results()
        for entry in history.list_tracks(self.log_dir, run["id"]):
            self.add_result(entry)
        if not self.entries:
            self.result_info.configure(text="该任务尚无已完成的音轨记录。")
        self.select(self.result_page)

    def _restore(self, failed=False):
        run = self._selected_run()
        if not run or self.locked:
            return
        paths = run["targets"]
        if failed:
            bad = {t["target"] for t in history.list_tracks(self.log_dir, run["id"]) if t["status"] == "failed"}
            paths = [p for p in paths if p in bad]
            if not paths:
                messagebox.showinfo("重试失败项", "这条记录没有失败项。", parent=self)
                return
        if not messagebox.askyesno(
            "恢复任务", f"用这 {len(paths)} 项替换当前队列并恢复界面设置？\n"
            "将启用跳过已有文件。目录任务保留原目录结构，点击开始后执行。", parent=self,
        ):
            return
        self._clear()
        self.apply_options(run["options"])
        self.add_paths(paths)

    def _show_log(self):
        run = self._selected_run()
        if run and not self.locked:
            try:
                self.set_log(Path(run["log_file"]).read_text(encoding="utf-8"))
                self.select(self.log_page)
            except (ValueError, OSError) as exc:
                messagebox.showerror("无法读取日志", str(exc), parent=self)

    def _delete_history(self):
        run = self._selected_run()
        if run and not self.locked and messagebox.askyesno(
            "删除记录", "只删除这条历史记录，保留音频、字幕、日志和转录缓存。继续吗？",
            default=messagebox.NO, parent=self,
        ):
            if not history.delete_run(self.log_dir, run["id"]):
                messagebox.showwarning("删除失败", "记录不存在或数据库无法写入。", parent=self)
            self.refresh_history()

    def set_log(self, text):
        self.log.configure(state=tk.NORMAL)
        self.log.delete("1.0", tk.END)
        self.log.insert("1.0", text)
        self.log.configure(state=tk.DISABLED)
