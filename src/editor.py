"""Non-modal subtitle proofreading window, with local playback on Windows."""

import io
import os
import queue
import subprocess
import threading
import tkinter as tk
import wave
from pathlib import Path
from tkinter import filedialog, messagebox, ttk

from .subtitles import Caption, SubtitleDocument, timestamp


def _clip(audio: Path, start: int, end: int | None) -> bytes:
    """Decode one short excerpt. Do not read an entire audiobook into memory."""
    import yaml

    from .audio_loader import TOOL_ROOT, find_ffmpeg

    config = TOOL_ROOT / "config/settings.yaml"
    cfg = (yaml.safe_load(config.read_text("utf-8")) or {}) if config.is_file() else {}
    exe = find_ffmpeg(cfg.get("audio", {}).get("ffmpeg_path", ""))
    if not exe:
        raise RuntimeError("试听需要 FFmpeg，请检查 bin 目录或音频配置。")
    left = max(0, start - 150)
    right = end if end is not None and end > start else start + 3000
    duration = min(12000, right + 200 - left)
    result = subprocess.run(
        [exe, "-nostdin", "-v", "error", "-ss", f"{left / 1000:.3f}", "-i", str(audio),
         "-t", f"{duration / 1000:.3f}", "-ac", "1", "-ar", "16000", "-f", "s16le", "pipe:1"],
        capture_output=True, timeout=20, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
    )
    if result.returncode or not result.stdout:
        raise RuntimeError("未能读取音频片段，请检查音频和时间范围。")
    data = io.BytesIO()
    with wave.open(data, "wb") as stream:
        stream.setparams((1, 2, 16000, 0, "NONE", ""))
        stream.writeframes(result.stdout)
    return data.getvalue()


class SubtitleEditor(tk.Toplevel):
    def __init__(self, parent, doc: SubtitleDocument, audio_path: Path | None):
        super().__init__(parent)
        self.doc = doc
        self.audio = audio_path
        # Keep TXT headings separate even after the last timed line is deleted.
        self._timed = any(row.value.start is not None for row in doc.rows)
        if doc.kind == ".txt" and len(doc.rows) == 1 and doc.rows[0].value.text.startswith("# "):
            self._timed = True  # A generated TXT can be left with just its heading.
        self._deleted_drafts = []
        self.current = None
        self._playing = None
        self.start = tk.StringVar(self)
        self.end = tk.StringVar(self)
        self.query = tk.StringVar(self)
        self.status = tk.StringVar(self, value="列表中 Delete 删除，Ctrl+Z 撤销删除　Ctrl+S 保存")
        self.info = tk.StringVar(self)
        self._build()
        self.protocol("WM_DELETE_WINDOW", self.request_close)
        self.bind("<Control-s>", lambda _: self._save())
        self.bind("<Control-f>", self._find_focus)
        self.bind("<Control-Return>", self._next)
        self.start.trace_add("write", self._title)
        self.end.trace_add("write", self._title)
        self.text.bind("<<Modified>>", self._modified)
        self._refresh_rows(0)
        self.update_idletasks()
        width = max(780, self.winfo_reqwidth())
        height = max(500, self.winfo_reqheight())
        self.minsize(width, height)
        self.geometry(f"{max(940, width)}x{max(640, height)}")
        self.lift()

    def _build(self):
        main = ttk.Frame(self, padding=12)
        main.pack(fill="both", expand=True)
        bar = ttk.Frame(main)
        bar.pack(fill="x", pady=(0, 8))
        self.count_label = ttk.Label(bar)
        self.count_label.pack(side="left", padx=(0, 12))
        self.search = ttk.Entry(bar, textvariable=self.query, width=16)
        self.search.pack(side="left", fill="x", expand=True)
        self.search.bind("<Return>", self._find)
        ttk.Button(bar, text="查找下一个", command=self._find).pack(side="left", padx=6)
        self.review_button = ttk.Button(bar, command=lambda: self._find(flagged=True))
        self.review_button.pack(side="left")
        ttk.Button(bar, text="另存为…", command=lambda: self._save(True)).pack(side="right", padx=(6, 0))
        ttk.Button(bar, text="保存", command=self._save).pack(side="right", padx=(12, 0))

        body = ttk.Frame(main)
        body.pack(fill="both", expand=True)
        cols = ("index", "start", "end", "text", "review")
        self.tree = tree = ttk.Treeview(body, show="headings", selectmode="browse", height=7, columns=cols)
        for key, label, width in zip(cols, ("序号", "开始", "结束", "台词", "标记"), (56, 125, 125, 265, 108)):
            tree.heading(key, text=label)
            tree.column(key, width=width, minwidth=50, stretch=key == "text", anchor="w" if key == "text" else "center")
        scroll = ttk.Scrollbar(body, orient="vertical", command=tree.yview)
        tree.configure(yscrollcommand=scroll.set)
        tree.tag_configure("review", foreground="#8B4500", background="#FFF1D4")
        tree.tag_configure("modified", foreground="#145941", background="#E1F4EA")
        scroll.pack(side="right", fill="y")
        tree.pack(fill="both", expand=True)
        tree.bind("<<TreeviewSelect>>", self._select)
        tree.bind("<Double-1>", lambda _: self.text.focus_set())
        tree.bind("<Delete>", self._delete)
        tree.bind("<Control-z>", self._undo_delete)
        ttk.Label(main, textvariable=self.info, width=1).pack(fill="x", pady=(8, 5))
        controls = ttk.Frame(main)
        controls.pack(fill="x", pady=(0, 6))
        self.time_entries = []
        for title, var in (("开始", self.start), ("结束", self.end)):
            ttk.Label(controls, text=title).pack(side="left")
            entry = ttk.Entry(controls, textvariable=var, width=15)
            entry.pack(side="left", padx=(5, 10))
            self.time_entries.append(entry)
        self.play = ttk.Button(controls, text="试听片段", command=self._listen, state="disabled")
        self.play.pack(side="left")
        self.next_button = ttk.Button(controls, text="下一条", command=self._next)
        self.next_button.pack(side="right")
        self.prev_button = ttk.Button(controls, text="上一条", command=lambda: self._next(step=-1))
        self.prev_button.pack(side="right", padx=5)
        self.reset_button = ttk.Button(controls, text="还原本条", command=self._reset)
        self.reset_button.pack(side="right")
        self.text = tk.Text(main, height=3, width=20, wrap="word", font=("Microsoft YaHei UI", 11), undo=True)
        self.text.pack(fill="x")
        self.text.bind("<Control-Return>", self._next)
        footer = ttk.Frame(main)
        footer.pack(fill="x", pady=(6, 0))
        self.undo_button = ttk.Button(footer, text="撤销删除", command=self._undo_delete)
        self.undo_button.pack(side="right", padx=(6, 0))
        self.delete_button = ttk.Button(footer, text="删除本条", command=self._delete)
        self.delete_button.pack(side="right")
        ttk.Label(footer, textvariable=self.status, width=1).pack(side="left", fill="x", expand=True)

    def _refresh_rows(self, index: int):
        """Reindex the visible captions after a structural edit, keeping the viewport."""
        self.current = None
        rows = self.doc.rows
        numbered = (i for i, row in enumerate(rows) if not self._timed or row.value.start is not None)
        self.numbers = {i: n for n, i in enumerate(numbered, 1)}
        self.flagged = {i for i, row in enumerate(rows) if row.reason}
        self.count_label.configure(text=f"共 {len(self.numbers)} 条")
        self.review_button.configure(text=f"下一处待校对（{len(self.flagged)}）",
                                     state="normal" if self.flagged else "disabled")
        self.undo_button.configure(state="normal" if self.doc.can_undo_delete else "disabled")
        for entry in self.time_entries:
            entry.configure(state="normal" if rows and self.doc.kind == ".srt" else "readonly")
        self.reset_button.configure(state="normal" if rows else "disabled")
        top = self.tree.yview()[0]
        self.tree.delete(*self.tree.get_children())
        for i in range(len(rows)):
            self.tree.insert("", "end", iid=str(i), **self._item(i))
        if rows:
            self.tree.yview_moveto(top)
            self.text.configure(state="normal")
            self._goto(min(index, len(rows) - 1))
        else:
            self._set_fields("", "", "")
            self.text.configure(state="disabled")
            self.info.set("文件没有可编辑的台词。")
            for button in (self.play, self.delete_button, self.prev_button, self.next_button):
                button.configure(state="disabled")
            self._title()

    def _item(self, i: int):
        row = self.doc.rows[i]
        cue = row.value
        edited = i in self.doc.changes
        label = ("已改" if edited else "") + (" 待校对" if row.reason else "")
        tag = "modified" if edited else ("review" if row.reason else "")
        return dict(values=(self.numbers.get(i, ""), timestamp(cue.start), timestamp(cue.end),
                            cue.text.replace("\n", " "), label),
                    tags=(tag,))

    def _position(self, i: int) -> str:
        if i in self.numbers:
            return f"第 {self.numbers[i]} 条"
        return f"文本第 {self.doc.rows[i].first + 1} 行"

    def _fields(self):
        return self.start.get(), self.end.get(), self.text.get("1.0", "end-1c")

    def _draft(self, cue: Caption) -> bool:
        return self._fields() != (timestamp(cue.start), timestamp(cue.end), cue.text)

    def _dirty(self):
        return self.doc.dirty or (
            self.current is not None and self._draft(self.doc.rows[self.current].value)
        )

    def _title(self, *_):
        self.title(f"{'* ' if self._dirty() else ''}{self.doc.path.name} · 字幕校对 · voice2text")

    def _modified(self, _):
        if self.text.edit_modified():
            self.text.edit_modified(False)
            self._title()

    def _commit(self):
        i = self.current
        if i is None or not self._draft(self.doc.rows[i].value):
            return True
        try:
            self.doc.edit(i, self.text.get("1.0", "end-1c"), self.start.get(), self.end.get())
        except ValueError as exc:
            messagebox.showwarning("请检查当前台词", str(exc), parent=self)
            self.text.focus_set()
            return False
        self.tree.item(str(i), **self._item(i))
        self.start.set(timestamp(self.doc.rows[i].value.start))
        self.end.set(timestamp(self.doc.rows[i].value.end))
        self._title()
        return True

    def _set_fields(self, start, end, text):
        self.start.set(start)
        self.end.set(end)
        self.text.delete("1.0", "end")
        self.text.insert("1.0", text)
        self.text.edit_reset()
        self.text.edit_modified(False)

    def _load(self, i: int):
        self.current = i
        row = self.doc.rows[i]
        cue = row.value
        self._set_fields(timestamp(cue.start), timestamp(cue.end), cue.text)
        self.delete_button.configure(state="normal" if i in self.numbers else "disabled")
        self.prev_button.configure(state="normal" if i else "disabled")
        self.next_button.configure(state="normal" if i + 1 < len(self.doc.rows) else "disabled")
        self.info.set(f"{self._position(i)}　{row.reason or '编辑下方台词，切换行时保留修改，点击保存后写入文件。'}")
        can_play = self.audio and os.name == "nt" and cue.start is not None
        if not self._playing:
            self.play.configure(state="normal" if can_play else "disabled")
        self._title()

    def _select(self, _):
        selection = self.tree.selection()
        if selection and self.current != int(selection[0]):
            self._goto(int(selection[0]))

    def _goto(self, index: int):
        if not 0 <= index < len(self.doc.rows):
            return
        if self._commit():
            self._load(index)
        item = str(self.current)
        self.tree.selection_set(item)
        self.tree.focus(item)
        self.tree.see(item)

    def _reset(self):
        if self.current is not None:
            i = self.current
            self.doc.rows[i].value = self.doc.rows[i].original
            self.doc.changes.discard(i)
            self._load(i)
            self.tree.item(str(i), **self._item(i))

    def _delete(self, _=None):
        i = self.current
        if i not in self.numbers:
            return "break"
        position = self._position(i)
        # Deletion also works after erasing the input. In that case undo
        # restores the last complete caption, not a blank editing field.
        fields = self._fields()
        self._deleted_drafts.append(fields if fields[2].strip() else None)
        self.doc.delete(i)
        self._refresh_rows(i)
        self.tree.focus_set()
        self.status.set(f"已删除{position}，保存前可撤销。")
        return "break"

    def _undo_delete(self, _=None):
        if not self.doc.can_undo_delete or not self._commit():
            return "break"
        i = self.doc.undo_delete()
        self._refresh_rows(i)
        draft = self._deleted_drafts.pop()
        if draft is not None:
            self._set_fields(*draft)
        self.tree.focus_set()
        self.status.set(f"已恢复{self._position(i)}。")
        self._title()
        return "break"

    def _next(self, _=None, step=1):
        if self.current is not None:
            self._goto(self.current + step)
        return "break"

    def _find_focus(self, _):
        self.search.focus_set()
        self.search.selection_range(0, "end")
        return "break"

    def _find(self, _=None, flagged=False):
        query = self.query.get().strip().casefold()
        if not (query or flagged):
            self.search.focus_set()
            return
        if self.current is None or not self._commit():
            return
        total = len(self.doc.rows)
        for distance in range(1, total + 1):
            i = (self.current + distance) % total
            match = i in self.flagged if flagged else query in self.doc.rows[i].value.text.casefold()
            if match:
                self._goto(i)
                self.status.set(f"已定位到{self._position(i)}")
                return
        self.status.set("未找到匹配的台词。")

    def _save(self, as_copy=False):
        if not self._commit():
            return False
        dest = None
        if as_copy:
            p = self.doc.path
            name = filedialog.asksaveasfilename(
                parent=self, title="另存为新文件", initialdir=p.parent, initialfile=p.stem + "_校对" + p.suffix,
                defaultextension=p.suffix, filetypes=[(self.doc.kind.upper(), "*" + p.suffix)], confirmoverwrite=False,
            )
            if not name:
                return False
            dest = Path(name)
        elif not self.doc.dirty:
            self.status.set("当前文件没有未保存的修改。")
            return True
        try:
            backup = self.doc.save(dest)
        except (OSError, ValueError) as exc:
            reason = "文件已存在，请换一个新文件名。" if isinstance(exc, FileExistsError) else str(exc)
            messagebox.showerror("保存失败", reason, parent=self)
            return False
        self._deleted_drafts.clear()
        self._refresh_rows(self.current or 0)
        self.status.set(f"已保存，原稿备份为 {backup.name}" if backup else f"已另存为 {self.doc.path}")
        self._title()
        return True

    def _listen(self):
        if self._playing or not self.audio or self.current is None or not self._commit():
            return
        cue = self.doc.rows[self.current].value
        if cue.start is None:
            return
        cancel = self._playing = threading.Event()
        result = queue.Queue()
        self.play.configure(state="disabled")
        self.status.set("正在试听当前台词，最长 12 秒。")

        def worker():
            try:
                import winsound

                sound = _clip(self.audio, cue.start, cue.end)
                if not cancel.is_set():
                    winsound.PlaySound(sound, winsound.SND_MEMORY | winsound.SND_NODEFAULT)
                result.put("试听结束。")
            except Exception as exc:
                result.put(f"试听失败，{exc}")

        def poll():
            try:
                self.status.set(result.get_nowait())
            except queue.Empty:
                self.after(100, poll)
                return
            self._playing = None
            if self.current is not None and self.doc.rows[self.current].value.start is not None:
                self.play.configure(state="normal")

        threading.Thread(target=worker, daemon=True).start()
        self.after(100, poll)

    def request_close(self) -> bool:
        if self._dirty():
            answer = messagebox.askyesnocancel("未保存的修改", f"保存对 {self.doc.path.name} 的修改吗？", parent=self)
            if answer is None or (answer and not self._save()):
                return False
        if self._playing:
            self._playing.set()
        self.destroy()
        return True


def open_editor(parent, path: Path, *, review_path: Path | None = None, audio_path: Path | None = None,
                review_times: list[float] | None = None, review_indices: list[int] | None = None) -> SubtitleEditor | None:
    for child in parent.winfo_children():
        if isinstance(child, SubtitleEditor) and child.doc.path == path:
            child.deiconify()
            child.lift()
            return child
    try:
        doc = SubtitleDocument(path)
    except (ValueError, OSError) as exc:
        messagebox.showerror("打开失败", str(exc), parent=parent)
        return None
    try:
        marker = review_path if review_path and review_path.is_file() else None
        doc.mark_reviews(marker, review_times, review_indices)
    except (OSError, ValueError, TypeError, OverflowError) as exc:
        messagebox.showwarning("无法加载待校对标记", str(exc), parent=parent)
    audio = audio_path if audio_path and audio_path.is_file() else None
    return SubtitleEditor(parent, doc, audio)


def close_editors(parent) -> bool:
    return all(child.request_close() for child in parent.winfo_children() if isinstance(child, SubtitleEditor))
