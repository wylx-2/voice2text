"""Exercise the proofreading controls with real Tk widgets, kept off screen."""

import tempfile
import tkinter as tk
import unittest
from pathlib import Path
from unittest.mock import patch

from src.editor import SubtitleEditor
from src.quality import Cue
from src.subtitles import SubtitleDocument
from src.writers import write_srt, write_txt


class HiddenEditor(SubtitleEditor):
    def _build(self):
        self.withdraw()
        super()._build()


class EditorWindowTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        try:
            cls.root = tk.Tk()
        except tk.TclError as exc:
            raise unittest.SkipTest(f"Tk display unavailable: {exc}") from exc
        cls.root.withdraw()
        cls.addClassCleanup(cls.root.destroy)

    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.folder = Path(temp.name)
        dialogs = patch("src.editor.messagebox")
        self.dialogs = dialogs.start()
        self.addCleanup(dialogs.stop)

    def editor(self, doc):
        window = HiddenEditor(self.root, doc, None)
        self.addCleanup(window.destroy)
        self.root.update()
        return window

    def test_delete_updates_selection_flags_and_shortcuts_and_preserves_draft(self):
        path = self.folder / "track.srt"
        write_srt([Cue(i, i + 1, t) for i, t in enumerate(("开场", "噪音", "对白", "结尾"))], path)
        original = path.read_bytes()
        doc = SubtitleDocument(path)
        doc.mark_reviews(times=[1, 3])
        window = self.editor(doc)
        self.assertTrue(window.tree.bind("<Delete>"))
        self.assertTrue(window.tree.bind("<Control-z>"))
        self.assertFalse(window.bind("<Delete>"))
        self.assertFalse(window.text.bind("<Delete>"))
        window.review_button.invoke()
        window.text.insert("end", "草稿")
        window.delete_button.invoke()
        self.root.update()
        self.assertEqual(window.count_label.cget("text"), "共 3 条")
        self.assertEqual(window.flagged, {2})
        self.assertEqual(window.tree.selection(), ("1",))
        self.assertEqual(window.text.get("1.0", "end-1c"), "对白")
        self.assertTrue(window._dirty())
        window.review_button.invoke()
        self.assertEqual(window.current, 2)
        window.delete_button.invoke()
        self.assertEqual(window.current, 1)
        self.assertTrue(window.review_button.instate(["disabled"]))
        window.undo_button.invoke()
        window.undo_button.invoke()
        self.root.update()
        self.assertEqual(window.flagged, {1, 3})
        self.assertEqual(window.text.get("1.0", "end-1c"), "噪音草稿")
        self.assertTrue(window._dirty())
        self.assertTrue(window.undo_button.instate(["disabled"]))
        self.assertEqual(path.read_bytes(), original)
        window.reset_button.invoke()
        self.assertFalse(window._dirty())

    def test_last_row_can_be_deleted_even_with_empty_input(self):
        path = self.folder / "empty.srt"
        write_srt([Cue(0, 1, "误识别")], path)
        window = self.editor(SubtitleDocument(path))
        window.text.delete("1.0", "end")
        window.delete_button.invoke()
        self.root.update()
        self.assertIsNone(window.current)
        self.assertEqual(window.tree.get_children(), ())
        self.assertTrue(window.delete_button.instate(["disabled"]))
        self.assertTrue(window.play.instate(["disabled"]))
        self.assertEqual(str(window.text.cget("state")), "disabled")
        self.dialogs.askyesnocancel.return_value = None
        self.assertFalse(window.request_close())
        self.dialogs.askyesnocancel.assert_called_once()
        window.undo_button.invoke()
        self.assertEqual(window.current, 0)
        self.assertEqual(str(window.text.cget("state")), "normal")
        self.assertEqual(window.text.get("1.0", "end-1c"), "误识别")
        window.delete_button.invoke()
        self.assertTrue(window._save())
        self.assertFalse(window._dirty())
        self.assertTrue(window.undo_button.instate(["disabled"]))
        self.assertEqual(SubtitleDocument(path).rows, [])
        self.dialogs.showwarning.assert_not_called()

    def test_timed_txt_heading_is_protected_and_failed_save_keeps_undo(self):
        path = self.folder / "timed.txt"
        write_txt([Cue(0, 1, "音效")], path, "标题")
        window = self.editor(SubtitleDocument(path))
        self.assertTrue(window.delete_button.instate(["disabled"]))
        window._next()
        window.delete_button.invoke()
        self.assertEqual(window.numbers, {})
        self.assertTrue(window.delete_button.instate(["disabled"]))
        path.write_bytes(b"external")
        self.assertFalse(window._save())
        self.dialogs.showerror.assert_called_once()
        self.assertTrue(window._dirty())
        window.undo_button.invoke()
        self.assertEqual(window.numbers, {1: 1})
        self.assertEqual(window.current, 1)
        self.assertEqual(path.read_bytes(), b"external")
