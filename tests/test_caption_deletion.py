"""Caption removal and undo across the proofreading editor's file formats."""

import codecs
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from src.outputs import Track
from src.quality import Cue
from src.subtitles import SubtitleDocument
from src.writers import write_review, write_srt, write_txt


class CaptionDeletionTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)

    def document(self, filename, text):
        path = self.root / filename
        path.write_bytes(text.encode("utf-8"))
        return SubtitleDocument(path)

    def test_deleting_multiline_srt_renumbers_complete_blocks_and_preserves_format(self):
        first = "1\r\n00:00:00,100 --> 00:00:01,200\r\n开头\r\n\r\n"
        noise = "2\r\n00:00:01,300 --> 00:00:02,100\r\n杂音\r\n重复\r\n\r\n"
        last = "\r\n00:00:02,200  -->  00:00:03,500 position:50%\r\n尾声"
        doc = self.document("track.srt", "\ufeff" + first + noise + "3" + last)
        original = doc.path.read_bytes()
        doc.delete(1)
        self.assertEqual([r.value.text for r in doc.rows], ["开头", "尾声"])
        self.assertTrue(doc.dirty)
        self.assertFalse(doc.changes)
        self.assertEqual(doc.path.read_bytes(), original)
        backup = doc.save()
        self.assertEqual(backup.read_bytes(), original)
        self.assertEqual(doc.path.read_bytes(), codecs.BOM_UTF8 + (first + "2" + last).encode())
        self.assertFalse(doc.dirty)
        self.assertFalse(doc.can_undo_delete)

    def test_unnumbered_srt_stays_unnumbered(self):
        kept = "00:00:02,000 --> 00:00:03,000\n保留\n"
        doc = self.document("track.srt", "00:00:00,000 --> 00:00:01,000\n噪声\n\n" + kept)
        doc.delete(0)
        doc.save()
        self.assertEqual(doc.path.read_bytes(), kept.encode())

    def test_last_caption_can_be_restored_or_saved_as_empty(self):
        path = self.root / "noise.srt"
        write_srt([Cue(0, 1, "杂音")], path)
        original = path.read_bytes()
        doc = SubtitleDocument(path)
        doc.delete(0)
        self.assertEqual(doc.rows, [])
        self.assertTrue(doc.can_undo_delete)
        self.assertEqual(doc.undo_delete(), 0)
        self.assertFalse(doc.dirty)
        self.assertFalse(doc.can_undo_delete)
        self.assertEqual(doc.render(), original)
        doc.delete(0)
        doc.save()
        self.assertEqual(path.read_bytes().strip(), b"")
        self.assertEqual(Track("noise", {"srt": path}).pending(protect=True), {})
        self.assertEqual(SubtitleDocument(path).rows, [])

    def test_undo_restores_edited_row_and_reindexes_other_edits(self):
        doc = self.document("plain.txt", "甲\n乙\n丙\n丁\n")
        doc.edit(1, "乙改")
        doc.edit(3, "丁改")
        doc.delete(1)
        self.assertEqual(doc.changes, {2})
        doc.delete(0)
        doc.edit(0, "丙改")
        self.assertEqual(doc.changes, {0, 1})
        self.assertEqual(doc.undo_delete(), 0)
        self.assertEqual(doc.changes, {1, 2})
        self.assertEqual(doc.undo_delete(), 1)
        self.assertEqual(doc.changes, {1, 2, 3})
        self.assertFalse(doc.can_undo_delete)
        self.assertTrue(doc.dirty)
        doc.delete(2)
        doc.save()
        self.assertEqual(doc.path.read_bytes(), "甲\n乙改\n丁改\n".encode())

    def test_lrc_keeps_previous_end_and_existing_clear_markers(self):
        doc = self.document("test.lrc", "[ar:作者]\n[ti:标题]\n\n[00:00.00]前句\n"
                            "[00:01.25]噪声\n[00:02.00]后句\n[00:03.00]\n")
        kept = [doc.rows[i].value for i in (0, 2)]
        doc.delete(1)
        doc.save()
        rendered = doc.path.read_text(encoding="utf-8")
        self.assertTrue(rendered.startswith("[ar:作者]\n[ti:标题]\n\n"))
        self.assertIn("[00:01.25]\n", rendered)
        self.assertIn("[00:03.00]\n", rendered)
        self.assertEqual([r.value for r in SubtitleDocument(doc.path).rows], kept)

    def test_timed_txt_retains_heading_and_review_after_save_as(self):
        path = self.root / "track.txt"
        report = self.root / "review.txt"
        cues = [Cue(1, 2, "杂音", .2, "误识别"), Cue(4, 5, "后句", .4, "待核对")]
        write_txt(cues, path, "标题")
        write_review(cues, report, "标题")
        original = path.read_bytes()
        doc = SubtitleDocument(path)
        doc.mark_reviews(report)
        doc.delete(1)
        self.assertIn("待核对", doc.rows[1].reason)
        self.assertEqual(doc.undo_delete(), 1)
        self.assertIn("误识别", doc.rows[1].reason)
        doc.delete(1)
        copy = self.root / "copy.txt"
        doc.save(copy)
        self.assertEqual(path.read_bytes(), original)
        self.assertEqual(copy.read_text("utf-8"), "# 标题\n\n[00:04 - 00:05] 后句\n")
        self.assertFalse(doc.can_undo_delete)
        self.assertFalse(doc.dirty)
        reopened = SubtitleDocument(copy)
        reopened.mark_reviews(report)
        self.assertIn("待核对", reopened.rows[1].reason)

    def test_failed_save_does_not_discard_undo_or_overwrite_file(self):
        doc = self.document("original.txt", "前句\n杂音\n")
        original = doc.path.read_bytes()
        doc.delete(1)
        with patch("src.subtitles.os.replace", side_effect=PermissionError("locked")):
            with self.assertRaises(PermissionError):
                doc.save()
        self.assertEqual(doc.path.read_bytes(), original)
        self.assertTrue(doc.dirty)
        self.assertTrue(doc.can_undo_delete)
        self.assertEqual(doc.undo_delete(), 1)
        self.assertEqual(doc.render(), original)

    def test_txt_reopen_finds_shifted_flags_by_text_or_unique_time(self):
        path = self.root / "track.txt"
        report = self.root / "review.txt"
        cues = [Cue(1, 2, "杂音"), Cue(4.1, 4.3, "对话", .2, "听不清"),
                Cue(4.4, 4.8, "回答"), Cue(7, 8, "末句", .3, "紧接前句")]
        write_txt(cues, path, "标题")
        write_review(cues, report, "标题")
        doc = SubtitleDocument(path)
        doc.delete(1)
        doc.save()
        reopened = SubtitleDocument(path)
        reopened.mark_reviews(report)
        self.assertEqual([r.value.text for r in reopened.rows if r.reason], ["对话", "末句"])
        reopened.mark_reviews(times=[7], indices=[4])
        self.assertEqual([r.value.text for r in reopened.rows if r.reason], ["末句"])


if __name__ == "__main__":
    unittest.main()
