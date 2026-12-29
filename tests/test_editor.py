import codecs
import io
import tempfile
import unittest
import wave
from pathlib import Path
from unittest.mock import Mock, patch

from src.editor import _clip
from src.quality import Cue
from src.subtitles import SubtitleDocument, milliseconds, timestamp
from src.writers import write_lrc, write_review, write_srt, write_txt


class SubtitleTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.srt = self.root / "第1话.srt"
        self.lrc = self.srt.with_suffix(".lrc")
        self.txt = self.srt.with_suffix(".txt")
        self.report = self.root / "reviews" / "第1话.txt"
        self.cues = [
            Cue(.1, 2.001, "引子"),
            Cue(4.025, 5, "这里需要校对。", .35, "识别置信度低"),
            Cue(6, 7.125, "结束。"),
        ]
        write_srt(self.cues, self.srt)
        write_lrc(self.cues, self.lrc, "标题")
        write_txt(self.cues, self.txt, "第1话")
        write_review(self.cues, self.report, "第1话")

    def test_roundtrip_and_review_markers(self):
        for path in (self.srt, self.lrc, self.txt):
            with self.subTest(kind=path.suffix):
                doc = SubtitleDocument(path)
                self.assertEqual(doc.render(), path.read_bytes())
                doc.mark_reviews(self.report)
                hits = [row for row in doc.rows if row.reason]
                self.assertEqual(len(hits), 1)
                self.assertIn("0.35", hits[0].reason)
                self.assertEqual(hits[0].value.text, self.cues[1].text)
                doc.mark_reviews(times=[self.cues[1].start])
                hits = [row for row in doc.rows if row.reason]
                self.assertEqual(len(hits), 1)
                self.assertEqual(hits[0].reason, "待校对")

    def test_stale_review_ignored_if_only_ordinal_matches(self):
        write_srt([Cue(0, 1, "其他"), Cue(4.025, 5, "已改过")], self.srt)
        doc = SubtitleDocument(self.srt)
        doc.mark_reviews(self.report)
        self.assertFalse(any(row.reason for row in doc.rows))
        write_srt(self.cues[1:], self.srt)
        doc = SubtitleDocument(self.srt)
        doc.mark_reviews(self.report)
        self.assertTrue(doc.rows[0].reason)

    def test_txt_repeated_words_use_timed_ordinals_and_keep_separate_reasons(self):
        cues = [
            Cue(4.1, 4.2, "嗯", .2, "识别置信度低"),
            Cue(4.2, 4.4, "嗯"),
            Cue(4.4, 4.6, "嗯", .5, "连续重复"),
            Cue(4.6, 5.5, "嗯"),
        ]
        write_txt(cues, self.txt, "第1话")
        write_review(cues, self.report, "第1话")
        self.txt.write_text("Intro\n" + self.txt.read_text("utf-8"), encoding="utf-8")
        doc = SubtitleDocument(self.txt)
        doc.mark_reviews(self.report, times=[4.2], indices=[2])
        self.assertEqual([i for i, r in enumerate(doc.rows) if r.reason], [2, 4])
        self.assertIn("0.20", doc.rows[2].reason)
        self.assertIn("连续重复", doc.rows[4].reason)
        doc.edit(2, "校对完成")
        doc.mark_reviews(self.report)
        self.assertEqual([i for i, r in enumerate(doc.rows) if r.reason], [4])

    def test_txt_report_matches_rounded_milliseconds_at_second_boundary(self):
        cues = [
            Cue(2.9999, 3.9999, "甲", .3, "识别置信度低"),
            Cue(4, 4.5, "乙"),
        ]
        write_txt(cues, self.txt, "第1话")
        write_review(cues, self.report, "第1话")
        doc = SubtitleDocument(self.txt)
        self.assertEqual(doc.rows[1].value.start, 2000)
        doc.mark_reviews(self.report)
        self.assertEqual([i for i, r in enumerate(doc.rows) if r.reason], [1])
        doc.mark_reviews(times=[2.9999], indices=[1])
        self.assertEqual([i for i, r in enumerate(doc.rows) if r.reason], [1])

    def test_txt_report_handles_shifted_rows_and_stale_text(self):
        write_txt(self.cues[1:], self.txt, "第1话")
        doc = SubtitleDocument(self.txt)
        doc.mark_reviews(self.report)
        self.assertEqual([i for i, r in enumerate(doc.rows) if r.reason], [1])
        doc.edit(1, "已校对")
        doc.mark_reviews(self.report)
        self.assertFalse(any(r.reason for r in doc.rows))

    def test_txt_history_matches_indices_or_unambiguous_legacy_times(self):
        cues = [Cue(4.1, 4.5, "嗯"), Cue(4.5, 5.1, "嗯"), Cue(6.2, 7, "尾声")]
        write_txt(cues, self.txt, "第1话")
        doc = SubtitleDocument(self.txt)
        doc.mark_reviews(times=[4.5, 6.2], indices=[2, 3])
        self.assertEqual([i for i, r in enumerate(doc.rows) if r.reason], [2, 3])
        doc.mark_reviews(times=[4.5, 6.2])
        self.assertEqual([i for i, r in enumerate(doc.rows) if r.reason], [3])
        doc.mark_reviews(times=[4.1, 4.5])
        self.assertEqual([i for i, r in enumerate(doc.rows) if r.reason], [1, 2])
        doc.mark_reviews(times=[4.1], indices=[3])
        self.assertFalse(any(r.reason for r in doc.rows))

    def test_srt_preserves_metadata_formatting_and_multiline_text(self):
        source = codecs.BOM_UTF8 + (
            "11\r\n00:00:00,100  -->  00:00:01,100 position:50%\r\nFirst\r\nline\r\n\r\n"
            "12\r\n00:00:04,002 --> 00:00:06,010\r\nNext"
        ).encode()
        self.srt.write_bytes(source)
        doc = SubtitleDocument(self.srt)
        self.assertEqual(doc.rows[0].value.text, "First\nline")
        doc.edit(0, "你好\n世界\n！", "00:00:00,100", "00:00:01,200")
        backup = doc.save()
        self.assertEqual(backup.read_bytes(), source)
        self.assertEqual(self.srt.read_bytes(), source.replace(b"First\r\nline", "你好\r\n世界\r\n！".encode())
                         .replace(b"01,100", b"01,200"))
        self.assertFalse(doc.changes)
        doc.edit(1, "最后", "00:00:04,002", "00:00:06,010")
        self.assertNotEqual(doc.save(), backup)
        self.assertEqual(backup.read_bytes(), source)
        self.assertTrue(self.srt.read_bytes().endswith("最后".encode()))

    def test_invalid_times_overlap_or_blank_lines_are_rejected(self):
        doc = SubtitleDocument(self.srt)
        for left, right in (("00:01:00,500", "00:00:01,222"), ("11", "11"),
                            ("00:00:01,990", "00:00:03,100"), ("00:00:05,000", "00:00:06,001")):
            with self.subTest(left=left), self.assertRaises(ValueError):
                doc.edit(1, "修改", left, right)
        for text in ("", " ", "\n", "中间\n \n空行"):
            with self.assertRaises(ValueError):
                doc.edit(1, text, "00:00:04,300", "00:00:05,200")
        self.assertFalse(doc.changes)
        self.assertEqual(timestamp(milliseconds("100:05:11,759")), "100:05:11,759")

    def test_reverting_a_previous_edit_cannot_create_overlapping_cues(self):
        doc = SubtitleDocument(self.srt)
        doc.edit(0, "引子", "00:00:00,100", "00:00:01,000")
        doc.edit(1, "接下句", "00:00:01,500", "00:00:05,000")
        doc.edit(0, "引子", "00:00:00,100", "00:00:02,001")
        with self.assertRaisesRegex(ValueError, "重叠"):
            doc.save()
        self.assertNotIn("接下句", self.srt.read_text("utf-8"))

    def test_lrc_preserves_multi_timestamp_labels_and_clear_markers(self):
        self.lrc.write_text("[ar:名字]\n\n[123:22.17][124:12.0]旧文\n[124:22.349]\n", encoding="utf-8")
        doc = SubtitleDocument(self.lrc)
        self.assertEqual(len(doc.rows), 1)
        self.assertEqual(doc.rows[0].value.start, 7402170)
        self.assertEqual(doc.rows[0].value.end, 7462349)
        with self.assertRaises(ValueError):
            doc.edit(0, "不能\n换行")
        doc.edit(0, "已校对")
        self.assertEqual(doc.render(), self.lrc.read_bytes().replace("旧文".encode(), "已校对".encode()))

    def test_txt_preserves_time_markers_and_plain_text(self):
        self.txt.write_bytes("章节一\n[10:30:00 - 10:30:03] 原稿\n尾声\n".encode())
        doc = SubtitleDocument(self.txt)
        self.assertIsNone(doc.rows[0].value.start)
        self.assertEqual(doc.rows[1].value.start, 37800000)
        doc.edit(1, "校对稿")
        self.assertIn("[10:30:00 - 10:30:03] 校对稿", doc.render().decode())
        doc.edit(1, "原稿")
        self.assertFalse(doc.changes)

    def test_external_changes_refuse_overwrite_but_allow_save_as(self):
        doc = SubtitleDocument(self.txt)
        doc.edit(1, "校对")
        self.txt.write_bytes(b"manual")
        with self.assertRaisesRegex(ValueError, "外部"):
            doc.save()
        self.assertEqual(self.txt.read_bytes(), b"manual")
        with self.assertRaises(FileExistsError):
            doc.save(self.report)
        with self.assertRaises(ValueError):
            doc.save(self.srt)
        copy = self.root / "校对.txt"
        doc.save(copy)
        self.assertEqual(doc.path, copy)
        self.assertIn("校对", copy.read_text(encoding="utf-8"))
        self.assertFalse(doc.changes)
        self.assertEqual(self.txt.read_bytes(), b"manual")

    def test_failed_atomic_write_retains_edits_and_original(self):
        original = self.lrc.read_bytes()
        doc = SubtitleDocument(self.lrc)
        doc.edit(0, "变更")
        with patch("src.subtitles.os.replace", side_effect=PermissionError("locked")):
            with self.assertRaises(PermissionError):
                doc.save()
        self.assertTrue(doc.changes)
        self.assertEqual(self.lrc.read_bytes(), original)
        self.assertFalse(list(self.root.glob("*.tmp")))

    def test_invalid_input_cannot_destroy_files(self):
        for data in (b"invalid", b"\0", b"\xff", b"1\n00:00:00,100 --> 00:00:01,000"):
            self.srt.write_bytes(data)
            with self.assertRaises(ValueError):
                SubtitleDocument(self.srt)
            self.assertEqual(self.srt.read_bytes(), data)
        self.srt.write_bytes(b"")
        self.assertFalse(SubtitleDocument(self.srt).rows)

    def test_cannot_accidentally_insert_lrc_metadata(self):
        original = self.lrc.read_bytes()
        doc = SubtitleDocument(self.lrc)
        doc.edit(0, "[00:44.10]校对")
        with self.assertRaises(ValueError):
            doc.save()
        self.assertTrue(doc.changes)
        self.assertEqual(original, self.lrc.read_bytes())

    @patch("src.editor.subprocess.run", return_value=Mock(returncode=0, stdout=b"\1\0" * 160))
    @patch("src.audio_loader.find_ffmpeg", return_value="ffmpeg")
    def test_playback_decodes_only_a_bounded_local_excerpt(self, _, run):
        clip = _clip(self.root / "测试.m4b", 12345, 98543)
        args = run.call_args.args[0]
        self.assertEqual(args[args.index("-ss") + 1], "12.195")
        self.assertEqual(args[args.index("-t") + 1], "12.000")
        with wave.open(io.BytesIO(clip)) as wav:
            self.assertEqual((wav.getframerate(), wav.getnchannels(), wav.getnframes()), (16000, 1, 160))


if __name__ == "__main__":
    unittest.main()
