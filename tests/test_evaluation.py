"""Offline SRT comparisons with synthetic data and independent small edit-distance checks."""

import io
import json
import random
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path

from src.evaluation import _edits, compare, main, normalize
from src.quality import Cue
from src.writers import write_srt


class EvaluationTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.before, self.after, self.ref = [self.root / p for p in ("旧", "新", "人工稿")]
        for p in (self.before, self.after, self.ref):
            p.mkdir()
        self.output = self.root / "对比结果"

    @staticmethod
    def write(folder, *texts, name="CD1/01.srt"):
        write_srt([Cue(i, i + .75, t) for i, t in enumerate(texts)], folder / name)

    def run_cli(self, *args):
        out = io.StringIO()
        with redirect_stdout(out), redirect_stderr(out):
            code = main([str(p) for p in (self.before, self.after, *args)])
        return code, out.getvalue()

    def test_hirschberg_edits_reconstruct_target_at_minimum_cost(self):
        rng = random.Random(13)
        for _ in range(200):
            a, b = ("".join(rng.choices("あば漢🈁", k=rng.randrange(15))) for _ in range(2))
            row = list(range(len(b) + 1))
            for i, left in enumerate(a, 1):
                current = [i]
                for j, right in enumerate(b, 1):
                    current.append(min(row[j] + 1, current[-1] + 1, row[j - 1] + (left != right)))
                row = current
            edits = list(_edits(a, b))
            self.assertEqual(len(edits), row[-1])
            i = j = 0
            for x, y, kind in edits:
                self.assertEqual(a[i:x], b[j:y])
                i = x + (kind != "insertions")
                j = y + (kind != "deletions")
            self.assertEqual(a[i:], b[j:])

    def test_normalization_ignores_split_punctuation_width_and_case(self):
        self.assertEqual(normalize(" Ａb…\nｶﾞｰ！１２ "), "abガー12")
        self.write(self.before, "ひとり、", "ふたり！")
        self.write(self.after, "ひとり　ふたり")
        report = compare(self.before, self.after)
        self.assertEqual(report["summary"]["edits"], 0)
        self.assertEqual(report["summary"]["candidates"], 0)
        self.assertNotIn("after_cer", report["summary"])

    def test_missing_or_extra_lines_have_one_sided_listening_times(self):
        self.write(self.before, "朝", "昼", "夜")
        self.write(self.after, "朝", "夜")
        self.write(self.before, "春", name="CD2/01.srt")
        self.write(self.after, "春", "夏", name="CD2/01.srt")
        code, log = self.run_cli("--output", self.output)
        self.assertEqual(code, 0)
        self.assertNotIn("昼", log)
        report = json.loads((self.output / "summary.json").read_text("utf-8"))
        summary = report["summary"]
        self.assertEqual((summary["deletions"], summary["insertions"]), (1, 1))
        self.assertEqual(summary["change_rate"], 2 / 4)
        self.assertEqual(summary["candidates"], 2)
        reviews = (self.output / "review.txt").read_text("utf-8")
        self.assertIn("旧版  #2  00:00:01,000 --> 00:00:01,750  昼", reviews)
        self.assertIn("新版  #2  00:00:01,000 --> 00:00:01,750  夏", reviews)

    def test_cer_uses_only_paired_references_and_a_character_weighted_denominator(self):
        self.write(self.ref, "一")
        self.write(self.before, "二")
        self.write(self.after, "一")
        self.write(self.ref, "三四五", name="02.srt")
        self.write(self.before, "三四", name="02.srt")
        self.write(self.after, "三四五六", name="02.srt")
        self.write(self.before, "旧", name="03.srt")
        self.write(self.after, "新内容", name="03.srt")
        report = compare(self.before, self.after, self.ref)
        total = report["summary"]
        self.assertEqual(total["paired_tracks"], 3)
        self.assertEqual(total["reference_tracks"], 2)
        self.assertEqual(total["reference_chars"], 4)
        self.assertEqual(total["before_cer"], 2 / 4)
        self.assertEqual(total["after_cer"], 1 / 4)
        self.assertEqual(report["missing"]["reference"], ["03.srt"])
        self.assertEqual(self.run_cli("--reference", self.ref)[0], 0)

    def test_empty_track_preserves_insertions_and_has_no_rate(self):
        self.write(self.before)
        self.write(self.after, "追加")
        self.write(self.ref)
        total = compare(self.before, self.after, self.ref)["summary"]
        self.assertIsNone(total["change_rate"])
        self.assertIsNone(total["after_cer"])
        self.assertEqual(total["after_errors"], 2)
        self.assertEqual(total["insertions"], 2)

    def test_missing_take_does_not_hide_unmatched_files_or_score_those_tracks(self):
        self.write(self.before, "甲")
        self.write(self.after, "甲")
        self.write(self.before, "乙", name="02.srt")
        self.write(self.after, "丙", name="03.srt")
        self.write(self.ref, "乙", name="02.srt")
        report = compare(self.before, self.after, self.ref)
        self.assertEqual(report["missing"]["after"], ["02.srt"])
        self.assertEqual(report["missing"]["before"], ["03.srt"])
        self.assertEqual(report["missing"]["unused_reference"], ["02.srt"])
        self.assertEqual(report["summary"]["before_chars"], 1)
        self.assertEqual(self.run_cli()[0], 2)
        self.assertEqual(self.run_cli("--reference", self.ref)[0], 1)

    def test_no_matches_invalid_file_and_preexisting_output_are_visible_failures(self):
        self.assertEqual(self.run_cli()[0], 1)
        self.write(self.before, "旧")
        self.write(self.after, "新")
        source = self.before / "CD1/01.srt"
        saved = source.read_bytes()
        self.assertEqual(self.run_cli("--output", self.before)[0], 1)
        self.assertEqual(source.read_bytes(), saved)
        self.assertFalse((self.before / "summary.json").exists())
        source.write_text("无时间轴", encoding="utf-8")
        code, log = self.run_cli("--output", self.output)
        self.assertEqual(code, 1)
        self.assertIn("01.srt", log)
        self.assertFalse(self.output.exists())


if __name__ == "__main__":
    unittest.main()
