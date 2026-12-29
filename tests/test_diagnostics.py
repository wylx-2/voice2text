"""Listening prompts are separate from the original recognition and review list."""

import unittest
from copy import deepcopy
from pathlib import Path
from unittest.mock import Mock, patch

from src.diagnostics import analyze, render_diagnostics, speech_spans
from src.job_control import JobCancelled
from src.quality import Cue


class DiagnosticsTests(unittest.TestCase):
    def test_outro_variants_need_extra_evidence_for_normal_thanks(self):
        cues = [
            Cue(1, 3, "ありがとうございました。"),
            Cue(4, 7, "ご 視聴いただき、ありがとうございました！"),
            Cue(8, 8.4, "ありがとうございました。"),
            Cue(9, 10.2, "ありがとうございます。", .45),
            Cue(11, 13, "前文。ありがとうございました", .9, "时间戳异常"),
            Cue(14, 17, "いつもありがとう。"),
        ]
        original = deepcopy(cues)
        findings = analyze(cues, 20)
        self.assertEqual([(f.index, f.kind) for f in findings],
                         [(i, "boilerplate") for i in (2, 3, 4, 5)])
        self.assertIn("每秒", findings[1].reason)
        self.assertEqual(cues, original)

    def test_script_aware_reading_speed_ignores_punctuation(self):
        cues = [Cue(0, .4, "えっ！？…"), Cue(1, 1.5, "かきくけこ。"),
                Cue(3, 3.5, "Fine now!"), Cue(6, 6.5, "Too many characters!")]
        findings = analyze(cues, 7)
        self.assertEqual([(f.index, f.kind) for f in findings], [(2, "fast"), (4, "fast")])

    def test_repeat_is_reported_once_and_resets_across_a_pause(self):
        cues = [Cue(i, i + 1, "繰り返す。") for i in [0, 1, 2, 3, 10, 11]]
        cues += [Cue(i, i + 1, "はい") for i in [12, 13, 14, 15]]
        cues.append(Cue(16, 20, "繰り返す、繰り返す、繰り返す。"))
        self.assertEqual([(f.index, f.kind) for f in analyze(cues, 21)], [(3, "repeat"), (11, "repeat")])

    def test_dense_syllables_are_flagged_only_when_uncertain(self):
        cues = [Cue(1, 5, "あ" * 8, .35), Cue(6, 10, "あ" * 8, .9), Cue(11, 13, "あ" * 3, .25)]
        item, = analyze(cues, 14)
        self.assertEqual((item.index, item.kind), (1, "repeat"))

    def test_long_blank_without_acoustic_evidence_is_not_a_miss(self):
        for spans in [None, [], [(10, 10.5)]]:
            result, = analyze([], 120, spans)
            self.assertEqual((result.start, result.end, result.kind, result.index), (0, 120, "gap", None))
        self.assertEqual(analyze([], 30), [])
        with self.assertRaises(ValueError):
            analyze([], float("nan"))

    def test_candidate_requires_uncovered_voice_beyond_both_caption_edges(self):
        cues = [Cue(3, 5, "前"), Cue(12, 15, "后")]
        self.assertEqual(analyze(cues, 18, [(2.4, 6.5), (10.3, 13.1), (14.6, 16.5)]), [])
        spans = [(6, 7.5), (8, 10), (0, 2), (15, 19)]
        findings = analyze(cues, 18, spans)
        self.assertEqual([(f.start, f.end) for f in findings], [(0, 2), (8, 10), (15.6, 18)])
        self.assertTrue(all(f.kind == "possible_miss" and f.index is None for f in findings))

    def test_report_has_times_and_indices_not_transcribed_content(self):
        findings = analyze([Cue(120, 120.4, "隐藏的台词")], 121, [(12, 16)])
        self.assertEqual([f.kind for f in findings], ["possible_miss", "fast"])
        report = render_diagnostics(findings, "第一轨")
        for value in ["第一轨", "疑似漏识别", "00:00:12,000 --> 00:00:16,000", "第 1 条", "00:02:00,400"]:
            self.assertIn(value, report)
        self.assertNotIn("隐藏的台词", report)
        self.assertIn("未发现", render_diagnostics([], "第一轨"))

    @patch("faster_whisper.vad.get_speech_timestamps")
    @patch("src.diagnostics.iter_audio_chunks_16k_mono")
    def test_vad_stream_preserves_absolute_times_and_passes_audio_options(self, decode, detect):
        detect.side_effect = [[{"start": 16000, "end": 48000}], [{"start": 8000, "end": 48000}]]
        decode.return_value = ((a, b, object()) for a, b in [(0, 120), (120, 122)])
        check = Mock()
        audio = {"extensions": [".wav"], "chunk_seconds": 3600, "normalize_loudness": False}
        result = speech_spans(Path("test.wav"), audio, check)
        self.assertEqual(result, [(1, 3), (120.5, 122)])
        options = decode.call_args.kwargs
        self.assertIs(options["check_control"], check)
        self.assertFalse(options["normalize_loudness"])
        self.assertNotIn("extensions", options)
        self.assertEqual(options["chunk_seconds"], 120)
        self.assertEqual(audio["chunk_seconds"], 3600)
        self.assertEqual(detect.call_args.args[1].speech_pad_ms, 0)

    @patch("faster_whisper.vad.get_speech_timestamps")
    @patch("src.diagnostics.iter_audio_chunks_16k_mono")
    def test_cancel_releases_audio_decoder(self, decode, detect):
        closed = []

        def read():
            try:
                yield 0, 1, object()
            finally:
                closed.append(True)

        decode.return_value = read()
        with self.assertRaises(JobCancelled):
            speech_spans(Path("test.wav"), {}, Mock(side_effect=[None, JobCancelled()]))
        self.assertEqual(closed, [True])
        detect.assert_not_called()


if __name__ == "__main__":
    unittest.main()
