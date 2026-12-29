"""Guardrails for stable decoding, localized retries and acoustic loop checks."""

import json
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np

from src.job_control import JobControl
from src.quality import RawSegment, clean_segments, raw_segment
from src.refinement import _weak_clusters, check_loops, recover_whispers
from tests.test_quality import heard, mock_recognizer


class StableDecodeTests(unittest.TestCase):
    def test_stable_is_opt_in_and_retries_only_the_uncertain_window(self):
        original = [heard("前句。", 0, 1.8), heard("声です。", 2, 3, .3), heard("後。", 3.2, 4)]
        candidate = heard("声です！", .2, 1.2)
        tr = mock_recognizer(original, [candidate])
        cues, _, _ = tr.transcribe(np.ones(64000), stable_decode=True, retry_low_confidence=True)
        primary, retry = tr.model.transcribe.call_args_list
        self.assertEqual(primary.kwargs["temperature"], 0.0)
        self.assertEqual(primary.kwargs["no_repeat_ngram_size"], 8)
        self.assertEqual(len(retry.args[0]), 22400)
        self.assertEqual((cues[1].start, cues[1].end, cues[1].text), (2, 3, candidate.text))
        tr = mock_recognizer(original)
        tr.transcribe(np.ones(64000))
        self.assertNotIn("temperature", tr.model.transcribe.call_args.kwargs)

    def test_unrelated_or_misaligned_retry_does_not_replace_original(self):
        for alt in (heard("別の話", .5, 1.5), heard("声です", 1.2, 2),
                    heard("声です", .5, 1.5), heard("声ですですですです", .5, 1.5)):
            with self.subTest(candidate=alt.text):
                tr = mock_recognizer([heard("声です。", 1, 2, .35)], [alt])
                tr.hallucination_patterns = (r"^声です$",)
                cues, _, _ = tr.transcribe(np.ones(48000), stable_decode=True, retry_low_confidence=True)
                self.assertEqual(cues[0].text, "声です。")
                self.assertEqual(cues[0].confidence, .35)

    def test_combined_hint_budget_is_checked_before_decoding(self):
        tr = mock_recognizer([])
        tr.model.max_length = 448
        tr.model.hf_tokenizer.encode.return_value = SimpleNamespace(ids=range(112))
        with self.assertRaisesRegex(ValueError, "提示"):
            tr.transcribe(np.ones(16000), hotwords="青空", initial_prompt="文章")
        tr.model.transcribe.assert_not_called()
        tr.transcribe(np.ones(16000), hotwords="青空")
        self.assertEqual(tr.model.transcribe.call_args.kwargs["hotwords"], "青空")


class AcousticTests(unittest.TestCase):
    def setUp(self):
        self.parts = [heard("カタ" * (1 + n % 2), 116 + n, 117 + n) for n in range(6)]
        self.audio = np.ones(24 * 16000, dtype=np.float32)

    @patch("src.refinement._voices", return_value=[])
    def test_noise_cluster_survives_cache_and_is_reversible(self, vad):
        result = check_loops(self.parts, self.audio, 100, Mock(), [], JobControl())
        stored = [raw_segment(row) for row in json.loads(json.dumps(result))]
        self.assertFalse(clean_segments(stored))
        self.assertEqual(len(clean_segments(stored, keep_noise_repeats=True)), 6)
        self.assertTrue(all(not r.refinement for r in self.parts))
        self.assertTrue(all(r.refinement == "noise_repeat" for r in stored))
        vad.assert_called_once()

    @patch("src.refinement._voices", return_value=[])
    def test_intra_segment_loop_requires_two_low_scores_and_no_voice(self, vad):
        weak = heard("はぁはぁはぁはぁは", 1, 5, .3)
        for item in [heard("はぁはぁはぁはぁは", 1, 5), weak._replace(avg_logprob=-.25),
                     weak._replace(end=1.4), heard("はい", 1, 4, .2)]:
            self.assertEqual(check_loops([item], self.audio, 0, Mock(), [], JobControl()), [item])
        vad.assert_not_called()
        result = check_loops([weak], self.audio, 0, Mock(), [], JobControl())
        self.assertEqual(result[0].refinement, "noise_repeat")
        vad.return_value = [{"start": 2 * 16000, "end": 3 * 16000}]
        self.assertEqual(check_loops([weak], self.audio, 0, Mock(), [], JobControl()), [weak])

    @patch("faster_whisper.vad.get_speech_timestamps")
    def test_short_voice_bursts_need_both_proximity_and_duration(self, detect):
        detect.return_value = [{"start": round(a * 16000), "end": round(b * 16000)}
                               for a, b in [(0, .2), (.6, .8), (1, 1.2), (5, 7), (8, 8.5),
                                            (10, 10.5), (12, 12.5)]]
        self.assertEqual(list(_weak_clusters(self.audio)), [[(8, 8.5), (10, 10.5), (12, 12.5)]])

    @patch("src.refinement._weak_clusters", return_value=[[(1, 1.6), (3, 3.6), (5, 5.6)]])
    def test_gap_candidates_need_one_good_match_per_burst(self, detect):
        hits = [heard("声", start, start + .6) for start in (101.5, 103.5, 105.5)]
        for bad in [hits[:1], hits[::-1], [hits[0]._replace(no_speech_prob=.9), *hits[1:]],
                    [heard("声", s.start, s.end, .5) for s in hits]]:
            result = recover_whispers([], self.audio, 100, Mock(return_value=bad), [], JobControl())
            self.assertEqual(result, [])
        good = recover_whispers([], self.audio, 100, Mock(return_value=hits), [], JobControl())
        self.assertEqual([s.start for s in good], [s.start for s in hits])
        self.assertTrue(all(s.refinement == "recovered" for s in good))
        self.assertTrue(all("间隙补识" in c.review_reason for c in clean_segments(good)))

    @patch("src.refinement._weak_clusters", return_value=[[(1, 1.6), (3, 3.6), (5, 5.6)]])
    def test_whisper_mode_decodes_only_the_candidate_window(self, detect):
        hits = [heard("声", t, t + .6) for t in (.45, 2.45, 4.45)]
        tr = mock_recognizer([], hits)
        cues, count, _ = tr.transcribe(self.audio, stable_decode=True,
                                       retry_low_confidence=True, whisper_gaps=True)
        self.assertEqual((count, len(cues)), (3, 3))
        self.assertEqual(len(tr.model.transcribe.call_args.args[0]), 88000)
        self.assertAlmostEqual(cues[0].start, 1.5)

    @patch("src.refinement._voices")
    def test_short_or_widely_spaced_replies_are_not_suppressed(self, vad):
        for rows in (self.parts[:4], [heard("好", n * 4, n * 4 + 1) for n in range(6)]):
            self.assertEqual(check_loops(rows, self.audio, 0, Mock(), [], JobControl()), rows)
        vad.assert_not_called()

    @patch("src.refinement._weak_clusters", return_value=[[(1, 1.6), (3, 3.6), (5, 5.6)]])
    def test_gap_normalization_honors_limits_and_preserves_source(self, detect):
        for options in [None, (.25, 2.)]:
            tr = mock_recognizer([], [])
            audio = np.full_like(self.audio, .001)
            tr.transcribe(audio, stable_decode=True, retry_low_confidence=True,
                          whisper_gaps=True, gap_normalization=options)
            clip = tr.model.transcribe.call_args.args[0]
            self.assertAlmostEqual(float(clip.max()), .001 if options is None else .00196)
            self.assertTrue(np.all(audio == .001))

    @patch("src.refinement._voices", return_value=[{"start": 10 * 16000, "end": 11 * 16000}])
    def test_even_one_overlapping_voice_preserves_the_group(self, vad):
        decode = Mock()
        result = check_loops(self.parts, self.audio, 100, decode, [], JobControl())
        self.assertEqual(result, self.parts)
        decode.assert_not_called()

    @patch("src.refinement._voices", return_value=[{"start": 16000, "end": 48000}])
    def test_gap_recovery_stays_on_the_absolute_timeline_and_is_flagged(self, vad):
        decode = Mock(return_value=[heard("原声", 107, 108), heard("片尾", 108, 109)])
        result = check_loops(self.parts, self.audio, 100, decode, ["^片尾"], JobControl())
        decode.assert_called_once_with(107, 109)
        cue, = clean_segments(result)
        self.assertEqual((cue.start, cue.end, cue.text), (107, 108, "原声"))
        self.assertIn("间隙补识", cue.review_reason)
        self.assertEqual(raw_segment([1, 2, "旧版", None, None, []]), RawSegment(1, 2, "旧版"))
        with self.assertRaises(ValueError):
            raw_segment([1, 2, "旧版", None, None, [], "corrupt"])

    @patch("src.refinement._voices", return_value=[{"start": 16000, "end": 48000}])
    def test_gap_redecode_uses_current_chunk_offset(self, vad):
        relative = [s._replace(start=s.start - 100, end=s.end - 100,
                               words=()) for s in self.parts]
        tr = mock_recognizer(relative, [heard("補足。", .25, 1.75)])
        cues, _, duration = tr.transcribe_chunks([(100, 124, self.audio)],
                                                  stable_decode=True, retry_low_confidence=True)
        self.assertEqual(duration, 124)
        cue, = cues
        self.assertEqual((cue.start, cue.end, cue.text), (107.25, 108.75, "補足。"))
        self.assertEqual(len(tr.model.transcribe.call_args.args[0]), 32000)
