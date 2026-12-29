"""Offline quality checks. No model downloads or GPU are needed."""

import json
import math
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np

from src.quality import Cue, RawSegment, Word, clean_segments, raw_segment
from src.transcriber import LocalWhisperTranscriber, resolve_device


def heard(text, start, end, score=0.95):
    return RawSegment(start, end, text, math.log(score), 0.1, (Word(start, end, text, score),))


def mock_recognizer(*responses):
    tr = LocalWhisperTranscriber.__new__(LocalWhisperTranscriber)
    tr.hallucination_patterns = ()
    tr.model = Mock()
    tr.model.transcribe.side_effect = [
        (iter(segments), SimpleNamespace(language="ja")) for segments in responses
    ]
    return tr


class CleanupTest(unittest.TestCase):
    def test_cache_round_trip_preserves_words_and_scores(self):
        original = heard("こんにちは", 0.0, 2.2)
        self.assertEqual(raw_segment(json.loads(json.dumps(original))), original)
        self.assertEqual(raw_segment([0, 1, "旧格式"]), RawSegment(0, 1, "旧格式"))
        broken = [1, 2, "声", float("-inf"), float("nan"), [[1, 2, "声", float("nan")]]]
        self.assertEqual(raw_segment(broken), RawSegment(1, 2, "声", words=(Word(1, 2, "声"),)))
        with self.assertRaises(ValueError):
            raw_segment([float("nan"), 1, "nan"])

    def test_repeat_filter_resets_after_silence(self):
        items = [(t, t + 0.4, "はい") for t in (0, 1, 2, 100, 200)]
        self.assertEqual([c.start for c in clean_segments(items)], [0, 1, 100, 200])
        self.assertEqual(len(clean_segments(items, repeat_window_sec=0)), 5)

    def test_confident_repetitions_are_flagged_instead_of_removed(self):
        items = [heard("はい", t, t + 0.4) for t in (0, 1, 2)]
        cues = clean_segments(items)
        self.assertEqual(len(cues), 3)
        self.assertIn("连续重复", cues[-1].review_reason)
        items[-1] = heard("はい", 2, 2.4, 0.1)
        self.assertEqual(len(clean_segments(items)), 2)

    def test_split_sentences_and_pauses_without_inventing_timestamps(self):
        words = (Word(1, 2, "早安。", 0.9), Word(2, 2.4, "好", 0.2), Word(3.3, 4, "久", 0.8))
        raw = RawSegment(0.9, 4.1, "早安。好久", words=words)
        cues = clean_segments([raw])
        self.assertEqual([(c.start, c.end, c.text) for c in cues], [(1, 2, "早安。"), (2, 2.4, "好"), (3.3, 4, "久")])
        self.assertFalse(cues[0].review_reason)
        self.assertTrue(cues[1].review_reason)
        self.assertEqual([c.text for c in clean_segments([raw], pause_sec=0)], ["早安。", "好久"])
        self.assertEqual([c.text for c in clean_segments([raw], smart_split=False)], [raw.text])

    def test_incomplete_word_data_preserves_text(self):
        raw = RawSegment(0, 3, "A complete line.", words=(Word(0, 1, "A"),))
        self.assertEqual(clean_segments([raw]), [Cue(0, 3, raw.text)])

    def test_max_length_and_duration_use_word_boundaries(self):
        words = tuple(Word(n, n + 1, text) for n, text in enumerate(["One", " two", " three", " four"]))
        raw = RawSegment(0, 4, "One two three four", words=words)
        self.assertEqual([c.text for c in clean_segments([raw], max_chars=7)], ["One two", "three", "four"])
        self.assertEqual([c.text for c in clean_segments([raw], max_duration=2)], ["One two", "three four"])

    def test_english_title_is_not_a_sentence_break(self):
        words = (Word(0, 1, "Dr."), Word(1, 2, " Smith."), Word(2, 3, " Hi!"))
        raw = RawSegment(0, 3, "Dr. Smith. Hi!", words=words)
        self.assertEqual([c.text for c in clean_segments([raw])], ["Dr. Smith.", "Hi!"])

    def test_merge_short_continuations_preserves_low_confidence(self):
        items = [heard("This", 0, 0.3, 0.1), heard("works!", 0.4, 1.5), heard("Yes.", 1.51, 1.9)]
        cues = clean_segments(items)
        self.assertEqual([c.text for c in cues], ["This works!", "Yes."])
        self.assertAlmostEqual(cues[0].confidence, 0.1)
        self.assertTrue(cues[0].review_reason)
        self.assertEqual(clean_segments([heard("あ", 0, 0.2), heard("のね", 0.21, 1)])[0].text, "あのね")

    def test_untimed_tail_stays_with_its_sentence_and_preserves_warning(self):
        words = (Word(1, 2, "前文。", .9), Word(2, 2.54, "开头。", .4),
                 Word(4.42, 4.42, "最后一个词组没有时长。", .99))
        raw = RawSegment(1, 4.42, "".join(w.word for w in words), words=words)
        first, last = clean_segments([raw])
        self.assertEqual((first.text, first.start, first.end), ("前文。", 1, 2))
        self.assertEqual((last.start, last.end), (2, 4.42))
        self.assertEqual(first.text + last.text, raw.text)
        self.assertEqual(last.confidence, .4)
        self.assertIn("识别置信度低", last.review_reason)
        self.assertIn("时间戳", last.review_reason)

    def test_short_repetition_uses_only_available_gap(self):
        items = [heard("はい", 1, 2), heard("はい", 2, 2.08, .2), heard("次。", 4, 5)]
        first, short, following = clean_segments(items)
        self.assertEqual((first.end, short.start, short.end, following.start), (2, 2, 2.3, 4))
        self.assertEqual((short.text, short.confidence), ("はい", .2))
        self.assertIn("识别置信度低", short.review_reason)
        self.assertEqual(clean_segments(items, smart_split=False)[1].end, 2.08)

    def test_untimed_leading_word_does_not_bridge_a_long_pause(self):
        raw = RawSegment(0, 20, "前。后。", words=(Word(0, 0, "前。"), Word(19, 20, "后。")))
        first, last = clean_segments([raw])
        self.assertEqual((first.start, first.end, last.start), (0, .3, 19))
        self.assertIn("时间戳", first.review_reason)

    def test_untimed_tail_after_merged_continuation(self):
        raw = RawSegment(1, 3, "句。末。", words=(Word(1, 1.2, "句。"), Word(3, 3, "末。")))
        cue, = clean_segments([(0, 1, "前"), raw])
        self.assertEqual((cue.text, cue.end), ("前句。末。", 3))
        self.assertIn("时间戳", cue.review_reason)

    def test_unrepresentable_tail_is_retained_within_the_recording(self):
        cue, = clean_segments([(0, 1, "前。"), heard("末。", 1, 1.0003, .2)], audio_duration=1.0003)
        self.assertEqual((cue.start, cue.end, cue.text), (0, 1.0003, "前。末。"))
        self.assertIn("时长", cue.review_reason)
        self.assertIn("识别置信度低", cue.review_reason)

    def test_short_split_keeps_duration_limit_and_word_boundaries(self):
        raw = RawSegment(0, 7.18, "长句结尾", words=(Word(0, 6.92, "长句"), Word(6.92, 7.18, "结尾")))
        first, tail, following = clean_segments([raw, (9, 10, "后文")])
        self.assertEqual((first.end, tail.start, following.start), (6.92, 6.92, 9))
        self.assertAlmostEqual(tail.end, 7.22)
        self.assertAlmostEqual(clean_segments([(0, .02, "短")], max_duration=.1)[0].end, .1)

    def test_display_padding_respects_next_start_previous_end_and_audio_end(self):
        items = [(0, 1, "前。"), (1.5, 1.58, "中。"), (1.6, 2.5, "后。"), (3, 3.08, "末。")]
        cues = clean_segments(items, audio_duration=3.1)
        self.assertAlmostEqual(cues[1].start, 1.3)
        self.assertEqual(cues[1].end, 1.6)
        self.assertAlmostEqual(cues[-1].start, 2.8)
        self.assertEqual(cues[-1].end, 3.1)
        self.assertTrue(all(a.end <= b.start for a, b in zip(cues, cues[1:])))
        tiny, = clean_segments([(0, .08, "短")], audio_duration=.08)
        self.assertEqual((tiny.start, tiny.end), (0, .08))
        self.assertIn("时长", tiny.review_reason)

    def test_hallucinations_and_overlap(self):
        cues = clean_segments([(0, 1, "真实文本"), (0.9, 2, "下一句"), (3, 4, "次回予告！")], [r"^次回予告"])
        self.assertEqual([c.text for c in cues], ["真实文本", "下一句"])
        self.assertLessEqual(cues[0].end, cues[1].start)
        cues = clean_segments([(0, 1, "同一时刻"), (0, 0, "第二条"), (0, 0, "第三条")])
        self.assertTrue(all(c.end > c.start for c in cues))
        self.assertTrue(all(left.end <= right.start for left, right in zip(cues, cues[1:])))

    def test_log_score_fallback_and_no_speech_indicator(self):
        cue, = clean_segments([RawSegment(0, 1, "soft", math.log(0.8), 0.75)])
        self.assertAlmostEqual(cue.confidence, 0.8)
        self.assertIn("无语音", cue.review_reason)


class InferenceTest(unittest.TestCase):
    def test_digital_silence_advances_checkpoints_without_asr(self):
        tr = mock_recognizer()
        callback = Mock()
        result = tr.transcribe(np.zeros(16000, np.float32), on_chunk_done=callback)
        self.assertEqual(result, ([], 0, 1))
        callback.assert_called_once_with(1, 0, 1, [])
        tr.model.transcribe.assert_not_called()

    def test_silent_spans_within_speech_keep_uncertain_boundaries(self):
        tr = mock_recognizer([heard("保留", 0.2, 1.0), heard("误报", 2.0, 3.0), heard("极轻", 4.0, 5.0)])
        audio = np.zeros(6 * 16000, np.float32)
        audio[16000 + 800] = 1e-10  # Voice just outside a segment's reported end.
        audio[4 * 16000 + 1] = 1e-10
        cues, count, duration = tr.transcribe_chunks([(10, 16, audio)])
        self.assertEqual([c.text for c in cues], ["保留", "极轻"])
        self.assertEqual((count, duration), (2, 16))

    def test_resume_offsets_and_cache_reexport(self):
        tr = mock_recognizer([heard("続く", 0.2, 1.1)])
        callback = Mock()
        cues, count, duration = tr.transcribe_chunks(
            [(10, 11, np.full(16000, 1e-9, np.float32))],
            language="auto", initial_raw_items=[[0, 1, "前文"]], on_chunk_done=callback,
            initial_prompt="人名", vad_filter=True, vad_parameters={"speech_pad_ms": 300},
        )
        self.assertEqual((count, duration), (2, 11))
        raw = callback.call_args.args[-1]
        self.assertEqual(raw[-1].words, (Word(10.2, 11.0, "続く", 0.95),))
        self.assertEqual(clean_segments(json.loads(json.dumps(raw))), cues)
        kwargs = tr.model.transcribe.call_args.kwargs
        self.assertIsNone(kwargs["language"])
        self.assertEqual(kwargs["initial_prompt"], "人名")
        self.assertEqual(kwargs["vad_parameters"], {"speech_pad_ms": 300})

    def test_retry_accepts_only_an_improvement(self):
        for replacement, expected in [
            (heard("修正", 0, 1, 0.9), "修正"),
            (heard("更差", 0, 1, 0.3), "原文"),
            (heard("太短", 0, 0.1, 0.99), "原文"),
            (heard("误报", 0, 1, 0.99)._replace(no_speech_prob=0.8), "原文"),
        ]:
            with self.subTest(candidate=replacement.text):
                tr = mock_recognizer([heard("原文", 0.5, 1.5, 0.4)], [replacement])
                cues, _, _ = tr.transcribe(np.ones(32000), retry_low_confidence=True, language="auto")
                self.assertEqual(cues[0].text, expected)
                self.assertEqual(cues[0].start, 0.5)
                retry = tr.model.transcribe.call_args
                self.assertEqual(retry.kwargs["language"], "ja")
                self.assertGreater(retry.kwargs["beam_size"], 5)
                self.assertEqual(len(retry.args[0]), 16000)

    def test_retry_limit_and_threshold(self):
        first = [heard(str(i), i, i + 1, 0.4) for i in range(5)]
        tr = mock_recognizer(first, [], [], [])
        tr.transcribe(np.ones(80000), retry_low_confidence=True)
        self.assertEqual(tr.model.transcribe.call_count, 4)
        tr = mock_recognizer(first)
        tr.transcribe(np.ones(80000), retry_low_confidence=True, quality_cfg={"confidence_threshold": 0.2})
        self.assertEqual(tr.model.transcribe.call_count, 1)


class DeviceTest(unittest.TestCase):
    @patch("ctranslate2.get_cuda_device_count", return_value=0)
    def test_cpu_auto_and_explicit(self, _):
        self.assertEqual(resolve_device("auto", "float16"), ("cpu", "int8"))
        self.assertEqual(resolve_device("cpu", "float16"), ("cpu", "int8"))
        self.assertEqual(resolve_device("cuda", "float16"), ("cuda", "float16"))

    @patch("faster_whisper.utils.download_model")
    @patch("faster_whisper.WhisperModel")
    def test_incomplete_local_model_does_not_fetch_a_tokenizer(self, load, download):
        with tempfile.TemporaryDirectory() as temp:
            for file in ("model.bin", "config.json"):
                (Path(temp) / file).write_bytes(b"test")
            with self.assertRaisesRegex(FileNotFoundError, "tokenizer.json"):
                LocalWhisperTranscriber(temp, device="cpu")
        load.assert_not_called()
        download.assert_not_called()

    @patch("src.transcriber.resolve_device", return_value=("cuda", "float16"))
    @patch("faster_whisper.WhisperModel")
    @patch("faster_whisper.utils.download_model")
    def test_cached_cuda_failure_never_enables_download(self, download, load, _):
        with tempfile.TemporaryDirectory() as temp:
            for file in ("model.bin", "config.json", "tokenizer.json"):
                (Path(temp) / file).write_bytes(b"test")
            download.return_value = temp
            load.side_effect = [RuntimeError("CUDA failed"), object()]
            with self.assertLogs("voice2text", level="WARNING"):
                tr = LocalWhisperTranscriber("unused-test-model", device="auto")
            self.assertEqual((tr.device, tr.compute_type), ("cpu", "int8"))
            download.assert_called_once_with("unused-test-model", local_files_only=True)
            self.assertTrue(all(c.kwargs["local_files_only"] for c in load.call_args_list))


if __name__ == "__main__":
    unittest.main()
