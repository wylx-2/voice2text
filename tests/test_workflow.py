"""End-to-end CLI regressions with actual WAV decoding and a deterministic local recognizer."""

import io
import json
import tempfile
import unittest
import wave
from contextlib import redirect_stdout
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import yaml

from src import cli
from src.quality import RawSegment, Word
from src.settings import PRESETS, resolve_config
from src.storage import RecordingCache, clear_recording_cache, inference_key, write_atomic
from src.transcriber import LocalWhisperTranscriber


def wav(path, seconds=2, silent=False):
    path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(path), "wb") as f:
        f.setparams((1, 2, 16000, 0, "NONE", ""))
        for _ in range(seconds):
            f.writeframesraw((b"\0\0" if silent else b"\x01\x00") * 16000)
    return path


class WorkflowTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.album = self.root / "广播剧"
        self.file = wav(self.album / "第2话.wav")
        self.logs = self.root / "logs"
        self.cache = self.logs / "checkpoints"
        self.config = self.root / "settings.yaml"
        self.model = self.root / "model"
        self.model.mkdir()
        (self.model / "model.bin").write_bytes(b"local")
        self.base = {"model": {"device": "cpu", "name": str(self.model)}}
        self.configure()
        self.patch(patch.multiple(cli, LOG_DIR=self.logs, CHECKPOINT_DIR=self.cache))
        self.tr = LocalWhisperTranscriber.__new__(LocalWhisperTranscriber)
        self.tr.device = "cpu"
        self.tr.compute_type = "int8"
        self.tr.load_seconds = 0.0
        self.tr.resolved_source = str(self.model)
        self.tr.hallucination_patterns = ()
        self.tr.model = Mock()
        self.tr.model.transcribe.side_effect = self.infer
        self.loader = self.patch(patch("src.recognition.LocalWhisperTranscriber", return_value=self.tr))

    def patch(self, stub):
        self.addCleanup(stub.stop)
        return stub.start()

    def configure(self, **kwargs):
        self.config.write_text(yaml.safe_dump({**self.base, **kwargs}), encoding="utf-8")

    @staticmethod
    def infer(samples, **opts):
        words = (Word(0, 0.9, "你好。", 0.95), Word(1, 1.8, "测试。", 0.25))
        return iter([RawSegment(0, 1.8, "你好。测试。", -0.8, 0.01, words)]), SimpleNamespace(language="zh")

    def execute(self, *args, expected=0):
        stdout = io.StringIO()
        with redirect_stdout(stdout):
            rc = cli.main(["--config", str(self.config), *map(str, args)])
        self.assertEqual(rc, expected, stdout.getvalue())
        return stdout.getvalue()

    def test_fill_missing_preserves_hand_edits_with_and_without_cache(self):
        lrc = self.file.with_suffix(".lrc")
        srt = self.file.with_suffix(".srt")
        lrc.write_bytes(b"manual")
        self.execute(self.file)
        self.assertEqual(lrc.read_bytes(), b"manual")
        self.assertIn("你好。", srt.read_text("utf-8"))
        srt.write_bytes(b"corrected")
        self.execute(self.file, "--txt", "--review")
        self.assertEqual(lrc.read_bytes(), b"manual")
        self.assertEqual(srt.read_bytes(), b"corrected")
        self.loader.assert_called_once()
        review = (self.album / "reviews/第2话.txt").read_text("utf-8")
        self.assertIn("测试。", review)
        self.assertNotIn("你好。", review)
        self.assertIn("0.25", review)
        log = self.execute(self.file, "--gui-events")
        self.assertIn('"fraction": 1', log)
        self.assertIn("已跳过", log)
        self.execute(self.file, "--force", "--no-lrc")
        self.assertEqual(self.loader.call_count, 2)
        self.assertEqual(lrc.read_bytes(), b"manual")
        self.assertNotEqual(srt.read_bytes(), b"corrected")

    def test_independent_combined_no_stale_disk_text(self):
        wav(self.album / "第10话.wav")
        stale = self.album / "transcripts/第2话.txt"
        stale.parent.mkdir()
        stale.write_bytes(b"OLD")
        self.execute(self.album, "--no-lrc", "--no-srt", "--combined")
        output = self.album / "广播剧_原文合集.txt"
        merged = output.read_text("utf-8")
        self.assertNotIn("OLD", merged)
        self.assertLess(merged.index("第2话"), merged.index("第10话"))
        self.assertEqual(merged.count("测试。"), 2)
        self.assertEqual(stale.read_bytes(), b"OLD")
        self.assertFalse(list(self.album.glob("*.lrc")))
        self.assertFalse(list(self.album.glob("*.srt")))
        self.assertEqual(len(list(stale.parent.iterdir())), 1)
        output.write_bytes(b"corrected")
        self.execute(self.album, "--combined")
        self.assertEqual(output.read_bytes(), b"corrected")
        self.loader.assert_called_once()

    def test_partial_album_does_not_publish_or_overwrite_combined(self):
        damaged = wav(self.album / "坏.wav")
        damaged.write_bytes(damaged.read_bytes()[:500])
        combined = self.album / "广播剧_原文合集.txt"
        combined.write_bytes(b"previous")
        self.execute(self.album, "--combined", "--force", expected=2)
        self.assertEqual(combined.read_bytes(), b"previous")
        self.assertFalse(damaged.with_suffix(".lrc").exists())
        self.assertEqual(len(list(self.cache.glob("*.done.json"))), 1)

    def test_same_name_and_nested_extension_outputs_match_single_file_runs(self):
        # Use a WAV container for all three fixtures and bypass the external decoder.
        from src.audio_loader import _iter_raw_16k_blocks_from_wav
        self.patch(patch("src.audio_loader._iter_raw_16k_blocks_from_ffmpeg",
                         side_effect=lambda p, ffmpeg, start_sec: _iter_raw_16k_blocks_from_wav(p, start_sec)))
        self.patch(patch("src.audio_loader.find_ffmpeg", return_value="unused"))
        self.patch(patch("src.recognition.probe_audio_duration", return_value=2))
        second = wav(self.album / "第2话.mp3")
        third = wav(self.album / "第2话.wav.mp3")
        self.execute(self.file, "--txt")
        self.execute(self.album, "--txt", "--combined")
        for audio in (self.file, second, third):
            self.assertTrue(Path(str(audio) + ".srt").is_file())
            self.assertTrue((self.album / "transcripts" / (audio.name + ".txt")).is_file())
        self.assertEqual(self.tr.model.transcribe.call_count, 3)
        merged = (self.album / "广播剧_原文合集.txt").read_text("utf-8")
        self.assertEqual(merged.count("第2话"), 3)

    def test_short_tail_respects_decoded_duration_on_first_run_and_reexport(self):
        self.tr.model.transcribe.side_effect = lambda *args, **kw: (
            iter([RawSegment(1.92, 2, "尾声")]), SimpleNamespace(language="zh"))
        self.execute(self.file, "--smart-split")
        srt = self.file.with_suffix(".srt")
        original = srt.read_bytes()
        self.assertIn(b"00:00:01,700 --> 00:00:02,000", original)
        self.execute(self.file, "--reexport", "--smart-split")
        self.assertEqual(srt.read_bytes(), original)
        self.loader.assert_called_once()

    def test_reexport_uses_new_postprocessing_but_requires_matching_inference(self):
        self.execute(self.file)
        srt = self.file.with_suffix(".srt")
        self.assertEqual(srt.read_text("utf-8").count("-->"), 2)
        self.execute(self.file, "--reexport", "--no-smart-split")
        self.assertEqual(srt.read_text("utf-8").count("-->"), 1)
        self.configure(hallucination_patterns=["^你好。$"])
        self.execute(self.file, "--reexport")
        self.assertNotIn("你好。", srt.read_text("utf-8"))
        before = srt.read_bytes()
        self.configure(transcription={"beam_size": 2, "vad_filter": True})
        self.execute(self.file, "--reexport", expected=2)
        self.assertEqual(before, srt.read_bytes())
        self.loader.assert_called_once()
        self.execute(self.file, "--txt")
        self.assertEqual(self.loader.call_count, 2)
        self.assertTrue(self.tr.model.transcribe.call_args.kwargs["vad_filter"])
        self.assertEqual(len(list(self.cache.glob("*.done.json"))), 2)

    def test_empty_srt_uses_verified_silent_cache(self):
        wav(self.file, silent=True)
        self.execute(self.file)
        self.assertEqual(self.file.with_suffix(".srt").read_bytes(), b"")
        self.execute(self.file, "--txt")
        self.loader.assert_called_once()
        self.tr.model.transcribe.assert_not_called()

    def test_cache_retention_and_scoped_clear(self):
        for i in range(10):
            wav(self.album / f"track-{i}.wav")
        self.execute(self.album)
        self.assertEqual(len(list(self.cache.glob("*.done.json"))), 11)
        old = self.cache / "legacy.done.json"
        old.write_bytes(b"legacy")
        self.execute(self.file, "--clear-cache")
        self.assertEqual(len(list(self.cache.glob("v2-*.done.json"))), 10)
        self.assertTrue(old.is_file())
        self.assertTrue(self.file.with_suffix(".srt").is_file())
        self.execute(self.file, "--reexport", expected=2)
        self.loader.assert_called_once()

    def test_overlapping_directory_and_file_preserve_both_scopes_without_double_inference(self):
        self.file = wav(self.album / "CD1" / "语音.wav")
        self.execute(self.album, self.file, "--force", "--combined", "--txt")
        self.assertEqual(self.tr.model.transcribe.call_count, 2)  # CD1/语音 plus 第2话
        self.assertTrue((self.album / "transcripts/CD1/语音.txt").is_file())
        self.assertTrue((self.album / "CD1/transcripts/语音.txt").is_file())
        self.assertTrue((self.album / "CD1/语音.wav_原文合集.txt").is_file())
        self.assertTrue((self.album / "广播剧_原文合集.txt").is_file())
        self.loader.assert_called_once()

    def test_generated_cache_name_in_deeply_nested_portable_directory(self):
        directory = self.root / ("v" * max(1, 211 - len(str(self.root))))
        cache = RecordingCache.for_audio(directory, self.file, "test")
        self.assertGreater(len(str(cache.path("done"))), 260)
        cache.save("done", 2.0, [])
        self.assertEqual(cache.read("done"), (2.0, []))
        self.assertEqual(clear_recording_cache(directory, self.file), 1)
        self.assertIsNone(cache.read("done"))

    def test_resume_with_unknown_duration_does_not_mix_profiles(self):
        self.configure(audio={"chunk_seconds": 120})
        self.patch(patch("src.recognition.probe_audio_duration", return_value=None))
        wav(self.file, seconds=215)
        self.tr.model.transcribe.side_effect = [self.infer(None), RuntimeError("interrupted")]
        self.execute(self.file, expected=2)
        partial, = self.cache.glob("*.part.json")
        boundary = json.loads(partial.read_text("utf-8"))["resume_sec"]
        self.assertGreater(boundary, 0)
        self.assertFalse(self.file.with_suffix(".srt").exists())
        self.tr.model.transcribe.side_effect = self.infer
        self.execute(self.file, "--preset", "audiobook")
        self.assertEqual(self.tr.model.transcribe.call_count, 4)
        self.assertTrue(partial.exists())
        self.execute(self.file, "--txt")
        self.assertFalse(partial.exists())
        self.assertEqual(self.tr.model.transcribe.call_count, 5)
        self.assertAlmostEqual(len(self.tr.model.transcribe.call_args.args[0]) / 16000, 215 - boundary)
        txt = (self.album / "transcripts/第2话.txt").read_text("utf-8")
        self.assertEqual(txt.count("你好。"), 2)

    def test_bad_duration_does_not_publish_a_completion_or_final_checkpoint(self):
        self.patch(patch("src.recognition.probe_audio_duration", return_value=200))
        self.execute(self.file, expected=2)
        self.assertFalse(self.file.with_suffix(".srt").exists())
        self.assertFalse(list(self.cache.glob("*.json")))

    def test_signatures_include_processing_weights_and_source_but_not_cleanup(self):
        def signature(**kwargs):
            cfg = resolve_config({**self.base, **kwargs})
            opts = {k: cfg[k] for k in ("model", "transcription", "audio", "quality")}
            return RecordingCache.for_audio(self.cache, self.file, inference_key(**opts)).signature

        before = signature()
        self.assertEqual(before, signature(quality={"pause_sec": 1.0}))
        self.assertNotEqual(before, signature(audio={"max_gain": 100}))
        self.assertNotEqual(before, signature(audio={"chunk_seconds": 240}))
        self.assertNotEqual(before, signature(transcription={"log_prob_threshold": -1.2}))
        (self.model / "model.bin").write_bytes(b"different")
        changed = signature()
        self.assertNotEqual(before, changed)
        wav(self.file, seconds=3)
        self.assertNotEqual(changed, signature())

    def test_corrupt_cache_is_not_exported(self):
        self.execute(self.file)
        done, = self.cache.glob("*.done.json")
        done.write_bytes(b"{")
        self.execute(self.file, "--reexport", expected=2)
        self.execute(self.file, "--txt")
        self.assertEqual(self.loader.call_count, 2)
        self.assertEqual(json.loads(done.read_text("utf-8"))["stage"], "done")

    def test_presets_and_explicit_overrides(self):
        for key in PRESETS:
            args = cli.build_parser().parse_args(["--config", str(self.config), "--preset", key,
                                                  "--no-normalize", "--no-smart-split"])
            cfg = cli.configure(args)
            self.assertFalse(cfg["quality"]["smart_split"])
            self.assertFalse(cfg["audio"]["normalize_loudness"])
            self.assertEqual(cfg["transcription"]["retry_low_confidence"], key in ("accurate", "asmr_plus"))
            self.assertEqual(cfg["transcription"]["stable_decode"], key in ("accurate", "asmr_plus"))
            self.assertEqual(cfg["transcription"]["vad_filter"], key == "audiobook")
        self.execute(self.file, "--no-lrc", "--no-srt", expected=1)
        self.loader.assert_not_called()

    def test_saved_asmr_override_and_invalid_config(self):
        self.configure(preset="asmr", audio={"normalize_loudness": False})
        args = cli.build_parser().parse_args(["--config", str(self.config)])
        self.assertFalse(cli.configure(args)["audio"]["normalize_loudness"])
        for invalid in ({"audio": {"extensions": [".wav", ".srt"]}},
                        {"quality": {"max_chars": 0}},
                        {"quality": {"confidence_threshold": 1.5}},
                        {"transcription": {"beam_size": 0}},
                        {"output": {"skip_existing": "false"}}):
            with self.subTest(config=invalid):
                self.configure(**invalid)
                self.execute(self.file, expected=1)
        self.loader.assert_not_called()

    def test_changed_audio_is_never_published(self):
        def replace_input(samples, **opts):
            wav(self.file, seconds=3)
            return self.infer(samples, **opts)

        self.tr.model.transcribe.side_effect = replace_input
        self.execute(self.file, expected=2)
        self.assertFalse(self.file.with_suffix(".srt").exists())
        self.assertFalse(list(self.cache.glob("*.done.json")))

    def test_confidence_setting_only_invalidates_retry_inference(self):
        self.execute(self.file, "--preset", "accurate")
        self.configure(quality={"confidence_threshold": 0.4})
        self.execute(self.file, "--preset", "accurate", "--reexport", expected=2)
        self.execute(self.file, "--force", "--preset", "custom")
        self.configure(quality={"confidence_threshold": 0.9})
        self.execute(self.file, "--preset", "custom", "--reexport")
        self.assertEqual(self.loader.call_count, 2)

    def test_atomic_protection_and_failure_cleanup(self):
        out = self.album / "existing.srt"
        out.write_bytes(b"manual")
        with self.assertRaises(FileExistsError):
            write_atomic(out, "generated", overwrite=False)
        with patch("src.storage.os.replace", side_effect=PermissionError("locked")):
            with self.assertRaises(PermissionError):
                write_atomic(out, "generated")
        self.assertEqual(out.read_bytes(), b"manual")
        self.assertFalse(list(self.album.glob("*.tmp")))


if __name__ == "__main__":
    unittest.main()
