"""Exercise CLI presets, vocabulary, local reports and cache safety without loading weights."""

import io
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import yaml

from src import cli, history
from src.quality import RawSegment
from src.transcriber import LocalWhisperTranscriber
from tests.test_workflow import wav


class PhaseFiveWorkflowTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name).resolve()
        self.album = self.root / "作品"
        self.audio = wav(self.album / "CD1" / "01.wav", seconds=5)
        self.srt = self.audio.with_suffix(".srt")
        self.logs = self.root / "logs"
        self.cache = self.logs / "checkpoints"
        self.config = self.root / "settings.yaml"
        self.model = self.root / "model"
        self.model.mkdir()
        for name in ("model.bin", "config.json", "tokenizer.json"):
            (self.model / name).write_bytes(b"{}")
        self.configure()

        paths = patch.multiple(cli, LOG_DIR=self.logs, CHECKPOINT_DIR=self.cache)
        paths.start()
        self.addCleanup(paths.stop)
        loader = patch("faster_whisper.WhisperModel")
        self.load = loader.start()
        self.addCleanup(loader.stop)
        model = self.load.return_value
        model.max_length = 448
        model.hf_tokenizer.encode.return_value.ids = [1, 2]
        self.asr = model.transcribe
        self.asr.side_effect = lambda *args, **kw: (
            iter([RawSegment(.1, 1.1, "台詞", -1.4, .1)]), SimpleNamespace(language="ja"))

    def configure(self, **options):
        config = {"model": {"name": str(self.model), "device": "cpu"}, **options}
        self.config.write_text(yaml.safe_dump(config), encoding="utf-8")

    def execute(self, *args, expected=0):
        stdout = io.StringIO()
        with redirect_stdout(stdout):
            code = cli.main(["--config", str(self.config), "--gui-events", str(self.album), *map(str, args)])
        self.assertEqual(code, expected, stdout.getvalue())
        return stdout.getvalue()

    def test_asmr_plus_runs_stable_first_pass_and_local_retry(self):
        self.execute("--preset", "asmr_plus")
        first, retry = self.asr.call_args_list
        self.assertFalse(first.kwargs["vad_filter"])
        self.assertEqual(first.kwargs["no_speech_threshold"], .75)
        self.assertEqual(first.kwargs["beam_size"], 8)
        self.assertEqual(first.kwargs["temperature"], 0)
        self.assertGreater(first.kwargs["no_repeat_ngram_size"], 0)
        self.assertLess(len(retry.args[0]), len(first.args[0]))
        self.assertEqual(retry.kwargs["temperature"], 0)
        run, = history.list_runs(self.logs)
        self.assertTrue(run["options"]["retry_low_confidence"])
        self.assertTrue(run["options"]["stable_decode"])

    def test_gap_normalization_uses_the_requested_audio_settings(self):
        self.configure(audio={"target_p99": .18, "max_gain": 12.})
        with patch.object(LocalWhisperTranscriber, "transcribe_chunks", autospec=True,
                          side_effect=LocalWhisperTranscriber.transcribe_chunks) as decode:
            self.execute("--preset", "asmr_plus", "--force", "--no-normalize")
            self.assertIsNone(decode.call_args.kwargs["gap_normalization"])
            self.execute("--preset", "asmr_plus", "--force", "--normalize")
            self.assertEqual(decode.call_args.kwargs["gap_normalization"], (.18, 12.))

    def test_explicit_decode_flags_override_presets_and_distinguish_cache(self):
        self.execute("--preset", "asmr_plus", "--no-stable", "--no-retry")
        self.asr.assert_called_once()
        self.assertNotIn("temperature", self.asr.call_args.kwargs)
        for flag in ("--stable", "--retry"):
            with self.subTest(flag=flag):
                self.execute("--preset", "asmr_plus", "--no-stable", "--no-retry", flag, "--reexport", expected=2)
        self.execute("--preset", "asmr_plus", "--no-stable", "--no-retry", "--reexport")
        self.load.assert_called_once()
        self.asr.reset_mock()
        self.execute("--preset", "asmr", "--stable", "--retry", "--force")
        self.assertEqual(self.asr.call_count, 2)
        self.assertEqual(self.asr.call_args_list[0].kwargs["temperature"], 0)

    def test_cli_lexicon_overrides_relative_yaml_path_and_keeps_terms_private(self):
        default = self.root / "默认.txt"
        default.write_text("限定ヒント", encoding="utf-8")
        custom = self.root / "临时词表.txt"
        custom.write_text("限定キャラ\n独自用語", encoding="utf-8")
        self.configure(lexicon_file=default.name, transcription={"initial_prompt": "秘密の台本"})
        log = self.execute()
        self.assertEqual(self.asr.call_args.kwargs["hotwords"], "限定ヒント")
        log += self.execute("--lexicon", custom, "--force")
        self.assertEqual(self.asr.call_args.kwargs["hotwords"], "限定キャラ 独自用語")
        self.assertEqual(history.list_runs(self.logs)[0]["options"]["lexicon_file"], str(custom))
        log += self.execute("--lexicon", "", "--force")
        self.assertNotIn("hotwords", self.asr.call_args.kwargs)
        for term in ("限定ヒント", "限定キャラ", "独自用語", "秘密の台本"):
            self.assertNotIn(term, log)
            for path in self.logs.rglob("*"):
                if path.is_file():
                    self.assertNotIn(term.encode("utf-8"), path.read_bytes(), path)

    def test_cache_keys_the_effective_vocabulary_not_filename_or_comments(self):
        original = self.root / "a.txt"
        original.write_text("耳かき\n安眠", encoding="utf-8")
        other = self.root / "b.txt"
        other.write_text("# 说明\n耳かき  # 注释\n安眠\n耳かき", encoding="utf-8")
        self.execute("--lexicon", original)
        self.execute("--lexicon", other, "--reexport")
        self.assertEqual(history.list_runs(self.logs)[0]["cached"], 1)
        self.srt.write_bytes(b"edited")
        other.write_text("耳かき\n休息", encoding="utf-8")
        self.execute("--lexicon", other, "--reexport", expected=2)
        self.execute("--lexicon", "", "--reexport", expected=2)
        original.unlink()
        self.execute("--lexicon", original, "--reexport", expected=1)
        self.assertEqual(self.srt.read_bytes(), b"edited")
        self.assertEqual(len(list(self.cache.glob("*.done.json"))), 1)
        self.load.assert_called_once()
        self.execute("--lexicon", original, "--clear-cache")
        self.assertFalse(list(self.cache.glob("*.done.json")))

    def test_blank_lexicon_does_not_reuse_stale_inline_hotwords(self):
        words = self.root / "empty.txt"
        words.write_text("# empty\n", encoding="utf-8")
        self.configure(lexicon_file=words.name, transcription={"hotwords": "陈旧提示"})
        self.execute("--lexicon", "")
        self.assertNotIn("hotwords", self.asr.call_args.kwargs)
        self.execute("--reexport")
        self.load.assert_called_once()

    def test_filter_rules_only_invalidate_cache_when_screening_retry_candidates(self):
        for stable, retry in [(False, False), (True, False), (False, True), (True, True)]:
            with self.subTest(stable=stable, retry=retry):
                switches = ["--stable" if stable else "--no-stable", "--retry" if retry else "--no-retry"]
                self.configure(hallucination_patterns=["^旧规则$"])
                self.execute(*switches, "--force")
                before = self.srt.read_bytes()
                self.assertTrue(before)
                self.configure(hallucination_patterns=["^台詞$"])
                screens_retries = stable and retry
                self.execute(*switches, "--reexport", expected=2 if screens_retries else 0)
                self.assertEqual(self.srt.read_bytes(), before if screens_retries else b"")
        self.assertEqual(self.load.call_count, 4)

    @patch("src.diagnostics.speech_spans", return_value=[(2.5, 4.0)])
    def test_diagnostics_only_export_history_skip_and_regeneration(self, detect):
        options = ["--diagnostics", "--no-srt", "--no-lrc"]
        self.execute(*options)
        report = self.album / "diagnostics" / "CD1" / "01.txt"
        expected = report.read_bytes()
        self.assertIn("疑似漏识别", expected.decode("utf-8"))
        self.assertFalse(self.srt.exists())
        self.assertFalse(self.audio.with_suffix(".lrc").exists())
        run, = history.list_runs(self.logs)
        self.assertEqual(run["options"]["formats"], ["write_diagnostics"])
        track, = history.list_tracks(self.logs, run["id"])
        self.assertEqual(track["outputs"], {"diagnostics": str(report)})
        report.write_bytes(b"manual notes")
        self.execute(*options, "--skip-existing")
        self.assertEqual(history.list_runs(self.logs)[0]["skipped"], 1)
        self.assertEqual(report.read_bytes(), b"manual notes")
        detect.assert_called_once()
        self.execute(*options, "--reexport")
        self.assertEqual(report.read_bytes(), expected)
        self.assertEqual(detect.call_count, 2)
        self.load.assert_called_once()

    @patch("src.diagnostics.speech_spans", return_value=[])
    def test_vad_runs_only_if_the_diagnostic_file_is_pending(self, detect):
        self.execute("--no-diagnostics")
        detect.assert_not_called()
        self.execute("--diagnostics")
        self.execute("--diagnostics", "--review")
        detect.assert_called_once()
        self.assertEqual(detect.call_args.args[0], self.audio)
        self.assertTrue((self.album / "reviews" / "CD1" / "01.txt").is_file())
        self.load.assert_called_once()
