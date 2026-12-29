import io
import subprocess
import sys
import tempfile
import unittest
import zipfile
from contextlib import redirect_stdout
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import yaml

from src import pack_portable as pack
from src import setup_env as setup
from src import audio_loader, transcriber


def make_model(directory: Path, data: bytes = b"weights") -> Path:
    directory.mkdir(parents=True)
    (directory / "model.bin").write_bytes(data)
    (directory / "config.json").write_text('{"key": 1}', encoding="utf-8")
    (directory / "vocabulary.json").write_text('["test"]', encoding="utf-8")
    (directory / "tokenizer.json").write_text('{"version":"1.0"}', encoding="utf-8")
    return directory


class PackagingTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = root = Path(tmp.name)
        for name in ("src", "config", "models", "bin", "dist"):
            (root / name).mkdir()
        self.config = root / "config" / "settings.yaml"
        self.dist = root / "dist"
        self.full = self.dist / "voice2text-offline-full.zip"
        self.lite = self.dist / "voice2text-lite.zip"
        self.config.write_text("model:\n  name: large-v3\n", encoding="utf-8")
        self.output = io.StringIO()
        out = redirect_stdout(self.output)
        out.__enter__()
        self.addCleanup(out.__exit__, None, None, None)
        self.cached_model = Mock(return_value=None)
        for mocker in (
            patch.multiple(pack, TOOL_ROOT=root, MODELS_DIR=root / "models",
                           BIN_DIR=root / "bin", DIST_DIR=self.dist, CONFIG_PATH=self.config),
            patch.object(transcriber, "TOOL_ROOT", root),
            patch.object(transcriber, "resolve_cached_model_path", self.cached_model),
            patch.object(audio_loader, "find_ffmpeg", return_value=None),
        ):
            mocker.start()
            self.addCleanup(mocker.stop)

    def test_lite_only_does_not_touch_assets_or_include_private_files(self):
        for name in ("notes.md", "book_原文合集.txt", "config/private.yaml", "src/a.txt",
                     "README.md", "src/quality.py", "安装依赖.bat"):
            (self.root / name).write_text("test", encoding="utf-8")
        with patch.object(pack, "prepare_model") as model, patch.object(pack, "prepare_ffmpeg") as ffmpeg:
            self.assertEqual(pack.main(["--lite-only"]), 0)
            model.assert_not_called()
            ffmpeg.assert_not_called()
        with zipfile.ZipFile(self.lite) as archive:
            self.assertEqual(set(archive.namelist()), {
                "voice2text/README.md", "voice2text/src/quality.py",
                "voice2text/安装依赖.bat", "voice2text/config/settings.yaml",
            })

    def test_missing_exact_model_rejects_turbo_and_preserves_old_archive(self):
        make_model(self.root / "models" / "faster-whisper-large-v3-turbo")
        self.full.write_bytes(b"previous")
        self.assertEqual(pack.main(["--full"]), 1)
        self.cached_model.assert_called_once_with("large-v3")
        self.assertIn("large-v3", self.output.getvalue())
        self.assertEqual(self.full.read_bytes(), b"previous")
        self.assertTrue(self.lite.exists())

    def test_pack_exact_snapshot_and_only_selected_model(self):
        make_model(self.root / "models" / "other")
        snapshot = make_model(self.root / "snapshot", b"correct")
        (snapshot / "private.txt").write_text("private", encoding="utf-8")
        self.cached_model.return_value = snapshot
        self.assertEqual(pack.main(["--full"]), 0)
        self.cached_model.assert_called_once_with("large-v3")
        self.assertEqual(transcriber.resolve_local_model_path("large-v3"),
                         self.root / "models" / "faster-whisper-large-v3")
        with zipfile.ZipFile(self.full) as archive:
            self.assertIsNone(archive.testzip())
            self.assertEqual(archive.read("voice2text/models/faster-whisper-large-v3/model.bin"), b"correct")
            self.assertFalse(any("private" in p or "other/" in p for p in archive.namelist()))

    def test_missing_tokenizer_and_invalid_weights_fail(self):
        local = make_model(self.root / "models" / "faster-whisper-large-v3")
        (local / "tokenizer.json").unlink()
        self.assertEqual(pack.main(["--full"]), 1)
        self.assertIn("tokenizer.json", self.output.getvalue())
        (local / "tokenizer.json").write_text('{"key":1}', encoding="utf-8")
        (local / "model.bin").write_bytes(b"version https://git-lfs.github.com/spec/v1")
        self.assertEqual(pack.main(["--full"]), 1)
        self.assertFalse(self.full.exists())

    def test_custom_path_becomes_relative_in_full_zip_only(self):
        local = make_model(self.root / "local models" / "custom")
        original = yaml.safe_dump({"model": {"name": str(local)}, "audio": {"ffmpeg_path": "Z:/ffmpeg.exe"}})
        self.config.write_text(original, encoding="utf-8")
        self.assertEqual(pack.main(["--full"]), 0)
        self.assertEqual(self.config.read_text(encoding="utf-8"), original)
        self.cached_model.assert_not_called()
        with zipfile.ZipFile(self.full) as archive:
            cfg = yaml.safe_load(archive.read("voice2text/config/settings.yaml"))
            self.assertEqual(cfg["audio"]["ffmpeg_path"], "")
            self.assertIn(f"voice2text/{cfg['model']['name']}/model.bin", archive.namelist())

    def test_copy_error_keeps_old_model_and_retry_refreshes_it(self):
        dest = make_model(self.root / "models" / "faster-whisper-large-v3", b"original")
        source = make_model(self.root / "new", b"new")
        with patch.object(pack.shutil, "copy2", side_effect=OSError("full")):
            with self.assertRaises(OSError):
                pack._sync_model(source, dest, True)
        self.assertEqual((dest / "model.bin").read_bytes(), b"original")
        pack._sync_model(source, dest, True)
        self.assertEqual((dest / "model.bin").read_bytes(), b"new")

    def test_failed_zip_write_keeps_previous_archive(self):
        self.lite.write_bytes(b"previous")
        with patch.object(zipfile.ZipFile, "writestr", side_effect=OSError("full")):
            self.assertEqual(pack.main(["--lite-only"]), 1)
        self.assertEqual(self.lite.read_bytes(), b"previous")
        self.assertEqual(list(self.dist.glob("*.tmp")), [])

    def test_failed_ffmpeg_probe_preserves_bundled_executable(self):
        path = self.root / "bin" / "ffmpeg.exe"
        path.write_bytes(b"previous")
        with patch.object(audio_loader, "find_ffmpeg", return_value=str(path)), \
                patch.object(subprocess, "run", return_value=SimpleNamespace(returncode=1)):
            self.assertIsNone(pack.prepare_ffmpeg())
        self.assertEqual(path.read_bytes(), b"previous")


class InstallationTests(unittest.TestCase):
    def test_save_device_preserves_other_fields_and_rejects_invalid_config(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "settings.yaml"
            with patch.object(setup, "CONFIG_PATH", path):
                path.write_text("model:\n  device: cuda\n  name: small\noutput:\n  write_txt: true\n", encoding="utf-8")
                setup.save_default_device("cpu")
                cfg = yaml.safe_load(path.read_text(encoding="utf-8"))
                self.assertEqual(cfg["model"], {"device": "cpu", "name": "small"})
                self.assertTrue(cfg["output"]["write_txt"])
                path.write_text("model: invalid", encoding="utf-8")
                with self.assertRaises(ValueError):
                    setup.save_default_device("auto")
                self.assertEqual(path.read_text(encoding="utf-8"), "model: invalid")

    def test_venv_avoids_user_install(self):
        with patch.object(sys, "prefix", "isolated-venv"), \
                patch.object(subprocess, "call", return_value=0) as call, redirect_stdout(io.StringIO()):
            self.assertEqual(setup.run_pip(["-r", "test.txt"]), 0)
            self.assertNotIn("--user", call.call_args.args[0])

    def test_installer_verifies_in_fresh_interpreter(self):
        for choice, device, pip_calls in (("1", "auto", 2), ("2", "cpu", 1)):
            with self.subTest(choice=choice), patch("builtins.input", return_value=choice), \
                    patch.object(setup, "has_nvidia_gpu", return_value=False), \
                    patch.object(setup, "run_pip", return_value=0) as pip, \
                    patch.object(subprocess, "call", return_value=0) as call, redirect_stdout(io.StringIO()):
                self.assertEqual(setup.main(), 0)
                self.assertEqual(pip.call_count, pip_calls)
                self.assertEqual(call.call_args.args[0][-2:], ["--verify", device])
