"""Vocabulary hints stay local and never rewrite transcript text."""

import io
import tempfile
import unittest
import zipfile
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch

import yaml

from src import pack_portable
from src.lexicon import load_hotwords


class LexiconTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.path = self.root / "日语词表.txt"

    def read(self, text):
        self.path.write_text(text, encoding="utf-8")
        return load_hotwords(self.path)

    def test_bom_comments_duplicates_and_word_order(self):
        text = ("\ufeff  # メモ\n耳かき  # 注释\n　桜井　 美咲\nC#\n"
                "耳かき\n桜井\t美咲\nガイド\nカ\u3099イド\nＡＢＣ\nABC\n")
        self.assertEqual(self.read(text), "耳かき 桜井 美咲 C# ガイド ＡＢＣ ABC")

    def test_empty_and_missing_are_distinct(self):
        with self.assertRaises(FileNotFoundError):
            load_hotwords(self.path)
        self.assertEqual(self.read(""), "")
        self.assertEqual(self.read("　\n# 备注\n\t "), "")

    def test_invalid_text_and_control_tokens(self):
        self.path.write_bytes(b"\xff\xfe\x00\x00")
        with self.assertRaisesRegex(ValueError, "UTF-8"):
            load_hotwords(self.path)
        for text in ("\x00", "私有词条\n<|endoftext|>", "私有词条\u200b"):
            with self.subTest(text=text), self.assertRaises(ValueError) as caught:
                self.read(text)
            self.assertNotIn("私有词条", str(caught.exception))

    def test_limits_apply_to_normalized_terms_without_silent_truncation(self):
        self.assertEqual(self.read("語\n" * 70), "語")
        self.assertEqual(self.read("音" * 200), "音" * 200)
        self.assertEqual(len(self.read("\n".join(map(str, range(64)))).split()), 64)
        for text in ("音" * 199 + "\n声", "\n".join(map(str, range(65))), "#" * 65537):
            with self.subTest(length=len(text)), self.assertRaises(ValueError):
                self.read(text)

    def test_example_can_be_loaded(self):
        path = Path(__file__).resolve().parents[1] / "config" / "lexicon.example.txt"
        self.assertIn("耳かき", load_hotwords(path))

    def test_portable_settings_preserve_options_without_private_hints(self):
        config_dir = self.root / "config"
        config_dir.mkdir()
        (config_dir / "lexicon.example.txt").write_text("例", encoding="utf-8")
        (config_dir / "lexicon.txt").write_text("个人词库", encoding="utf-8")
        config = {
            "lexicon_file": "config/lexicon.txt",
            "transcription": {"hotwords": "个人词库", "initial_prompt": "私有背景", "language": "ja"},
        }
        output = self.root / "portable.zip"
        with patch.object(pack_portable, "TOOL_ROOT", self.root), redirect_stdout(io.StringIO()):
            pack_portable.build_zip(output, config)
        with zipfile.ZipFile(output) as archive:
            self.assertEqual(set(archive.namelist()), {
                "voice2text/config/lexicon.example.txt", "voice2text/config/settings.yaml",
            })
            packaged = yaml.safe_load(archive.read("voice2text/config/settings.yaml"))
            self.assertEqual(packaged, {"transcription": {"language": "ja"}})
        self.assertEqual(config["lexicon_file"], "config/lexicon.txt")
        self.assertEqual(config["transcription"]["initial_prompt"], "私有背景")
        self.assertEqual(config["transcription"]["hotwords"], "个人词库")
