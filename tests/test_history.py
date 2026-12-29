"""Task history remains usable between processes, including interrupted runs."""

import sqlite3
import tempfile
import unittest
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from pathlib import Path
from unittest.mock import patch

from src import history


class HistoryTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.logs = Path(temp.name) / "日志"
        self.log_file = self.logs / "run.log"
        self.source = str(Path(temp.name) / "语音 '1'.wav")
        self.options = {"preset": "drama", "model": {"device": "auto"}}

    def start(self):
        return history.start_run(self.logs, self.log_file, [self.source], self.options, "skip")

    def test_read_without_prior_run_creates_nothing(self):
        self.assertEqual(history.list_runs(self.logs), [])
        self.assertEqual(history.list_tracks(self.logs, "missing"), [])
        self.assertFalse(history.delete_run(self.logs, "missing"))
        self.assertFalse(self.logs.exists())

    def test_tracks_committed_in_order_even_before_finish(self):
        key = self.start()
        entries = [
            {"target": self.source, "audio": self.source, "outputs": {"srt": "字幕.srt"},
             "status": status, "review": None, "extra": [idx, 2.3]}
            for idx, status in enumerate(("done", "collection", "skipped", "cached", "failed"))
        ]
        entries[-1]["error"] = "解码错误"
        for entry in entries:
            history.add_track(self.logs, key, entry)
        self.assertEqual(history.list_tracks(self.logs, key), entries)
        run, = history.list_runs(self.logs)
        self.assertEqual(run["id"], key)
        self.assertEqual(run["targets"], [self.source])
        self.assertEqual(run["options"], self.options)
        self.assertEqual(run["mode"], "skip")
        self.assertEqual(run["log_file"], str(self.log_file))
        self.assertEqual(run["status"], "running")
        self.assertIsNone(run["finished"])
        self.assertEqual([run[k] for k in ("done", "cached", "skipped", "failed", "success", "total")],
                         [1, 1, 1, 1, 3, 4])
        history.finish_run(self.logs, key, "cancelled")
        finished, = history.list_runs(self.logs)
        self.assertEqual(finished["status"], "cancelled")
        self.assertTrue(finished["finished"])
        self.assertEqual(history.list_tracks(self.logs, key), entries)

    def test_recent_runs_limit_and_same_second(self):
        ids = [self.start() for _ in range(3)]
        self.assertEqual(len(set(ids)), 3)
        self.assertEqual([r["id"] for r in history.list_runs(self.logs, 2)], ids[:0:-1])
        self.assertEqual(history.list_runs(self.logs, 0), [])
        self.assertEqual(history.list_runs(self.logs)[0]["total"], 0)

    def test_delete_only_removes_specified_run_and_its_rows(self):
        first, second = self.start(), self.start()
        subtitle = self.logs / "example.srt"
        subtitle.write_bytes(b"manual")
        self.log_file.write_bytes(b"history")
        entry = {"status": "done", "outputs": {"srt": str(subtitle)}}
        for key in (first, second):
            history.add_track(self.logs, key, entry)
        self.assertTrue(history.delete_run(self.logs, first))
        history.add_track(self.logs, first, entry)
        history.finish_run(self.logs, first, "done")
        self.assertFalse(history.delete_run(self.logs, first))
        self.assertEqual(history.list_tracks(self.logs, first), [])
        self.assertEqual(history.list_tracks(self.logs, second), [entry])
        self.assertEqual([r["id"] for r in history.list_runs(self.logs)], [second])
        self.assertEqual(subtitle.read_bytes(), b"manual")
        self.assertEqual(self.log_file.read_bytes(), b"history")

    def test_private_transcript_data_is_not_persisted(self):
        key = self.start()
        secret = "这里是未发布的全文"
        history.add_track(self.logs, key, {"status": "done", "cues": 5, "text": secret,
                                          "segments": [secret], "words": [secret]})
        self.assertEqual(history.list_tracks(self.logs, key), [{"status": "done", "cues": 5}])
        self.assertNotIn(secret.encode(), (self.logs / "history.sqlite3").read_bytes())

    def test_broken_storage_is_nonfatal(self):
        self.logs.mkdir()
        path = self.logs / "history.sqlite3"
        path.write_bytes(b"not a sqlite database")
        with self.assertLogs("voice2text", level="WARNING"):
            self.assertEqual(self.start(), "")
            history.add_track(self.logs, "", {"status": "done"})
            history.finish_run(self.logs, "", "failed")
            self.assertEqual(history.list_runs(self.logs), [])
            self.assertEqual(history.list_tracks(self.logs, "run"), [])
            self.assertFalse(history.delete_run(self.logs, "run"))
        self.assertEqual(path.read_bytes(), b"not a sqlite database")
        with patch.object(history.sqlite3, "connect", side_effect=sqlite3.OperationalError("locked")):
            with self.assertLogs("voice2text", level="WARNING"):
                self.assertEqual(self.start(), "")
                history.add_track(self.logs, "other", {"status": "cached"})
                history.finish_run(self.logs, "other", "done")

    def test_bad_row_does_not_hide_other_tracks_or_runs(self):
        first, second = self.start(), self.start()
        history.add_track(self.logs, first, {"status": "cached"})
        history.add_track(self.logs, first, {"status": "done"})
        with closing(sqlite3.connect(self.logs / "history.sqlite3")) as db, db:
            db.execute("UPDATE tracks SET entry='{' WHERE status='cached'")
            db.execute("UPDATE runs SET options='[]' WHERE id=?", (second,))
        with self.assertLogs("voice2text", level="WARNING"):
            self.assertEqual(history.list_tracks(self.logs, first), [{"status": "done"}])
            self.assertEqual([r["id"] for r in history.list_runs(self.logs)], [first])

    def test_concurrent_writers_do_not_mix_results(self):
        def run(n):
            key = self.start()
            for i in range(5):
                history.add_track(self.logs, key, {"status": "cached", "target": n, "index": i})
            history.finish_run(self.logs, key, "done")
            return key

        with ThreadPoolExecutor(max_workers=3) as pool:
            keys = list(pool.map(run, range(3)))
        self.assertEqual(len(history.list_runs(self.logs)), 3)
        for n, key in enumerate(keys):
            tracks = history.list_tracks(self.logs, key)
            self.assertEqual([(t["target"], t["index"]) for t in tracks], [(n, i) for i in range(5)])


if __name__ == "__main__":
    unittest.main()
