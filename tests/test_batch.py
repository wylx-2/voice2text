"""Exercise real queue parsing, progress events, exports and history without loading Whisper."""

import io
import json
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch

from src import cli, history
from src.batch import EVENT_PREFIX
from src.quality import Cue


class BatchTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name).resolve()
        self.logs = self.root / "logs"
        self.queue = self.root / "清单.json"
        self.config = self.root / "settings.yaml"
        self.config.write_text(
            "transcription:\n  language: zh\n  initial_prompt: 私有提示词\n", encoding="utf-8"
        )
        paths = patch.multiple(cli, LOG_DIR=self.logs, CHECKPOINT_DIR=self.logs / "checkpoints")
        paths.start()
        self.addCleanup(paths.stop)
        session = patch.object(cli, "RecognitionSession", autospec=True)
        self.sessions = session.start()
        self.addCleanup(session.stop)
        self.recognize = self.sessions.return_value.recognize
        self.recognize.side_effect = self.simulate

    @staticmethod
    def simulate(path, mode, progress):
        progress(0.5, "一半")
        if path.stem == "错误":
            raise ValueError("无法解码测试文件")
        return [Cue(0.125, 0.9, "私有台词", 0.2, "待复核")], 1.0, path.stem == "缓存"

    def track(self, name):
        audio = self.root / name
        audio.parent.mkdir(parents=True, exist_ok=True)
        audio.touch()
        return audio

    def execute(self, targets, *args, expected=0):
        self.queue.write_text(json.dumps([str(p) for p in targets], ensure_ascii=False), encoding="utf-8")
        stdout = io.StringIO()
        with redirect_stdout(stdout):
            result = cli.main(["--config", str(self.config), "--gui-events", "--queue-file", str(self.queue),
                               *map(str, args)])
        self.assertEqual(result, expected, stdout.getvalue())
        return [json.loads(line[len(EVENT_PREFIX):]) for line in stdout.getvalue().splitlines()
                if line.startswith(EVENT_PREFIX)]

    def test_queue_order_dedup_progress_and_private_history(self):
        a = self.track("一 稿.wav")
        b = self.track("缓存.wav")
        events = self.execute([a, b, a, b], a, "--preset", "drama", "--review")
        self.sessions.assert_called_once()
        self.assertEqual([call.args[0] for call in self.recognize.call_args_list], [a, b])
        self.assertEqual([e["target"] for e in events if e["kind"] == "begin"], [str(a), str(b)])
        self.assertEqual([e["code"] for e in events if e["kind"] == "end"], [0, 0])
        self.assertTrue(all(e["batch_total"] == 2 for e in events))
        progress = [e for e in events if e["kind"] == "progress"]
        self.assertEqual([(e["batch_index"], e["fraction"]) for e in progress],
                         [(1, 0), (1, 0.5), (1, 1), (2, 0), (2, 0.5), (2, 1)])
        run, = history.list_runs(self.logs)
        self.assertEqual(events[0]["run_id"], run["id"])
        self.assertEqual(run["targets"], [str(a), str(b)])
        self.assertEqual((run["status"], run["success"], run["failed"]), ("done", 2, 0))
        self.assertEqual(run["options"]["language"], "zh")
        self.assertEqual(run["options"]["preset"], "drama")
        self.assertIn("write_review", run["options"]["formats"])
        tracks = history.list_tracks(self.logs, run["id"])
        self.assertEqual(tracks, [e["entry"] for e in events if e["kind"] == "result"])
        self.assertEqual([row["status"] for row in tracks], ["done", "cached"])
        self.assertEqual(tracks[0]["review_times"], [0.125])
        self.assertEqual(tracks[0]["review_indices"], [1])
        self.assertEqual(tracks[0]["review"], 1)
        self.assertTrue(Path(tracks[0]["outputs"]["review"]).is_file())
        data = (self.logs / "history.sqlite3").read_bytes()
        for private in ("私有台词", "私有提示词"):
            self.assertNotIn(private.encode(), data)
            self.assertNotIn(private, json.dumps(events, ensure_ascii=False))

    def test_txt_review_from_history_without_a_report(self):
        from src.subtitles import SubtitleDocument

        audio = self.track("重复.wav")
        self.recognize.side_effect = None
        self.recognize.return_value = [
            Cue(4.1, 4.5, "嗯"), Cue(4.5, 4.9, "嗯", .1, "识别置信度低")
        ], 5.0, False
        self.execute([audio], "--txt", "--no-review")
        run, = history.list_runs(self.logs)
        entry, = history.list_tracks(self.logs, run["id"])
        self.assertNotIn("review", entry["outputs"])
        self.assertEqual(entry["review_indices"], [2])
        doc = SubtitleDocument(Path(entry["outputs"]["txt"]))
        doc.mark_reviews(times=entry["review_times"], indices=entry["review_indices"])
        self.assertEqual([i for i, row in enumerate(doc.rows) if row.reason], [2])

    def test_failed_queue_entries_never_block_later_targets(self):
        missing = self.root / "失效.wav"
        bad, good = self.track("错误.wav"), self.track("有效.wav")
        events = self.execute([missing, bad, good], expected=2)
        self.assertEqual([e["code"] for e in events if e["kind"] == "end"], [1, 2, 0])
        self.assertTrue(good.with_suffix(".srt").is_file())
        self.assertFalse(bad.with_suffix(".srt").exists())
        run, = history.list_runs(self.logs)
        self.assertEqual((run["status"], run["success"], run["failed"]), ("failed", 1, 2))
        entries = history.list_tracks(self.logs, run["id"])
        self.assertEqual([e["status"] for e in entries], ["failed", "failed", "done"])
        self.assertEqual(entries[0]["target"], str(missing))
        self.assertIn("无法解码测试文件", entries[1]["error"])

    def test_collection_is_not_an_extra_track_and_completed_outputs_are_preserved(self):
        late = self.track("作品/10.wav")
        early = self.track("作品/2.wav")
        album = early.parent
        self.execute([album], "--combined")
        run, = history.list_runs(self.logs)
        entries = history.list_tracks(self.logs, run["id"])
        self.assertEqual(run["total"], 2)
        self.assertEqual([e["audio"] for e in entries[:2]], [str(early), str(late)])
        self.assertEqual(entries[-1]["status"], "collection")
        combined = Path(entries[-1]["outputs"]["combined"])
        self.assertEqual(combined.read_text(encoding="utf-8").count("私有台词"), 2)
        combined.write_bytes(b"edited collection")
        srt = early.with_suffix(".srt")
        srt.write_bytes(b"manual corrections")
        self.recognize.reset_mock()
        events = self.execute([album], "--combined")
        self.recognize.assert_not_called()
        self.assertEqual(combined.read_bytes(), b"edited collection")
        self.assertEqual(srt.read_bytes(), b"manual corrections")
        self.assertEqual([e["entry"]["status"] for e in events if e["kind"] == "result"],
                         ["skipped", "skipped", "collection"])
        self.assertEqual(history.list_runs(self.logs)[0]["skipped"], 2)

    def test_stop_between_recognition_and_write_keeps_completed_files(self):
        files = [self.track(f"{i}.wav") for i in range(3)]

        def stop_during_second(path, mode, progress):
            result = self.simulate(path, mode, progress)
            if path == files[1]:
                self.sessions.call_args.kwargs["control"].command("stop")
            return result

        self.recognize.side_effect = stop_during_second
        with patch.object(cli.JobControl, "listen"), patch.object(cli.JobControl, "close") as close:
            self.execute(files, "--control-stdin", expected=3)
        close.assert_called_once()
        self.assertEqual(self.recognize.call_count, 2)
        self.assertEqual([p.with_suffix(".srt").exists() for p in files], [True, False, False])
        run, = history.list_runs(self.logs)
        self.assertEqual((run["status"], run["success"], run["failed"]), ("cancelled", 1, 0))
        self.assertTrue(run["finished"])

    def test_invalid_manifest_aborts_before_opening_a_job(self):
        for raw in (b"{", b"[]", b"null", b'[1]', b'[""]', b'["  "]', b'{"targets":[]}', b"\xff"):
            with self.subTest(raw=raw), redirect_stdout(io.StringIO()), patch("builtins.input") as ask:
                self.queue.write_bytes(raw)
                self.assertEqual(cli.main(["--queue-file", str(self.queue)]), 1)
                ask.assert_not_called()
        self.sessions.assert_not_called()
        self.assertFalse(self.logs.exists())

    def test_history_storage_failure_does_not_disable_export_or_events(self):
        file = self.track("测试.wav")
        self.logs.mkdir()
        (self.logs / "history.sqlite3").write_bytes(b"broken")
        events = self.execute([file])
        self.assertTrue(file.with_suffix(".srt").is_file())
        self.assertEqual([e["entry"]["status"] for e in events if e["kind"] == "result"], ["done"])


if __name__ == "__main__":
    unittest.main()
