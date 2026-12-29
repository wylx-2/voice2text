"""Offline tests of the GUI command pipe and cooperative cancellation boundaries."""

import io
import json
import logging
import os
import tempfile
import threading
import unittest
import wave
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import Mock, patch

import numpy as np

from src.audio_loader import iter_audio_chunks_16k_mono
from src.job_control import JobCancelled, JobControl
from src.quality import RawSegment
from src.recognition import RecognitionSession
from src.settings import resolve_config
from src.transcriber import LocalWhisperTranscriber


class ControlTests(unittest.TestCase):
    def setUp(self):
        read_fd, write_fd = os.pipe()
        self.writer = os.fdopen(write_fd, "wb", buffering=0)
        self.reader = os.fdopen(read_fd, "r", encoding="utf-8")
        self.addCleanup(self.reader.close)
        self.addCleanup(self.writer.close)
        self.control = JobControl()
        self.control.listen(self.reader)
        self.addCleanup(self.control.close)

    def start_worker(self):
        self.paused = threading.Event()
        self.stopped = threading.Event()
        self.running = threading.Event()
        self.events = []

        def notify(status):
            self.events.append(status)
            getattr(self, status).set()

        self.control._notify = notify

        def worker():
            try:
                while not self.stopped.wait(0.005):
                    self.control.check()
            except JobCancelled:
                self.stopped.set()

        task = threading.Thread(target=worker, daemon=True)
        task.start()
        self.addCleanup(task.join, 2)
        self.addCleanup(self.control.close)

    def test_split_and_batched_commands_pause_once_then_continue(self):
        self.start_worker()
        self.writer.write(b"ignored\npau")
        self.writer.write(b"se\r\npause\n")
        self.assertTrue(self.paused.wait(2))
        self.assertFalse(self.running.is_set())
        self.writer.write(b"resume\n")
        self.assertTrue(self.running.wait(2))
        self.writer.write(b"stop\nresume\n")
        self.assertTrue(self.stopped.wait(2))
        self.assertEqual(self.events, ["paused", "running"])
        with self.assertRaises(JobCancelled):
            self.control.check()

    def test_eof_wakes_paused_worker_without_resume(self):
        self.start_worker()
        self.writer.write(b"pause\n")
        self.assertTrue(self.paused.wait(2))
        self.writer.close()
        self.assertTrue(self.stopped.wait(2))
        self.assertEqual(self.events, ["paused"])

    def test_stop_during_pause(self):
        self.start_worker()
        self.writer.write(b"pause\n")
        self.assertTrue(self.paused.wait(2))
        self.writer.write(b"stop\n")
        self.assertTrue(self.stopped.wait(2))
        self.assertEqual(self.events, ["paused"])

    def test_close_while_gui_keeps_pipe_open(self):
        self.writer.write(b"pau")
        self.control.close()
        self.assertFalse(self.control._reader.is_alive())
        self.assertFalse(self.reader.closed)

    def test_normal_control_messages_and_active_time(self):
        clock = [1.0]
        stream = io.StringIO()
        notify = self.control._notify

        def on_event(status):
            notify(status)
            if status == "paused":
                clock[0] += 300.0
                self.control.command("resume")

        self.control._notify = on_event
        with patch("src.job_control.time.monotonic", side_effect=lambda: clock[0]), redirect_stdout(stream):
            start = self.control.active_time()
            clock[0] += 3.0
            self.control.command("pause")
            self.control.check()
            clock[0] += 7.0
            self.assertEqual(self.control.active_time() - start, 10.0)
        self.assertEqual([json.loads(line.removeprefix("@@V2T@@")) for line in stream.getvalue().splitlines()],
                         [{"control": "paused"}, {"control": "running"}])


class CancellationTests(unittest.TestCase):
    def setUp(self):
        self.control = JobControl()
        self.tr = LocalWhisperTranscriber.__new__(LocalWhisperTranscriber)
        self.tr.hallucination_patterns = ()
        self.tr.model = Mock()
        self.tr.device, self.tr.compute_type = "cpu", "int8"
        self.tr.load_seconds, self.tr.resolved_source = 0, "mock"

    def test_cancel_during_decoder_closes_generator(self):
        closed = threading.Event()

        def blocks():
            try:
                self.control.command("stop")
                yield np.zeros(16000, dtype=np.float32)
                self.fail("decoder continued after cancellation")
            finally:
                closed.set()

        with patch("src.audio_loader.find_ffmpeg", return_value="mock"), patch(
            "src.audio_loader._iter_raw_16k_blocks_from_ffmpeg", return_value=blocks()
        ):
            with self.assertRaises(JobCancelled):
                list(iter_audio_chunks_16k_mono(Path("music.flac"), check_control=self.control.check))
            self.assertTrue(closed.is_set())

    def test_stop_between_segments_does_not_commit_unfinished_chunk(self):
        def segments():
            self.control.command("stop")
            yield RawSegment(0, 1, "first")
            self.fail("further recognition after stop")

        save = Mock()
        self.tr.model.transcribe.return_value = (segments(), None)
        with self.assertRaises(JobCancelled):
            self.tr.transcribe(np.ones(32000), control=self.control, on_chunk_done=save)
        save.assert_not_called()

    def test_cancellation_during_retry_is_not_a_retry_failure(self):
        def infer(*args, **kwargs):
            if self.tr.model.transcribe.call_count == 2:
                self.control.command("stop")
            return iter([RawSegment(0, 1, "quiet", -2)]), None

        save = Mock()
        self.tr.model.transcribe.side_effect = infer
        with self.assertRaises(JobCancelled):
            self.tr.transcribe(np.ones(32000), control=self.control, retry_low_confidence=True, on_chunk_done=save)
        self.assertEqual(self.tr.model.transcribe.call_count, 2)
        save.assert_not_called()

    def test_interruption_preserves_checkpoint_and_resumes(self):
        with tempfile.TemporaryDirectory() as folder:
            base = Path(folder)
            path = base / "test.wav"
            cache = base / "checkpoints"
            (base / "model.bin").write_bytes(b"local")
            with wave.open(str(path), "wb") as audio:
                audio.setparams((1, 2, 16000, 0, "NONE", ""))
                audio.writeframes(bytes(211 * 16000 * 2))
            config = resolve_config({"model": {"name": str(base), "device": "cpu"},
                                     "audio": {"chunk_seconds": 120}})
            logger = logging.getLogger("test")
            session = RecognitionSession(config, cache, logger, control=self.control)
            with patch("src.recognition.LocalWhisperTranscriber", return_value=self.tr):
                with self.assertRaises(JobCancelled):
                    session.recognize(path, "skip", lambda *_: self.control.command("stop"))
                part, = cache.glob("*.part.json")
                position = json.loads(part.read_text("utf-8"))["resume_sec"]
                self.assertTrue(0 < position < 211)
                self.assertFalse(list(cache.glob("*.done.json")))
                with patch("src.recognition.iter_audio_chunks_16k_mono", wraps=iter_audio_chunks_16k_mono) as stream:
                    result = RecognitionSession(config, cache, logger).recognize(path, "skip", lambda *_: None)
                    self.assertEqual(stream.call_args.kwargs["start_sec"], position)
                self.assertEqual(result, ([], 211.0, False))
                self.assertFalse(part.exists())
                self.assertEqual(len(list(cache.glob("*.done.json"))), 1)


if __name__ == "__main__":
    unittest.main()
