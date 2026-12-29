import io
import subprocess
import tempfile
import unittest
import wave
from pathlib import Path
from unittest.mock import Mock, patch

import numpy as np

from src import audio_loader as audio


class WavIntegrityTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.path = Path(directory.name) / "录音.wav"

    def write_wav(self, samples):
        with wave.open(str(self.path), "wb") as wav:
            wav.setparams((1, 2, audio.SAMPLE_RATE, 0, "NONE", ""))
            wav.writeframes(samples.astype("<i2", copy=False).tobytes())

    def test_truncated_at_frame_boundary_after_resume(self):
        self.write_wav(np.zeros(audio.SAMPLE_RATE * 2, dtype=np.int16))
        self.path.write_bytes(self.path.read_bytes()[:-20])
        self.assertEqual(audio.probe_audio_duration(self.path), 2.0)
        for start in (0, 0.75):
            with self.subTest(start=start), self.assertRaisesRegex(RuntimeError, "提前结束"):
                list(audio.iter_audio_chunks_16k_mono(self.path, start_sec=start))

    def test_partial_frame(self):
        self.write_wav(np.zeros(8, dtype=np.int16))
        self.path.write_bytes(self.path.read_bytes()[:-1])
        with self.assertRaisesRegex(RuntimeError, "不完整"):
            audio.load_audio_16k_mono(self.path)

    def test_empty_stream_or_resume_past_end(self):
        for count, start in [(0, 0.0), (10, 1.0)]:
            self.write_wav(np.zeros(count, dtype=np.int16))
            with self.subTest(count=count), self.assertRaisesRegex(RuntimeError, "没有可解码"):
                list(audio.iter_audio_chunks_16k_mono(self.path, start_sec=start))

    def test_chunk_and_resumed_tail_cover_same_samples(self):
        samples = np.arange(211 * audio.SAMPLE_RATE, dtype=np.int16)
        self.write_wav(samples)
        options = dict(chunk_seconds=120, normalize_loudness=False)
        chunks = list(audio.iter_audio_chunks_16k_mono(self.path, **options))
        self.assertEqual(len(chunks), 2)
        first, last = chunks
        self.assertEqual(first[0], 0)
        self.assertEqual(first[1], last[0])
        self.assertEqual(last[1], 211)
        self.assertEqual(first[2].size + last[2].size, samples.size)
        tail, = audio.iter_audio_chunks_16k_mono(self.path, start_sec=first[1], **options)
        self.assertEqual(tail[:2], last[:2])
        np.testing.assert_array_equal(tail[2], last[2])
        np.testing.assert_array_equal(tail[2] * 32768, samples[first[2].size:])


class FfmpegIntegrityTests(unittest.TestCase):
    def stream(self, output, returncode=0, stderr=b""):
        self.process = Mock(
            stdout=io.BytesIO(output),
            stderr=io.BytesIO(stderr),
            returncode=returncode,
        )
        self.process.poll.return_value = returncode
        popen = patch.object(audio.subprocess, "Popen", return_value=self.process)
        self.addCleanup(popen.stop)
        self.popen = popen.start()
        return audio._iter_raw_16k_blocks_from_ffmpeg(Path("book.m4b"), "ffmpeg", start_sec=1.25)

    def test_nonzero_exit_after_partial_pcm(self):
        blocks = self.stream(bytes(400), 1, b"broken input")
        self.assertEqual(next(blocks).size, 100)
        with self.assertRaisesRegex(RuntimeError, "退出码 1.*broken input"):
            next(blocks)
        self.assertTrue(self.process.stdout.closed)
        self.assertTrue(self.process.stderr.closed)

    def test_dangling_bytes(self):
        with self.assertRaisesRegex(RuntimeError, "不完整的 PCM"):
            list(self.stream(bytes(9)))

    def test_no_samples(self):
        with self.assertRaisesRegex(RuntimeError, "未解码出音频"):
            list(self.stream(b""))

    def test_successful_seek(self):
        expected = np.array([0.0, -0.2, 0.5], dtype="<f4")
        blocks = list(self.stream(expected.tobytes()))
        np.testing.assert_array_equal(blocks[0], expected)
        cmd = self.popen.call_args.args[0]
        self.assertEqual(cmd[cmd.index("-ss") + 1], "1.250")
        self.assertIn("-xerror", cmd)

    def test_bitrate_estimate_is_not_used_for_integrity(self):
        duration = b"Duration: 00:10:05.51, start: 0.000000, bitrate: 44 kb/s"
        result = subprocess.CompletedProcess(["ffmpeg"], 1, stderr=duration)
        with patch.object(audio, "find_ffmpeg", return_value="ffmpeg"), patch.object(
            audio.subprocess, "run", return_value=result
        ):
            self.assertAlmostEqual(audio.probe_audio_duration(Path("track.mp3")), 605.51)
            result.stderr = b"Estimating duration from bitrate, this may be inaccurate\n" + duration
            self.assertIsNone(audio.probe_audio_duration(Path("track.aac")))


class DurationTests(unittest.TestCase):
    def test_unknown_or_slightly_inaccurate_duration(self):
        for estimated, actual in [(None, 4), (0, 3), (3.4, 3.1), (37000, 36998), (320, 500)]:
            with self.subTest(estimated=estimated, actual=actual):
                audio.validate_decoded_duration(Path("book.m4b"), estimated, actual)

    def test_empty_invalid_or_truncated_audio(self):
        for estimated, actual in [(None, 0), (10, float("nan")), (200, 6.71), (36000, 35900)]:
            with self.subTest(estimated=estimated, actual=actual), self.assertRaises(RuntimeError):
                audio.validate_decoded_duration(Path("book.m4b"), estimated, actual)


if __name__ == "__main__":
    unittest.main()
