import shutil
import subprocess
import wave
from math import gcd
from pathlib import Path
from typing import Optional

import numpy as np
from scipy.signal import resample_poly


TOOL_ROOT = Path(__file__).resolve().parent.parent


def find_ffmpeg(configured_path: str = "") -> Optional[str]:
    """Locate ffmpeg executable: config path -> bundled bin/ffmpeg.exe -> system PATH."""
    if configured_path:
        p = Path(configured_path)
        if not p.is_absolute():
            p = TOOL_ROOT / p
        if p.is_file():
            return str(p)

    bundled = TOOL_ROOT / "bin" / ("ffmpeg.exe" if shutil.which("cmd") else "ffmpeg")
    if bundled.is_file():
        return str(bundled)

    found = shutil.which("ffmpeg")
    if found:
        return found
    return None


def _load_pcm_wav_16k_mono(wav_path: Path) -> np.ndarray:
    """Fast native decoder for standard PCM WAV (16/24/32-bit)."""
    with wave.open(str(wav_path), "rb") as w:
        nch = w.getnchannels()
        sw = w.getsampwidth()
        sr = w.getframerate()
        nframes = w.getnframes()
        raw = w.readframes(nframes)

    if sw == 2:
        data = np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32768.0
    elif sw == 3:
        b = np.frombuffer(raw, dtype=np.uint8).reshape(-1, 3)
        x = (
            b[:, 0].astype(np.int32)
            | (b[:, 1].astype(np.int32) << 8)
            | (b[:, 2].astype(np.int32) << 16)
        )
        x = np.where(x >= 0x800000, x - 0x1000000, x)
        data = x.astype(np.float32) / 8388608.0
    elif sw == 4:
        data = np.frombuffer(raw, dtype="<i4").astype(np.float32) / 2147483648.0
    else:
        raise ValueError(f"Unsupported WAV sample width: {sw} bytes")

    if nch > 1:
        data = data.reshape(-1, nch).mean(axis=1)

    if sr != 16000:
        g = gcd(16000, sr)
        data = resample_poly(data, 16000 // g, sr // g).astype(np.float32)

    return np.ascontiguousarray(data, dtype=np.float32)


def _load_via_ffmpeg_16k_mono(audio_path: Path, ffmpeg_exe: str) -> np.ndarray:
    """Decode any audio format (mp3, flac, m4a, ogg, opus, wma, etc.) via ffmpeg to 16kHz mono float32."""
    cmd = [
        ffmpeg_exe,
        "-nostdin",
        "-v",
        "error",
        "-i",
        str(audio_path),
        "-f",
        "f32le",
        "-acodec",
        "pcm_f32le",
        "-ac",
        "1",
        "-ar",
        "16000",
        "pipe:1",
    ]
    proc = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, check=False)
    if proc.returncode != 0:
        err = proc.stderr.decode("utf-8", errors="replace").strip()
        raise RuntimeError(f"ffmpeg failed on {audio_path.name}: {err}")
    return np.ascontiguousarray(np.frombuffer(proc.stdout, dtype="<f4"), dtype=np.float32)


def normalize_asmr_loudness(
    data: np.ndarray,
    target_p99: float = 0.25,
    max_gain: float = 316.0,
) -> np.ndarray:
    """Robust 99th-percentile loudness normalization with soft limiting for quiet ASMR/binaural tracks."""
    if data.size == 0:
        return data
    p99 = float(np.percentile(np.abs(data), 99))
    if p99 > 1e-6:
        gain = min(target_p99 / p99, max_gain)
        if gain > 1.0:
            data = np.tanh(data * gain) * 0.98
    return np.ascontiguousarray(data, dtype=np.float32)


def load_audio_16k_mono(
    audio_path: Path,
    normalize_loudness: bool = True,
    target_p99: float = 0.25,
    max_gain: float = 316.0,
    ffmpeg_path: str = "",
) -> np.ndarray:
    """Load an audio file as a 16kHz mono float32 array ready for faster-whisper."""
    data: Optional[np.ndarray] = None

    if audio_path.suffix.lower() == ".wav":
        try:
            data = _load_pcm_wav_16k_mono(audio_path)
        except (wave.Error, ValueError):
            data = None

    if data is None:
        ffmpeg_exe = find_ffmpeg(ffmpeg_path)
        if not ffmpeg_exe:
            raise RuntimeError(
                f"需要 ffmpeg 才能解码 {audio_path.suffix} 格式文件，请在 PATH 中安装 ffmpeg 或在 config/settings.yaml 中配置 audio.ffmpeg_path。"
            )
        data = _load_via_ffmpeg_16k_mono(audio_path, ffmpeg_exe)

    if normalize_loudness:
        data = normalize_asmr_loudness(data, target_p99=target_p99, max_gain=max_gain)

    return data
