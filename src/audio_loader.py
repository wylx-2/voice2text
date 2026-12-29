import re
import shutil
import subprocess
import sys
import threading
import wave
from contextlib import closing
from math import gcd, isfinite
from pathlib import Path
from typing import Callable, Iterator, List, Optional, Tuple

import numpy as np
from scipy.signal import resample_poly


TOOL_ROOT = Path(__file__).resolve().parent.parent
SAMPLE_RATE = 16000
_DURATION_RE = re.compile(r"Duration:\s*(\d+):(\d+):(\d+(?:\.\d+)?)")


def _win_no_window_flags() -> int:
    return subprocess.CREATE_NO_WINDOW if sys.platform == "win32" else 0


def find_ffmpeg(configured_path: str = "") -> Optional[str]:
    """Locate ffmpeg executable: config path -> bundled bin/ffmpeg.exe -> system PATH."""
    if configured_path:
        p = Path(configured_path)
        if not p.is_absolute():
            p = TOOL_ROOT / p
        if p.is_file():
            return str(p)

    bundled = TOOL_ROOT / "bin" / ("ffmpeg.exe" if sys.platform == "win32" else "ffmpeg")
    if bundled.is_file():
        return str(bundled)

    found = shutil.which("ffmpeg")
    if found:
        return found
    return None


def probe_audio_duration(audio_path: Path, ffmpeg_path: str = "") -> Optional[float]:
    """Quickly probe total audio duration in seconds without decoding the stream."""
    if audio_path.suffix.lower() == ".wav":
        try:
            with wave.open(str(audio_path), "rb") as w:
                sr = w.getframerate()
                if sr > 0:
                    return w.getnframes() / float(sr)
        except Exception:
            pass

    ffmpeg_exe = find_ffmpeg(ffmpeg_path)
    if not ffmpeg_exe:
        return None

    try:
        proc = subprocess.run(
            [ffmpeg_exe, "-nostdin", "-hide_banner", "-i", str(audio_path)],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
            timeout=15,
            check=False,
            creationflags=_win_no_window_flags(),
        )
        stderr_text = proc.stderr.decode("utf-8", errors="replace")
        # 裸 AAC 和部分 VBR MP3 没有可靠的时长字段。用码率推算的时长
        # 可能相差数分钟，不能用来决定解码完整性或断点是否有效。
        if "estimating duration from bitrate" in stderr_text.lower():
            return None
        m = _DURATION_RE.search(stderr_text)
        if m:
            hrs, mins, secs = int(m.group(1)), int(m.group(2)), float(m.group(3))
            return hrs * 3600.0 + mins * 60.0 + secs
    except Exception:
        pass
    return None


def validate_decoded_duration(
    audio_path: Path, estimated_sec: Optional[float], decoded_sec: float
) -> None:
    """Check the absolute end of decoded audio, including any resumed prefix."""
    if not isfinite(decoded_sec) or decoded_sec <= 0.0:
        raise RuntimeError(f"{audio_path.name} 未解码出有效音频")
    if estimated_sec is None or not isfinite(estimated_sec) or estimated_sec <= 0.0:
        return

    # 容纳编码器延迟、填充和容器时间戳的偏差。对超长录音也最多放宽 5 秒。
    tolerance = max(1.0, min(5.0, estimated_sec * 0.005))
    if estimated_sec - decoded_sec > tolerance:
        raise RuntimeError(
            f"{audio_path.name} 可能未解码完整，预计 {estimated_sec:.2f} 秒，"
            f"实际仅解码至 {decoded_sec:.2f} 秒，请检查源文件"
        )


def normalize_asmr_loudness(
    data: np.ndarray,
    target_p99: float = 0.25,
    max_gain: float = 316.0,
) -> np.ndarray:
    """Fast, low-memory in-place 99th-percentile loudness normalization with soft limiting."""
    if data.size == 0:
        return data
    if data.dtype != np.float32 or not data.flags.writeable or not data.flags.c_contiguous:
        data = np.array(data, dtype=np.float32, copy=True, order="C")

    # 均匀步长抽样估算 99 分位数（上限 50 万样本，耗时 < 3ms 且避免整数组拷贝）
    step = max(1, data.size // 500_000)
    sample_abs = np.abs(data[::step])
    p99 = float(np.percentile(sample_abs, 99))
    del sample_abs

    if p99 > 1e-5:
        gain = min(target_p99 / p99, max_gain)
        if gain > 1.0:
            np.multiply(data, np.float32(gain), out=data)
            np.tanh(data, out=data)
            np.multiply(data, np.float32(0.98), out=data)
    return data


def _find_silence_split_sample(
    buf: np.ndarray,
    target_samples: int,
    search_window_sec: float = 45.0,
    sr: int = SAMPLE_RATE,
) -> int:
    """
    在切块目标边界前的 45 秒区间内寻找能量最低的连续 0.45 秒静音停顿处切分，
    避免把完整句子或日语促音从中间截断。
    """
    if buf.size < target_samples:
        return buf.size

    min_keep = min(target_samples, sr * 30)
    start_search = max(min_keep, target_samples - int(search_window_sec * sr))
    region = buf[start_search:target_samples]

    win = int(0.15 * sr)  # 150ms 子窗口，连续 3 窗 = 450ms 句间停顿
    n_win = region.size // win
    if n_win < 4:
        return target_samples

    frames = region[: n_win * win].reshape(n_win, win)
    energy = np.mean(frames * frames, axis=1)
    tri_energy = energy[:-2] + energy[1:-1] + energy[2:]
    best_idx = int(np.argmin(tri_energy))
    split_offset = int((best_idx + 1.5) * win)
    return min(target_samples, max(start_search, start_search + split_offset))


def _decode_wav_block_to_16k_mono(raw: bytes, nch: int, sw: int, sr: int) -> np.ndarray:
    if not raw:
        return np.empty(0, dtype=np.float32)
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

    if sr != SAMPLE_RATE and data.size > 0:
        g = gcd(SAMPLE_RATE, sr)
        data = resample_poly(data, SAMPLE_RATE // g, sr // g).astype(np.float32)

    return np.ascontiguousarray(data, dtype=np.float32)


def _iter_raw_16k_blocks_from_wav(wav_path: Path, start_sec: float = 0.0) -> Iterator[np.ndarray]:
    with wave.open(str(wav_path), "rb") as w:
        nch = w.getnchannels()
        sw = w.getsampwidth()
        sr = w.getframerate()
        nframes = w.getnframes()
        if sw not in (2, 3, 4) or sr <= 0:
            raise ValueError(f"Unsupported WAV format: sw={sw}, sr={sr}")

        start_frame = max(0, int(round(start_sec * sr)))
        if start_frame >= nframes:
            raise RuntimeError(f"{wav_path.name} 从 {start_sec:.3f} 秒起没有可解码的 WAV 音频帧")
        if start_frame:
            w.setpos(start_frame)

        block_frames = sr * 30  # 每次读取 30 秒
        while True:
            raw = w.readframes(block_frames)
            if not raw:
                if w.tell() < nframes:
                    raise RuntimeError(
                        f"{wav_path.name} WAV 数据提前结束，声明 {nframes} 帧，"
                        f"仅读取至第 {w.tell()} 帧"
                    )
                break
            if len(raw) % (nch * sw):
                raise RuntimeError(f"{wav_path.name} WAV 数据含不完整的音频帧")
            arr = _decode_wav_block_to_16k_mono(raw, nch, sw, sr)
            if arr.size > 0:
                yield arr


def _iter_raw_16k_blocks_from_ffmpeg(
    audio_path: Path,
    ffmpeg_exe: str,
    start_sec: float = 0.0,
) -> Iterator[np.ndarray]:
    cmd: List[str] = [ffmpeg_exe, "-nostdin", "-v", "error", "-xerror"]
    if start_sec > 0.0:
        cmd.extend(["-ss", f"{start_sec:.3f}"])
    cmd.extend(
        [
            "-i",
            str(audio_path),
            "-f",
            "f32le",
            "-acodec",
            "pcm_f32le",
            "-ac",
            "1",
            "-ar",
            str(SAMPLE_RATE),
            "pipe:1",
        ]
    )

    proc = subprocess.Popen(
        cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        creationflags=_win_no_window_flags(),
    )
    stderr_chunks: List[bytes] = []

    def _drain_stderr() -> None:
        assert proc.stderr is not None
        try:
            while True:
                chunk = proc.stderr.read(4096)
                if not chunk:
                    break
                stderr_chunks.append(chunk)
                if len(stderr_chunks) > 8:
                    stderr_chunks.pop(0)
        except Exception:
            pass

    err_thread = threading.Thread(target=_drain_stderr, daemon=True)
    err_thread.start()

    block_bytes = SAMPLE_RATE * 30 * 4  # 每次读取 30 秒 16kHz float32 (约 1.92 MB)
    carry_bytes = b""
    yielded_any = False

    try:
        assert proc.stdout is not None
        while True:
            buf = proc.stdout.read(block_bytes)
            if not buf:
                break
            if carry_bytes:
                buf = carry_bytes + buf
                carry_bytes = b""
            rem = len(buf) % 4
            if rem:
                carry_bytes = buf[-rem:]
                buf = buf[:-rem]
            if buf:
                arr = np.array(np.frombuffer(buf, dtype="<f4"), dtype=np.float32, copy=True)
                yielded_any = True
                yield arr

        proc.wait(timeout=10)
        err_thread.join(timeout=2)
        if proc.returncode != 0:
            err_msg = b"".join(stderr_chunks).decode("utf-8", errors="replace").strip()
            raise RuntimeError(
                f"ffmpeg 解码失败 ({audio_path.name}，退出码 {proc.returncode}) {err_msg}"
            )
        if carry_bytes:
            raise RuntimeError(f"{audio_path.name} ffmpeg 输出含不完整的 PCM 采样")
        if not yielded_any:
            raise RuntimeError(f"{audio_path.name} ffmpeg 未解码出音频")
    finally:
        # Windows 管道注意：子进程仍在向满缓冲 stdout 写入时，若先 close(stdout) 会死锁阻塞；
        # 必须先终止 ffmpeg 子进程，再安全关闭管道句柄。
        if proc.poll() is None:
            try:
                proc.terminate()
                proc.wait(timeout=2)
            except Exception:
                try:
                    proc.kill()
                    proc.wait(timeout=2)
                except Exception:
                    pass
        for pipe in (proc.stdout, proc.stderr):
            if pipe is not None:
                try:
                    pipe.close()
                except Exception:
                    pass


def iter_audio_chunks_16k_mono(
    audio_path: Path,
    chunk_seconds: float = 600.0,
    start_sec: float = 0.0,
    normalize_loudness: bool = True,
    target_p99: float = 0.25,
    max_gain: float = 316.0,
    ffmpeg_path: str = "",
    on_decoded: Optional[Callable[[float], None]] = None,
    check_control: Optional[Callable[[], None]] = None,
) -> Iterator[Tuple[float, float, np.ndarray]]:
    """
    流式解码并按静音边界切分长音频（如 10+ 小时的单文件 .m4b 有声书），
    将峰值内存恒定控制在数百 MB 以内，同时保证采样级零时间漂移。
    每次产出: (chunk_start_sec, chunk_end_sec, chunk_audio_16k_float32)
    """
    chunk_seconds = max(120.0, float(chunk_seconds))
    target_samples = int(round(chunk_seconds * SAMPLE_RATE))
    # 若剩余尾巴不足 90 秒，直接并入当前块，避免产生极短尾块
    tail_merge_samples = int(round(90.0 * SAMPLE_RATE))

    raw_iter: Optional[Iterator[np.ndarray]] = None
    if audio_path.suffix.lower() == ".wav":
        try:
            with wave.open(str(audio_path), "rb") as w:
                if w.getsampwidth() in (2, 3, 4) and w.getframerate() > 0:
                    raw_iter = _iter_raw_16k_blocks_from_wav(audio_path, start_sec=start_sec)
        except Exception:
            raw_iter = None

    if raw_iter is None:
        ffmpeg_exe = find_ffmpeg(ffmpeg_path)
        if not ffmpeg_exe:
            raise RuntimeError(
                f"需要 ffmpeg 才能解码 {audio_path.suffix} 格式文件，请在 PATH 中安装 ffmpeg 或在 config/settings.yaml 中配置 audio.ffmpeg_path。"
            )
        raw_iter = _iter_raw_16k_blocks_from_ffmpeg(audio_path, ffmpeg_exe, start_sec=start_sec)

    pending_blocks: List[np.ndarray] = []
    pending_samples = 0
    consumed_samples = 0

    # Cancellation can occur inside a block or while waiting for the next
    # inference call. Always release the WAV handle or the FFmpeg pipes.
    with closing(raw_iter):
        if check_control is not None:
            check_control()
        for block in raw_iter:
            if check_control is not None:
                check_control()
            pending_blocks.append(block)
            pending_samples += block.size

            while pending_samples > target_samples + tail_merge_samples:
                merged = (
                    pending_blocks[0]
                    if len(pending_blocks) == 1
                    else np.concatenate(pending_blocks)
                )
                split_idx = _find_silence_split_sample(merged, target_samples)
                chunk = np.array(merged[:split_idx], dtype=np.float32, copy=True)
                remainder = np.array(merged[split_idx:], dtype=np.float32, copy=True)
                del merged

                pending_blocks = [remainder] if remainder.size > 0 else []
                pending_samples = remainder.size

                c_start = start_sec + consumed_samples / float(SAMPLE_RATE)
                consumed_samples += split_idx
                c_end = start_sec + consumed_samples / float(SAMPLE_RATE)

                if normalize_loudness:
                    chunk = normalize_asmr_loudness(
                        chunk, target_p99=target_p99, max_gain=max_gain
                    )
                yield c_start, c_end, chunk

    if pending_samples > 0:
        final_chunk = (
            np.array(pending_blocks[0], dtype=np.float32, copy=True)
            if len(pending_blocks) == 1
            else np.concatenate(pending_blocks).astype(np.float32, copy=False)
        )
        pending_blocks.clear()
        c_start = start_sec + consumed_samples / float(SAMPLE_RATE)
        consumed_samples += final_chunk.size
        c_end = start_sec + consumed_samples / float(SAMPLE_RATE)

        if on_decoded is not None:
            on_decoded(c_end)
        if normalize_loudness:
            final_chunk = normalize_asmr_loudness(
                final_chunk, target_p99=target_p99, max_gain=max_gain
            )
        yield c_start, c_end, final_chunk


def load_audio_16k_mono(
    audio_path: Path,
    normalize_loudness: bool = True,
    target_p99: float = 0.25,
    max_gain: float = 316.0,
    ffmpeg_path: str = "",
) -> np.ndarray:
    """Load a complete audio file as a 16kHz mono float32 array (for short tracks)."""
    parts = [
        chunk
        for _, _, chunk in iter_audio_chunks_16k_mono(
            audio_path,
            chunk_seconds=86400.0,
            normalize_loudness=normalize_loudness,
            target_p99=target_p99,
            max_gain=max_gain,
            ffmpeg_path=ffmpeg_path,
        )
    ]
    if not parts:
        return np.empty(0, dtype=np.float32)
    return parts[0] if len(parts) == 1 else np.concatenate(parts)
