"""Atomic output writes and versioned, per-recording transcription checkpoints."""

import hashlib
import json
import logging
import math
import os
import tempfile
from dataclasses import dataclass
from importlib import metadata
from pathlib import Path

from .quality import RawSegment, raw_segment
from .transcriber import resolve_cached_model_path, resolve_device, resolve_local_model_path


def _filesystem_path(path: Path) -> Path:
    """The generated filename can exceed MAX_PATH even when the project itself fits."""
    if os.name != "nt":
        return path
    absolute = os.path.abspath(path)
    if len(absolute) < 240 or absolute.startswith("\\\\?\\"):
        return path
    if absolute.startswith("\\\\"):
        return Path("\\\\?\\UNC\\" + absolute[2:])
    return Path("\\\\?\\" + absolute)


def write_atomic(path: Path, text: str, *, overwrite: bool = True) -> None:
    """Commit only a completely written file. Never truncate an existing file in place."""
    path = _filesystem_path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    f = tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent,
                                    prefix=".voice2text-", suffix=".tmp", delete=False)
    tmp = Path(f.name)
    try:
        with f:
            f.write(text)
        if overwrite:
            os.replace(tmp, path)
        elif os.name == "nt":
            os.rename(tmp, path)  # On Windows, rename refuses an existing destination.
        else:
            os.link(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


def _digest(data) -> str:
    encoded = json.dumps(data, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return hashlib.sha256(encoded.encode("utf-8")).hexdigest()[:24]


def _file_id(path: Path) -> tuple:
    stat = path.stat()
    return os.path.normcase(str(path.resolve())), stat.st_size, stat.st_mtime_ns


def _audio_key(audio: Path) -> str:
    return _digest(os.path.normcase(str(audio.resolve())))


def inference_key(model: dict, transcription: dict, audio: dict, quality: dict) -> str:
    """Output types and postprocessing do not change the original recognition."""
    # Preserve prior non-stable caches. Hints are hashed by content, not filename.
    transcription = dict(transcription)
    if not transcription.get("stable_decode"):
        transcription.pop("stable_decode", None)
    elif transcription.get("retry_low_confidence"):
        transcription["refinement_version"] = 3
    name = model["name"]
    model_path = resolve_local_model_path(name) or resolve_cached_model_path(name)
    assets = []
    if model_path is not None:
        for p in sorted(model_path.iterdir()):
            if p.is_file() and (p.name == "model.bin" or p.suffix == ".json" or p.name.startswith("vocabulary.")):
                assets.append(_file_id(p))
    device, precision = resolve_device(model["device"], model["compute_type"])
    versions = {}
    for package in ("faster-whisper", "ctranslate2"):
        try:
            versions[package] = metadata.version(package)
        except metadata.PackageNotFoundError:
            versions[package] = None
    return _digest({
        "model": name, "assets": assets, "device": device, "precision": precision,
        "transcription": transcription, "audio": audio, "versions": versions,
        "retry_threshold": quality["confidence_threshold"] if transcription.get("retry_low_confidence") else None,
    })


@dataclass(frozen=True)
class RecordingCache:
    directory: Path
    recording: Path
    source: tuple
    signature: str

    @classmethod
    def for_audio(cls, directory: Path, recording: Path, settings_key: str):
        source = _file_id(recording)
        return cls(directory, recording, source, _digest((source, settings_key)))

    def path(self, stage: str) -> Path:
        filename = f"v2-{_audio_key(self.recording)}-{self.signature}.{stage}.json"
        return _filesystem_path(self.directory / filename)

    def check_source(self) -> None:
        try:
            current = _file_id(self.recording)
        except OSError as exc:
            raise RuntimeError("处理期间音频已不可访问，请检查源文件") from exc
        if self.source != current:
            raise RuntimeError("处理期间音频发生变化，请重新运行")

    def read(self, stage: str) -> tuple[float, list[RawSegment]] | None:
        file = self.path(stage)
        if not file.is_file():
            return None
        try:
            data = json.loads(file.read_text(encoding="utf-8"))
            if data["signature"] != self.signature or data["stage"] != stage:
                raise ValueError("识别参数或阶段不匹配")
            end = float(data["resume_sec"])
            if not math.isfinite(end) or end <= 0 or not isinstance(data["raw_items"], list):
                raise ValueError("无效的缓存时长或片段格式")
            items = [raw_segment(row) for row in data["raw_items"]]
            if any(not 0 <= s.start <= s.end <= end + 0.1 for s in items):
                raise ValueError("缓存时间戳超出音频范围")
            self.check_source()
            return end, items
        except (OSError, ValueError, TypeError, KeyError, IndexError, OverflowError) as exc:
            logging.getLogger("voice2text").warning("无法使用缓存 %s，%s", file.name, exc)
            return None

    def save(self, stage: str, end: float, items: list[RawSegment]) -> None:
        self.check_source()
        # Preserve the six-field layout when no acoustic review metadata is needed.
        rows = [s[:6] if isinstance(s, RawSegment) and not s.refinement else s for s in items]
        data = {"signature": self.signature, "stage": stage, "audio_name": self.recording.name,
                "resume_sec": end, "raw_items": rows}
        write_atomic(self.path(stage), json.dumps(data, ensure_ascii=False, allow_nan=False, separators=(",", ":")))


def clear_recording_cache(directory: Path, recording: Path) -> int:
    count = 0
    for stage in ("part", "done"):
        for file in _filesystem_path(directory).glob(f"v2-{_audio_key(recording)}-*.{stage}.json"):
            _filesystem_path(file).unlink()
            count += 1
    return count
