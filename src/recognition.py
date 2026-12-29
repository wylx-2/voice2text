"""Run inference lazily and share the loaded Whisper model across input targets."""

import logging
from pathlib import Path
from typing import Callable

from .audio_loader import iter_audio_chunks_16k_mono, probe_audio_duration, validate_decoded_duration
from .job_control import JobControl
from .quality import Cue, clean_segments
from .settings import AUDIO_DEFAULTS
from .storage import RecordingCache, inference_key
from .transcriber import LocalWhisperTranscriber
from .writers import format_short_time


class RecognitionSession:
    def __init__(self, config: dict, directory: Path, logger: logging.Logger, control: JobControl | None = None):
        self.control = control or JobControl()
        self.settings = config["model"].copy()
        self.options = config["transcription"].copy()
        self.audio = {key: config["audio"][key] for key in AUDIO_DEFAULTS}
        if self.options.get("whisper_gaps"):
            self.options["gap_normalization"] = (
                (self.audio["target_p99"], self.audio["max_gain"]) if self.audio["normalize_loudness"] else None
            )
        self.quality = config["quality"]
        self.patterns = config.get("hallucination_patterns", [])
        self.directory = directory
        self.logger = logger
        self._model = None
        self._key = None

    def _cache(self, path: Path) -> RecordingCache:
        if self._key is None:
            options = self.options
            if options["stable_decode"] and options["retry_low_confidence"]:
                # These rules also screen replacement candidates during inference.
                options = dict(options, retry_patterns=self.patterns)
            self._key = inference_key(self.settings, options, self.audio, self.quality)
        return RecordingCache.for_audio(self.directory, path, self._key)

    def _load_model(self):
        if self._model is None:
            self._model = LocalWhisperTranscriber(
                model_name=self.settings["name"], device=self.settings["device"],
                compute_type=self.settings["compute_type"],
                prefer_local_cache=self.settings["prefer_local_cache"],
                hallucination_patterns=self.patterns,
            )
            # The initial download or a fallback to CPU changes the actual cache identity.
            self.settings.update(device=self._model.device, compute_type=self._model.compute_type)
            self._key = None
            self.logger.info("模型加载完成 (%s) | %s / %s | 耗时 %.1fs", self._model.resolved_source,
                             self._model.device, self._model.compute_type, self._model.load_seconds)
        return self._model

    def recognize(self, path: Path, mode: str, progress: Callable[[float, str], None]) -> tuple[list[Cue], float, bool]:
        self.control.check()
        cache = self._cache(path)
        if mode != "force":
            completed = cache.read("done")
            if completed is not None:
                duration, items = completed
                return clean_segments(items, self.patterns, audio_duration=duration, **self.quality), duration, True
            if mode == "reexport":
                raise RuntimeError("没有匹配当前音频、模型和识别参数的新版缓存，请先正常转录")

        self.control.check()
        model = self._load_model()
        self.control.check()
        current = self._cache(path)
        if current.signature != cache.signature and mode != "force":
            completed = current.read("done")
            if completed is not None:
                duration, items = completed
                return clean_segments(items, self.patterns, audio_duration=duration, **self.quality), duration, True
        cache = current
        estimate = probe_audio_duration(path, ffmpeg_path=self.audio["ffmpeg_path"])
        checkpoint = cache.read("part") if mode != "force" else None
        resume, initial = checkpoint or (0.0, [])
        if estimate and resume >= estimate - 1.0:
            resume, initial = 0.0, []
        if resume:
            self.logger.info("  ↳ 从 %s 断点继续，恢复 %d 条原始分段", format_short_time(resume), len(initial))
        if estimate and estimate > self.audio["chunk_seconds"] + 90:
            self.logger.info("  ↳ 音频总长 %s，流式分段转录，支持断点续传", format_short_time(estimate))

        started = self.control.active_time()
        snapshot = initial
        decoded_end = resume
        at_end = False

        def on_decoded(end: float) -> None:
            # Keep the last resumable boundary until we can commit a complete result.
            nonlocal at_end
            validate_decoded_duration(path, estimate, end)
            at_end = True

        def report(position: float, count: int) -> None:
            elapsed = max(0.01, self.control.active_time() - started)
            speed = max(0.01, (position - resume) / elapsed)
            fraction = min(0.999, position / estimate) if estimate else 0.0
            detail = format_short_time(position)
            if estimate:
                eta = max(0.0, estimate - position) / speed
                detail += f" / {format_short_time(estimate)} · {fraction:.1%} · 预计剩余 {format_short_time(eta)}"
            self.logger.info("  ↳ %s | 累计分段=%d | 速度=%.1fx 实时", detail, count, speed)
            progress(fraction, detail)

        def save_chunk(index, start, end, items):
            nonlocal snapshot, decoded_end
            snapshot, decoded_end = items, end
            if not at_end:
                try:
                    cache.save("part", end, items)
                except OSError as exc:
                    self.logger.warning("无法保存断点，本次继续识别。%s", exc)
                report(end, len(items))

        stream = iter_audio_chunks_16k_mono(
            path, start_sec=resume, on_decoded=on_decoded, check_control=self.control.check, **self.audio
        )
        try:
            cues, _, _ = model.transcribe_chunks(
                stream, **self.options, quality_cfg=self.quality, initial_raw_items=initial,
                on_progress=report, on_chunk_done=save_chunk, control=self.control,
            )
        finally:
            stream.close()
        if decoded_end <= resume:
            raise RuntimeError("未解码出新音频，无法确认转录完整性")
        validate_decoded_duration(path, estimate, decoded_end)
        self.control.check()
        try:
            cache.save("done", decoded_end, snapshot)
            cache.path("part").unlink(missing_ok=True)
        except OSError as exc:
            self.logger.warning("完成缓存写入或断点清理失败，仍将导出字幕。%s", exc)
        return cues, decoded_end, False
