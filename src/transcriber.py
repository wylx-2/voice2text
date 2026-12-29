"""Offline-capable faster-whisper wrapper for streaming audio and cached re-exports."""

import gc
import logging
import math
import os
import re
import site
import time
from collections import Counter
from difflib import SequenceMatcher
from functools import lru_cache
from pathlib import Path
from typing import Callable, Iterable, Optional, Sequence

import numpy as np

from .job_control import JobControl
from .quality import Cue, RawSegment, Word, clean_segments, confidence, raw_segment
from .refinement import check_loops, recover_whispers


TOOL_ROOT = Path(__file__).resolve().parent.parent
SAMPLE_RATE = 16_000
logger = logging.getLogger("voice2text")
_DLL_HANDLES = []


@lru_cache(maxsize=1)
def register_nvidia_dlls() -> list[str]:
    """Keep DLL directory handles open on Windows. Register each directory once."""
    if os.name != "nt":
        return []
    candidates = []
    for root in dict.fromkeys([*site.getsitepackages(), site.getusersitepackages()]):
        if not root:
            continue
        for sub in ("cublas", "cudnn", "cuda_nvrtc", "cuda_runtime"):
            directory = Path(root) / "nvidia" / sub / "bin"
            if directory.is_dir():
                candidates.append(str(directory))
                try:
                    _DLL_HANDLES.append(os.add_dll_directory(str(directory)))
                except OSError:
                    pass
    if candidates:
        os.environ["PATH"] = os.pathsep.join([*candidates, os.environ.get("PATH", "")])
    return candidates


def resolve_device(device: str, compute_type: str) -> tuple[str, str]:
    device, compute_type = device.lower(), compute_type.lower()
    if device not in ("auto", "cuda", "cpu"):
        raise ValueError(f"不支持的设备 {device}，请选择 auto / cuda / cpu")
    if device == "auto":
        register_nvidia_dlls()
        import ctranslate2

        try:
            types = ctranslate2.get_supported_compute_types("cuda") if ctranslate2.get_cuda_device_count() else set()
        except (RuntimeError, OSError):
            types = set()
        device = "cuda" if types else "cpu"
        if types and compute_type not in types and compute_type not in ("auto", "default"):
            compute_type = "int8" if "int8" in types else "float32"
    if device == "cpu" and compute_type in (
        "float16", "int8_float16", "bfloat16", "int8_bfloat16", "auto", "default",
    ):
        compute_type = "int8"
    return device, compute_type


def resolve_local_model_path(model_name: str) -> Optional[Path]:
    """Prefer explicit and bundled directories, including incomplete ones for diagnostics."""
    models = TOOL_ROOT / "models"
    candidates = [
        Path(model_name), TOOL_ROOT / model_name, models / model_name,
        models / f"faster-whisper-{model_name}",
    ]
    for path in candidates:
        if (path / "model.bin").is_file():
            return path
    return next((path for path in candidates if path.is_dir()), None)


def resolve_cached_model_path(model_name: str) -> Optional[Path]:
    """A cache miss is the only reason to consider a first-time download."""
    from faster_whisper.utils import download_model
    from huggingface_hub.utils import LocalEntryNotFoundError

    try:
        return Path(download_model(model_name, local_files_only=True))
    except LocalEntryNotFoundError:
        return None


def _model_path(name: str, prefer_local_cache: bool) -> Path:
    path = resolve_local_model_path(name)
    if path is None and prefer_local_cache:
        path = resolve_cached_model_path(name)
    if path is None:
        from faster_whisper.utils import download_model

        path = Path(download_model(name, local_files_only=False))

    # With no tokenizer.json faster-whisper may consult a different remote model,
    # even when local_files_only=True. Detect an incomplete model before loading.
    missing = [file for file in ("model.bin", "config.json", "tokenizer.json")
               if not (path / file).is_file() or (path / file).stat().st_size == 0]
    if missing:
        raise FileNotFoundError(f"本地模型 {path} 缺少有效文件 {', '.join(missing)}，请补全模型")
    return path


def _absolute_segment(seg, offset: float, limit: float) -> RawSegment:
    """Normalize model-local timestamps and scores before persisting a chunk."""
    def bounded(seconds):
        pos = offset + float(seconds)
        if not math.isfinite(pos):
            raise ValueError("模型输出的时间戳无效")
        return min(limit, max(offset, pos))

    def word(w):
        start = bounded(w.start)
        return Word(start, max(start, bounded(w.end)), w.word, getattr(w, "probability", None))

    start = bounded(seg.start)
    return raw_segment(RawSegment(
        start, max(start, bounded(seg.end)), seg.text,
        getattr(seg, "avg_logprob", None), getattr(seg, "no_speech_prob", None),
        tuple(word(w) for w in getattr(seg, "words", None) or ()),
    ))


def _silent_span(item: RawSegment, audio: np.ndarray, offset: float) -> bool:
    """Allow 150 ms around both edges for alignment error or a quiet onset."""
    if item.end - item.start < 0.4:
        return False
    left = round((item.start - offset - 0.15) * SAMPLE_RATE)
    right = round((item.end - offset + 0.15) * SAMPLE_RATE)
    return 0 <= left < right <= audio.size and not np.any(audio[left:right])


def _hint_budget(model, hotwords: str, initial_prompt: str | None) -> None:
    """Reject an oversized hint before Whisper silently truncates the prompt."""
    tokenizer = model.hf_tokenizer
    count = sum(len(tokenizer.encode(" " + text.strip(), add_special_tokens=False).ids)
                for text in (hotwords, initial_prompt) if text)
    if count > model.max_length // 2 - 1:
        raise ValueError("词表与初始提示合计过长，请精简后再试。")


def _compatible_retry(old: RawSegment, new: RawSegment, patterns: Sequence[str]) -> bool:
    """Extra safeguards for isolated re-decodes that include surrounding silence."""
    text = new.text.strip()
    if any(re.match(p, text) for p in patterns):
        return False
    left, right = (re.sub(r"[\W_]+", "", s.casefold()) for s in (old.text, text))
    if not right or re.search(r"(.{2,12}?)\1{3,}", right):
        return False
    # A confidently decoded but unrelated sentence is not a safe correction.
    return SequenceMatcher(None, left, right, autojunk=False).ratio() >= 0.5


class LocalWhisperTranscriber:
    def __init__(
        self,
        model_name: str = "large-v3-turbo",
        device: str = "auto",
        compute_type: str = "float16",
        prefer_local_cache: bool = True,
        hallucination_patterns: Optional[Sequence[str]] = None,
    ):
        os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
        os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
        self.dll_dirs = register_nvidia_dlls()
        self.model_name = model_name
        self.device, self.compute_type = resolve_device(device, compute_type)
        self.hallucination_patterns = tuple(hallucination_patterns or ())

        from faster_whisper import WhisperModel

        t0 = time.monotonic()
        self.resolved_source = str(_model_path(model_name, prefer_local_cache))

        def load():
            return WhisperModel(
                self.resolved_source, device=self.device,
                compute_type=self.compute_type, local_files_only=True,
            )

        try:
            self.model = load()
        except (RuntimeError, OSError) as exc:
            cuda_error = any(key in str(exc).lower() for key in ("cuda", "cublas", "cudnn"))
            if device.lower() != "auto" or self.device != "cuda" or not cuda_error:
                raise
            logger.warning("CUDA 初始化失败，切换到 CPU int8：%s", exc)
            self.device, self.compute_type = "cpu", "int8"
            self.model = load()
        self.load_seconds = time.monotonic() - t0

    def _clean_raw_items(self, raw_items: Sequence, **quality_cfg) -> list[Cue]:
        return clean_segments(raw_items, self.hallucination_patterns, **quality_cfg)

    def _retry_uncertain(
        self, segments: list[RawSegment], audio: np.ndarray, offset: float,
        language: Optional[str], kwargs: dict, threshold: float, control: JobControl,
        stable_decode: bool = False,
    ) -> tuple[int, int]:
        """Bound the cost of local retries, without sampling or carrying earlier text."""
        attempts = accepted = 0
        uncertain = []
        for i, seg in enumerate(segments):
            score = confidence(seg)
            minimum = 0.25 if stable_decode else 0.5
            if not seg.refinement and score is not None and score < threshold and minimum <= seg.end - seg.start <= 20:
                uncertain.append((score, i))
        retry_kwargs = dict(
            kwargs, language=language or kwargs["language"],
            beam_size=max(8, kwargs["beam_size"] + 2), temperature=0.0,
            condition_on_previous_text=False, vad_filter=False, vad_parameters=None,
        )
        for old_score, idx in sorted(uncertain)[:6 if stable_decode else 3]:
            control.check()
            old = segments[idx]
            left, right = old.start, old.end
            if stable_decode:
                # Word alignment can trim the onset of whispered syllables. Never
                # intentionally include the previous/next transcribed utterance.
                if idx == 0 or segments[idx-1].end < left:
                    left = max(left - 0.5, segments[idx-1].end if idx else offset)
                if idx + 1 == len(segments) or segments[idx+1].start > right:
                    right = min(right + 0.5, segments[idx+1].start if idx+1 < len(segments)
                                else offset + len(audio) / SAMPLE_RATE)
            start = max(0, round((left - offset) * SAMPLE_RATE))
            stop = min(len(audio), round((right - offset) * SAMPLE_RATE))
            clip = audio[start:stop]
            if not np.any(clip):
                continue
            try:
                attempts += 1
                retry, _ = self.model.transcribe(clip, **retry_kwargs)
                control.check()
                alternatives = list(retry)
            except RuntimeError as exc:
                logger.warning("低置信度复识失败，保留初次结果：%s", exc)
                break
            # Keep the first pass if the retry spans other words, loses too much
            # coverage, or produces only a high-confidence fragment.
            if len(alternatives) != 1:
                continue
            new = _absolute_segment(alternatives[0], offset + start / SAMPLE_RATE, offset + stop / SAMPLE_RATE)
            new_score = confidence(new)
            overlap = min(new.end, old.end) - max(new.start, old.start)
            if (
                new_score is not None and new_score > old_score + 0.05
                and (new.no_speech_prob or 0.0) < 0.6
                and overlap >= 0.65 * (old.end - old.start)
                and 0.6 * len(old.text.strip()) <= len(new.text.strip()) <= 2 * len(old.text.strip()) + 2
                and new.text.strip()
                and (not stable_decode or _compatible_retry(old, new, self.hallucination_patterns))
            ):
                segments[idx] = new
                accepted += 1
        return attempts, accepted

    def transcribe(
        self,
        audio_16k: np.ndarray,
        language: str = "ja",
        beam_size: int = 5,
        vad_filter: bool = False,
        condition_on_previous_text: bool = False,
        no_speech_threshold: float = 0.5,
        compression_ratio_threshold: float = 2.0,
        log_prob_threshold: float = -0.8,
        word_timestamps: bool = True,
        hallucination_silence_threshold: Optional[float] = 2.0,
        **options,
    ) -> tuple[list[Cue], int, float]:
        return self.transcribe_chunks(
            [(0.0, len(audio_16k) / SAMPLE_RATE, audio_16k)],
            language, beam_size, vad_filter, condition_on_previous_text, no_speech_threshold,
            compression_ratio_threshold, log_prob_threshold, word_timestamps,
            hallucination_silence_threshold, **options,
        )

    def transcribe_chunks(
        self,
        chunk_iter: Iterable[tuple[float, float, np.ndarray]],
        language: str = "ja",
        beam_size: int = 5,
        vad_filter: bool = False,
        condition_on_previous_text: bool = False,
        no_speech_threshold: float = 0.5,
        compression_ratio_threshold: float = 2.0,
        log_prob_threshold: float = -0.8,
        word_timestamps: bool = True,
        hallucination_silence_threshold: Optional[float] = 2.0,
        initial_raw_items: Optional[Sequence] = None,
        on_progress: Optional[Callable[[float, int], None]] = None,
        on_chunk_done: Optional[Callable[[int, float, float, list[RawSegment]], None]] = None,
        *,
        vad_parameters: Optional[dict] = None,
        initial_prompt: Optional[str] = None,
        retry_low_confidence: bool = False,
        stable_decode: bool = False,
        whisper_gaps: bool = False,
        gap_normalization: tuple[float, float] | None = (0.25, 316.0),
        hotwords: Optional[str] = None,
        quality_cfg: Optional[dict] = None,
        control: Optional[JobControl] = None,
    ) -> tuple[list[Cue], int, float]:
        """Return cleaned cues, raw segment count and the actual decoded end time."""
        control = control or JobControl()
        control.check()
        quality_cfg = quality_cfg or {}
        kwargs = dict(
            language=None if not language or language.lower() == "auto" else language,
            beam_size=beam_size,
            vad_filter=vad_filter,
            vad_parameters=vad_parameters if vad_filter else None,
            condition_on_previous_text=condition_on_previous_text,
            no_speech_threshold=no_speech_threshold,
            compression_ratio_threshold=compression_ratio_threshold,
            log_prob_threshold=log_prob_threshold,
            word_timestamps=word_timestamps,
            initial_prompt=initial_prompt or None,
            hallucination_silence_threshold=hallucination_silence_threshold if word_timestamps else None,
        )
        if stable_decode:
            # Temperature zero alone can cause loops over long stretches of noise.
            kwargs.update(temperature=0.0, no_repeat_ngram_size=8)
        if hotwords:
            _hint_budget(self.model, hotwords, initial_prompt)
            kwargs["hotwords"] = hotwords
        temperatures = Counter()
        attempts = accepted = 0

        raw_items = [raw_segment(row) for row in (initial_raw_items or ())]
        decoded_end = 0.0
        last_progress_wall = control.active_time()
        for chunk_idx, (start, end, chunk) in enumerate(chunk_iter, start=1):
            control.check()
            if not chunk.size:
                continue

            # Detect literal digital silence only, never discard quiet ASMR by amplitude.
            # Even a silent chunk must advance checkpoints and the real decoded duration.
            if np.any(chunk):
                seg_iter, info = self.model.transcribe(chunk, **kwargs)
                control.check()
                current = []
                for seg in seg_iter:
                    control.check()
                    if getattr(seg, "temperature", None) is not None:
                        temperatures[float(seg.temperature)] += 1
                    item = _absolute_segment(seg, start, end)
                    if item.start >= end or _silent_span(item, chunk, start):
                        continue
                    current.append(item)
                    now = control.active_time()
                    if on_progress is not None and now - last_progress_wall >= 15:
                        last_progress_wall = now
                        on_progress(item.end, len(raw_items) + len(current))
                if retry_low_confidence:
                    language_hint = getattr(info, "language", None)
                    if stable_decode:
                        def decode_gap(left, right):
                            a = max(0, round((left - start) * SAMPLE_RATE))
                            b = min(len(chunk), round((right - start) * SAMPLE_RATE))
                            if b <= a or not np.any(chunk[a:b]):
                                return
                            opts = dict(kwargs, language=language_hint or kwargs["language"],
                                        vad_filter=False, vad_parameters=None, condition_on_previous_text=False)
                            clip = chunk[a:b]
                            if whisper_gaps and gap_normalization is not None:
                                from .audio_loader import normalize_asmr_loudness
                                # The normalizer works in place. Leave the full chunk
                                # unmodified for adjacent detections and future retries.
                                clip = normalize_asmr_loudness(clip.copy(), *gap_normalization)
                            alternatives, _ = self.model.transcribe(clip, **opts)
                            for alt in alternatives:
                                control.check()
                                yield _absolute_segment(alt, start + a / SAMPLE_RATE, start + b / SAMPLE_RATE)

                        current = check_loops(current, chunk, start, decode_gap, self.hallucination_patterns, control)
                        if whisper_gaps:
                            current = recover_whispers(current, chunk, start, decode_gap,
                                                       self.hallucination_patterns, control)
                    tried, changed = self._retry_uncertain(
                        current, chunk, start, language_hint, kwargs,
                        quality_cfg.get("confidence_threshold", 0.6), control, stable_decode,
                    )
                    attempts += tried
                    accepted += changed
                raw_items.extend(current)
                del current, seg_iter, info
                gc.collect()
            decoded_end = end
            del chunk
            if on_chunk_done is not None:
                last_progress_wall = control.active_time()
                on_chunk_done(chunk_idx, start, end, raw_items)
            control.check()

        if temperatures or attempts:
            logger.info("  ↳ 首轮温度分布 %s | 局部复识 %d 段，采纳 %d 段",
                        dict(sorted(temperatures.items())), attempts, accepted)
        cleaned = self._clean_raw_items(raw_items, audio_duration=decoded_end or None, **quality_cfg)
        return cleaned, len(raw_items), decoded_end
