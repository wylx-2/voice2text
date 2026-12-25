import os
import re
import site
import time
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional, Sequence, Tuple

import numpy as np


@dataclass
class Cue:
    start: float
    end: float
    text: str


def register_nvidia_dlls() -> List[str]:
    """Register pip-installed NVIDIA cuBLAS/cuDNN DLL folders on Windows."""
    candidates: List[str] = []
    search_roots = list(site.getsitepackages())
    user_sp = site.getusersitepackages()
    if user_sp and user_sp not in search_roots:
        search_roots.append(user_sp)

    for sp in search_roots:
        nvidia_dir = Path(sp) / "nvidia"
        if nvidia_dir.is_dir():
            for sub in ("cublas", "cudnn", "cuda_nvrtc", "cuda_runtime"):
                bin_dir = nvidia_dir / sub / "bin"
                if bin_dir.is_dir():
                    candidates.append(str(bin_dir))

    if candidates:
        os.environ["PATH"] = os.pathsep.join(candidates) + os.pathsep + os.environ.get("PATH", "")
        if hasattr(os, "add_dll_directory"):
            for d in candidates:
                try:
                    os.add_dll_directory(d)
                except OSError:
                    pass
    return candidates


TOOL_ROOT = Path(__file__).resolve().parent.parent


def resolve_local_model_path(model_name: str) -> Optional[Path]:
    """Check if a bundled portable model exists inside TOOL_ROOT/models/ or as a direct path."""
    direct = Path(model_name)
    if direct.is_dir() and (direct / "model.bin").is_file():
        return direct

    rel = TOOL_ROOT / model_name
    if rel.is_dir() and (rel / "model.bin").is_file():
        return rel

    models_dir = TOOL_ROOT / "models"
    for candidate in (
        models_dir / model_name,
        models_dir / f"faster-whisper-{model_name}",
    ):
        if candidate.is_dir() and (candidate / "model.bin").is_file():
            return candidate
    return None


class LocalWhisperTranscriber:
    """Offline-capable faster-whisper wrapper tuned for Japanese audio dramas / ASMR."""

    def __init__(
        self,
        model_name: str = "large-v3-turbo",
        device: str = "cuda",
        compute_type: str = "float16",
        prefer_local_cache: bool = True,
        hallucination_patterns: Optional[Sequence[str]] = None,
    ):
        os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
        os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")

        self.dll_dirs = register_nvidia_dlls()
        self.model_name = model_name
        self.device = device
        # 跨电脑迁移容错：若目标电脑切换为 CPU 模式，自动将 GPU 专用的 float16 降级为 CPU 高效支持的 int8
        if str(device).lower() == "cpu" and compute_type in ("float16", "int8_float16", "bfloat16"):
            compute_type = "int8"
        self.compute_type = compute_type
        self.hallucination_res = [re.compile(p) for p in (hallucination_patterns or [])]

        from faster_whisper import WhisperModel

        t0 = time.time()
        bundled_path = resolve_local_model_path(model_name)
        if bundled_path is not None:
            self.resolved_source = str(bundled_path)
            self.model = WhisperModel(
                str(bundled_path),
                device=device,
                compute_type=compute_type,
                local_files_only=True,
            )
        elif prefer_local_cache:
            try:
                self.resolved_source = f"hf-cache:{model_name}"
                self.model = WhisperModel(
                    model_name,
                    device=device,
                    compute_type=compute_type,
                    local_files_only=True,
                )
            except Exception:
                # Model not yet cached locally; download once then cache for offline reuse
                self.resolved_source = f"hf-download:{model_name}"
                self.model = WhisperModel(
                    model_name,
                    device=device,
                    compute_type=compute_type,
                    local_files_only=False,
                )
        else:
            self.resolved_source = f"hf:{model_name}"
            self.model = WhisperModel(
                model_name,
                device=device,
                compute_type=compute_type,
                local_files_only=False,
            )
        self.load_seconds = time.time() - t0

    def _is_hallucination(self, text: str) -> bool:
        t = text.strip()
        if not t:
            return True
        for pat in self.hallucination_res:
            if pat.match(t):
                return True
        return False

    def _clean_segments(self, raw_segments) -> List[Cue]:
        cleaned: List[Cue] = []
        prev_text: Optional[str] = None
        repeat_count = 0

        for seg in raw_segments:
            text = seg.text.strip()
            if self._is_hallucination(text):
                continue
            if text == prev_text:
                repeat_count += 1
                if repeat_count >= 2:
                    continue
            else:
                prev_text = text
                repeat_count = 0

            start = max(0.0, float(seg.start))
            end = float(seg.end)
            if end <= start:
                end = start + 0.1
            cleaned.append(Cue(start=start, end=end, text=text))

        return cleaned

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
        hallucination_silence_threshold: float = 2.0,
    ) -> Tuple[List[Cue], int, float]:
        lang = None if (not language or language.lower() == "auto") else language
        kwargs = dict(
            language=lang,
            beam_size=beam_size,
            vad_filter=vad_filter,
            condition_on_previous_text=condition_on_previous_text,
            no_speech_threshold=no_speech_threshold,
            compression_ratio_threshold=compression_ratio_threshold,
            log_prob_threshold=log_prob_threshold,
            word_timestamps=word_timestamps,
        )
        if word_timestamps and hallucination_silence_threshold is not None:
            kwargs["hallucination_silence_threshold"] = hallucination_silence_threshold

        seg_iter, info = self.model.transcribe(audio_16k, **kwargs)
        raw_segments = list(seg_iter)
        cleaned = self._clean_segments(raw_segments)
        return cleaned, len(raw_segments), float(info.duration)
