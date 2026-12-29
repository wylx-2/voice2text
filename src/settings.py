"""Resolve named profiles once so the GUI, CLI and cache use identical settings."""

from copy import deepcopy
from math import isfinite

PRESETS = {
    "custom": "自定义（沿用配置）",
    "audiobook": "普通有声书",
    "drama": "广播剧",
    "asmr": "ASMR / 耳语",
    "asmr_plus": "ASMR 精听 / 复识",
    "accurate": "高精度（复识）",
}

# Each preset overrides only the listed options. Explicit command-line flags win.
_PROFILES = {
    "custom": {},
    "audiobook": {
        "transcription": {
            "vad_filter": True,
            "vad_parameters": {"min_silence_duration_ms": 750, "speech_pad_ms": 300},
            "word_timestamps": True,
        },
        "quality": {"pause_sec": 0.55},
    },
    "drama": {
        "transcription": {"vad_filter": False, "word_timestamps": True, "condition_on_previous_text": False},
        "quality": {"repeat_window_sec": 1.0, "pause_sec": 0.55},
    },
    "asmr": {
        "transcription": {
            "vad_filter": False, "no_speech_threshold": 0.75,
            "word_timestamps": True, "condition_on_previous_text": False,
        },
        "audio": {"normalize_loudness": True},
        "quality": {"pause_sec": 0.9, "repeat_window_sec": 0.75},
    },
    "accurate": {
        "transcription": {"beam_size": 8, "word_timestamps": True, "retry_low_confidence": True,
                          "stable_decode": True},
    },
}
_PROFILES["asmr_plus"] = deepcopy(_PROFILES["asmr"])
_PROFILES["asmr_plus"]["transcription"].update(_PROFILES["accurate"]["transcription"])
_PROFILES["asmr_plus"]["transcription"]["whisper_gaps"] = True

TRANSCRIPTION_DEFAULTS = {
    "language": "ja", "beam_size": 5, "vad_filter": False, "vad_parameters": None,
    "condition_on_previous_text": False, "no_speech_threshold": 0.5,
    "compression_ratio_threshold": 2.0, "log_prob_threshold": -0.8,
    "word_timestamps": True, "hallucination_silence_threshold": 2.0,
    "retry_low_confidence": False, "initial_prompt": None, "stable_decode": False,
}
QUALITY_DEFAULTS = {
    "smart_split": True, "max_chars": 42, "max_duration": 7.0, "pause_sec": 0.65,
    "repeat_window_sec": 2.0, "confidence_threshold": 0.6, "keep_noise_repeats": False,
}
AUDIO_DEFAULTS = {
    "normalize_loudness": True, "target_p99": 0.25, "max_gain": 316.0,
    "chunk_seconds": 600.0, "ffmpeg_path": "",
}
OUTPUT_DEFAULTS = {
    "write_lrc": True, "write_srt": True, "write_txt": False, "write_combined_txt": False,
    "write_review": False, "write_diagnostics": False, "skip_existing": True, "lrc_silence_clear_sec": 1.5,
}
EXTENSIONS = [".wav", ".flac", ".mp3", ".m4a", ".m4b", ".ogg", ".opus", ".aac", ".wma"]


def resolve_config(cfg: dict, preset: str | None = None) -> dict:
    name = preset or cfg.get("preset", "custom")
    if name not in _PROFILES:
        raise ValueError(f"未知识别预设 {name}")
    result = deepcopy(cfg)
    result["preset"] = name
    for section, defaults in (
        ("model", {"name": "large-v3-turbo", "device": "auto", "compute_type": "float16",
                   "prefer_local_cache": True}),
        ("audio", {"extensions": EXTENSIONS, **AUDIO_DEFAULTS}),
        ("transcription", TRANSCRIPTION_DEFAULTS),
        ("quality", QUALITY_DEFAULTS),
        ("output", OUTPUT_DEFAULTS),
    ):
        section_cfg = result.get(section, {})
        if not isinstance(section_cfg, dict):
            raise ValueError(f"{section} 应是 YAML 配置表")
        overrides = deepcopy(_PROFILES[name].get(section, {}))
        if section == "audio" and preset is None and "normalize_loudness" in section_cfg:
            # Honor an explicit checkbox saved from the GUI, including for ASMR.
            overrides.pop("normalize_loudness", None)
        if section == "transcription" and preset is None:
            for option in ("stable_decode", "retry_low_confidence"):
                if option in section_cfg:
                    overrides.pop(option, None)
        result[section] = {**defaults, **section_cfg, **overrides}
        for key, default in defaults.items():
            if isinstance(default, bool) and not isinstance(result[section][key], bool):
                raise ValueError(f"{section}.{key} 应填写 true 或 false")
    if not isinstance(result["transcription"]["beam_size"], int) or result["transcription"]["beam_size"] < 1:
        raise ValueError("beam_size 必须是正整数")
    if result["model"]["device"] not in ("cuda", "cpu", "auto"):
        raise ValueError("设备应为 auto、cuda 或 cpu")
    extensions = result["audio"]["extensions"]
    if not isinstance(extensions, list) or not extensions or not all(isinstance(e, str) for e in extensions):
        raise ValueError("audio.extensions 必须是非空的音频扩展名列表")
    if any(e.lower().lstrip(".") in ("lrc", "srt", "txt", "") for e in extensions):
        raise ValueError("音频扩展名不能与字幕或文本格式重合")
    quality = result["quality"]
    if not 0 <= quality["confidence_threshold"] <= 1:
        raise ValueError("confidence_threshold 应在 0 到 1 之间")
    if not isinstance(quality["max_chars"], int) or quality["max_chars"] < 1:
        raise ValueError("max_chars 必须是正整数")
    for key in ("pause_sec", "max_duration", "repeat_window_sec"):
        if not isfinite(quality[key]) or quality[key] < 0 or (key == "max_duration" and not quality[key]):
            raise ValueError(f"无效的分句设置 {key}")
    for key in ("target_p99", "max_gain", "chunk_seconds"):
        if not isfinite(result["audio"][key]) or result["audio"][key] <= 0:
            raise ValueError(f"无效的音频设置 {key}")
    return result
