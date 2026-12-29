"""Conservative subtitle checks. All findings are for listening, never deletions."""

import math
import re
import unicodedata
from contextlib import closing
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Iterable, Sequence

from .audio_loader import SAMPLE_RATE, iter_audio_chunks_16k_mono
from .quality import Cue
from .settings import AUDIO_DEFAULTS


@dataclass(frozen=True)
class Finding:
    start: float
    end: float
    kind: str
    reason: str
    index: int | None = None


_LABELS = {
    "boilerplate": "疑似片尾套话",
    "fast": "字幕过快",
    "repeat": "可疑重复",
    "gap": "长无字幕区间",
    "possible_miss": "疑似漏识别",
}
_OUTRO = re.compile(
    r"(?:最後まで)?(?:ご?視聴|ご?清聴|ご覧)(?:して)?(?:いただき|頂き|くださり)?"
    r"(?:どうも)?ありがとう(?:ございました|ございます)?"
    r"|(?:高評価(?:と|や)?)?チャンネル登録(?:を|も)?(?:よろしく)?お願いします"
    r"|thanks?forwatching"
)
_CJK = re.compile(r"[\u3040-\u30ff\u3400-\u9fff\uac00-\ud7af]")
_THANKS = ("ありがとうございました", "ありがとうございます")


def speech_spans(path: Path, audio: dict, check: Callable[[], None] | None = None) -> list[tuple[float, float]]:
    """Optional second pass using the bundled offline Silero detector, not ASR."""
    if check:
        check()
    from faster_whisper.vad import VadOptions, get_speech_timestamps

    # Keep the scan bounded even if the user set a long ASR chunk duration.
    options = {k: audio.get(k, v) for k, v in AUDIO_DEFAULTS.items()}
    options["chunk_seconds"] = 120.0
    vad = VadOptions(threshold=0.75, min_speech_duration_ms=500, min_silence_duration_ms=200, speech_pad_ms=0)
    spans = []
    with closing(iter_audio_chunks_16k_mono(path, check_control=check, **options)) as stream:
        for start, end, samples in stream:
            if check:
                check()
            for span in get_speech_timestamps(samples, vad):
                spans.append((start + span["start"] / SAMPLE_RATE, min(end, start + span["end"] / SAMPLE_RATE)))
    if check:
        check()
    return spans


def _cue_findings(cues: Sequence[Cue]):
    previous = ""
    count = 0
    for i, cue in enumerate(cues, 1):
        text = "".join(c for c in unicodedata.normalize("NFKC", cue.text).casefold() if c.isalnum())
        elapsed = round(cue.end - cue.start, 6)
        speed = len(text) / elapsed if elapsed > 0 else 0
        fast = len(text) >= 4 and speed >= (10 if _CJK.search(text) else 22)
        speed_note = f"{len(text)} 字仅显示 {elapsed:.2f} 秒，每秒 {speed:.1f} 字。"
        # A normal thank-you is common in dialogue. Require a second signal.
        uncertain = cue.confidence is not None and cue.confidence < 0.6 and elapsed < 1.5
        if (_OUTRO.fullmatch(text) or (text in _THANKS and (fast or uncertain))
                or (text.endswith(_THANKS) and "时间戳异常" in cue.review_reason)):
            note = "用语类似视频片尾，请核对原声。"
            yield Finding(cue.start, cue.end, "boilerplate", note + (speed_note if fast else ""), i)
        elif fast:
            yield Finding(cue.start, cue.end, "fast", speed_note, i)
        count = count + 1 if text == previous and i > 1 and cue.start - cues[i - 2].end <= 2 else 1
        previous = text
        short_loop = (len(text) >= 8 and cue.confidence is not None and cue.confidence < .6
                      and re.fullmatch(r"(.{1,3}?)\1{3,}.{0,2}", text))
        if short_loop:
            yield Finding(cue.start, cue.end, "repeat", "低置信度音节密集重复，请核对耳语或环境声。", i)
        elif len(text) >= 4 and len(set(text)) >= 3 and (count == 3 or re.fullmatch(r"(.{4,32}?)\1{2,}", text)):
            yield Finding(cue.start, cue.end, "repeat", "同一短语连续出现至少三次，请确认是否为原声重复。", i)


def analyze(cues: Sequence[Cue], duration: float,
            speech_spans: Iterable[tuple[float, float]] | None = None) -> list[Finding]:
    """Inspect chronological cues and optional VAD spans. Gaps alone are not evidence of speech."""
    if not math.isfinite(duration) or duration < 0:
        raise ValueError("音频时长无效")
    findings = list(_cue_findings(cues))
    spans = sorted(speech_spans) if speech_spans is not None else []
    pos = 0
    for i in range(len(cues) + 1):
        left = cues[i - 1].end if i else 0.0
        right = cues[i].start if i < len(cues) else duration
        # Ignore the edges of adjacent captions to tolerate loose alignment.
        start = left + (0.6 if i else 0)
        end = right - (0.6 if i < len(cues) else 0)
        while pos < len(spans) and spans[pos][1] <= start:
            pos += 1
        # Report the strongest continuous span per gap rather than flooding
        # the listener with fragmented VAD detections from one sound effect.
        candidate = None
        j = pos
        while j < len(spans) and spans[j][0] < end:
            a, b = max(start, spans[j][0]), min(end, spans[j][1])
            if b - a >= 1.2 - 1e-9 and (candidate is None or b - a > candidate[1] - candidate[0]):
                candidate = a, b
            j += 1
        if candidate:
            a, b = candidate
            findings.append(Finding(a, b, "possible_miss", f"此处无字幕，语音检测发现约 {b - a:.1f} 秒疑似人声。"))
        elif right - left >= 90:
            findings.append(Finding(left, right, "gap", f"连续 {right - left:.1f} 秒无字幕，可能是停顿或环境音。"))
    return sorted(findings, key=lambda f: f.start)


def render_diagnostics(findings: Sequence[Finding], title: str) -> str:
    """Return timestamped listening prompts without duplicating transcript text."""
    from .writers import format_srt_time

    lines = [f"# {title} · 转录检查", "", "以下提示供回听，字幕原文和时间轴保持不变。", ""]
    for f in findings:
        location = f"第 {f.index} 条 · " if f.index is not None else ""
        lines.extend([f"{location}{_LABELS[f.kind]}   {format_srt_time(f.start)} --> {format_srt_time(f.end)}",
                      f.reason, ""])
    if not findings:
        lines.append("本次检查未发现可疑区间。")
    return "\n".join(lines) + "\n"
