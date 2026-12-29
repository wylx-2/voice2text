"""Reusable subtitle cleanup. These functions also run when exporting cached audio."""

import math
import re
from dataclasses import dataclass
from typing import Iterable, NamedTuple, Optional, Sequence


class Word(NamedTuple):
    start: float
    end: float
    word: str
    probability: Optional[float] = None


class RawSegment(NamedTuple):
    start: float
    end: float
    text: str
    avg_logprob: Optional[float] = None
    no_speech_prob: Optional[float] = None
    words: tuple[Word, ...] = ()
    refinement: str = ""


@dataclass
class Cue:
    start: float
    end: float
    text: str
    confidence: Optional[float] = None
    review_reason: str = ""


def _score(value, *, log=False) -> Optional[float]:
    if value is None:
        return None
    value = float(value)
    if not math.isfinite(value) or (not log and not 0 <= value <= 1):
        return None
    return value


def _interval(start, end, text) -> tuple[float, float, str]:
    start, end = float(start), float(end)
    if not (math.isfinite(start) and math.isfinite(end) and isinstance(text, str)):
        raise ValueError("分段时间或文本无效")
    return start, end, text


def raw_segment(item) -> RawSegment:
    """Restore both the compact JSON representation and legacy (start, end, text)."""
    if not isinstance(item, (list, tuple)) or len(item) not in (3, 6, 7):
        raise ValueError("转录分段格式无效")
    seg = RawSegment(*item)
    if seg.refinement not in ("", "noise_repeat", "recovered"):
        raise ValueError("未知的复核标记")
    if not isinstance(seg.words, (list, tuple)):
        raise ValueError("词时间戳列表无效")
    words = []
    for value in seg.words:
        if not isinstance(value, (list, tuple)) or len(value) not in (3, 4):
            raise ValueError("词时间戳格式无效")
        w = Word(*value)
        words.append(Word(*_interval(w.start, w.end, w.word), _score(w.probability)))
    return RawSegment(
        *_interval(seg.start, seg.end, seg.text),
        _score(seg.avg_logprob, log=True), _score(seg.no_speech_prob), tuple(words), seg.refinement
    )


def confidence(seg: RawSegment) -> Optional[float]:
    """Mean token-group probability, falling back to the segment log score."""
    probs = [w.probability for w in seg.words if w.probability is not None]
    if probs:
        return sum(probs) / len(probs)
    if seg.avg_logprob is not None:
        return math.exp(min(0.0, seg.avg_logprob))
    return None


_SENTENCE_END = re.compile(r"""[。！？!?…\.]+["'”’」』）)\]]*$""")
_CLOSING = re.compile(r"""^[。！？!?….,，、；;：:"'”’」』）)\]]+$""")
_LATIN_END = re.compile(r"[A-Za-z0-9,;:.!?]$")
_LATIN_START = re.compile(r"^[A-Za-z0-9]")
_ABBREVIATION = re.compile(r"(?:Mr|Mrs|Ms|Dr|Prof|e\.g|i\.e)\.", re.IGNORECASE)
_MIN_DISPLAY_SEC = 0.3


def _sentence_end(text: str) -> bool:
    return bool(_SENTENCE_END.search(text) and not _ABBREVIATION.fullmatch(text.split()[-1]))


def _split(seg: RawSegment, max_chars: int, max_duration: float, pause_sec: float):
    """Cut only at real word boundaries. Missing or partial word data must not lose text."""
    words = seg.words
    if (
        not words
        or "".join(w.word for w in words).strip() != seg.text.strip()
        or any(a.start > b.start for a, b in zip(words, words[1:]))
        or any(w.start < seg.start - 0.1 or w.end > seg.end + 0.1 or w.end < w.start for w in words)
        or words[-1].end <= words[0].start
    ):
        yield seg
        return

    def piece(left: int, right: int):
        group = words[left:right]
        return seg._replace(
            start=group[0].start, end=max(w.end for w in group),
            text="".join(w.word for w in group), words=group,
        )

    first = 0
    size = len(words[0].word.lstrip())
    for idx in range(1, len(words)):
        prev, word = words[idx - 1], words[idx]
        over_limit = (
            size + len(word.word) > max_chars
            or word.end - words[first].start > max_duration
        )
        sentence_end = _sentence_end(prev.word.rstrip())
        if (
            (sentence_end or (pause_sec > 0 and word.start - prev.end >= pause_sec) or over_limit)
            and word.start > words[first].start
            and not _CLOSING.fullmatch(word.word.strip())
        ):
            yield piece(first, idx)
            first = idx
            size = len(word.word.lstrip())
        else:
            size += len(word.word)
    yield piece(first, len(words))


def _cue(seg: RawSegment, threshold: float) -> Cue:
    score = confidence(seg)
    reasons = []
    if score is not None and score < threshold:
        reasons.append("识别置信度低")
    if seg.no_speech_prob is not None and seg.no_speech_prob >= 0.6:
        reasons.append("无语音概率高")
    if seg.end <= seg.start:
        reasons.append("时间戳异常")
    if seg.refinement == "recovered":
        reasons.append("间隙补识")
    elif seg.refinement == "noise_repeat":
        reasons.append("疑似环境音重复")
    start = max(0.0, seg.start)
    return Cue(start, max(start + 0.01, seg.end), seg.text.strip(), score, "、".join(reasons))


def _join_cues(prev: Cue, cue: Cue, end: float, max_chars: Optional[int] = None) -> bool:
    space = " " if _LATIN_END.search(prev.text) and _LATIN_START.match(cue.text) else ""
    text = prev.text + space + cue.text
    if max_chars is not None and len(text) > max_chars:
        return False
    prev.text = text
    prev.end = end
    scores = [n for n in (prev.confidence, cue.confidence) if n is not None]
    prev.confidence = min(scores, default=None)
    reasons = [reason for c in (prev, cue) for reason in c.review_reason.split("、") if reason]
    prev.review_reason = "、".join(dict.fromkeys(reasons))
    return True


def _merge_fragment(prev: Cue, cue: Cue, max_chars: int, max_duration: float, pause_sec: float,
                    *, untimed_tail: bool = False) -> bool:
    # A zero-length word group at the parent boundary has no independent
    # timing. Keep it with the preceding piece and retain both review scores.
    end = cue.start if untimed_tail else cue.end
    if end - prev.start > max_duration:
        return False
    if not untimed_tail and (
        prev.text == cue.text
        or _sentence_end(prev.text)
        or not 0 <= cue.start - prev.end < min(pause_sec or 0.2, 0.2)
        or not any(c.end - c.start < 0.6 and len(c.text) <= 8 for c in (prev, cue))
    ):
        return False
    return _join_cues(prev, cue, max(prev.end, end), max_chars)


def _pad_short_cues(cues: list[Cue], max_duration: float, audio_duration: Optional[float]) -> None:
    """Use free time after a cue first, preserving speech onset whenever possible."""
    target = min(_MIN_DISPLAY_SEC, max_duration)
    # At EOF preserve the last words even if the remaining audio cannot
    # accommodate a distinct LRC timestamp (one centisecond).
    while audio_duration is not None and len(cues) > 1 and audio_duration - cues[-2].end < 0.01 - 1e-9:
        tail = cues.pop()
        tail.review_reason = "、".join(filter(None, (tail.review_reason, "显示时长过短")))
        _join_cues(cues[-1], tail, audio_duration)
    for i, cue in enumerate(cues):
        if cue.end - cue.start >= target - 1e-9:
            continue
        left = cues[i - 1].end if i else 0.0
        right = cues[i + 1].start if i + 1 < len(cues) else audio_duration
        if right is None or cue.start + target <= right:
            cue.end = cue.start + target
        elif right > left:
            cue.end = right
            cue.start = max(left, right - target)
        if cue.end - cue.start < target - 1e-9:
            cue.review_reason = "、".join(filter(None, (cue.review_reason, "显示时长过短")))


def clean_segments(
    raw_items: Iterable, hallucination_patterns: Sequence[str] = (), *,
    smart_split: bool = True, max_chars: int = 42, max_duration: float = 7.0,
    pause_sec: float = 0.65, repeat_window_sec: float = 2.0, confidence_threshold: float = 0.6,
    audio_duration: Optional[float] = None, keep_noise_repeats: bool = False,
) -> list[Cue]:
    """Produce non-overlapping cues, without mutating the raw inference cache."""
    if not (max_chars > 0 and max_duration > 0 and pause_sec >= 0 and repeat_window_sec >= 0):
        raise ValueError("断句参数无效，请检查字符数、时长、停顿和重复窗口")
    if not 0 <= confidence_threshold <= 1:
        raise ValueError("置信度阈值必须在 0 至 1 之间")
    patterns = [re.compile(p) for p in (hallucination_patterns or ())]
    cleaned: list[Cue] = []
    last_text, last_end, repeats = None, 0.0, 0
    for item in raw_items:
        seg = raw_segment(item)
        if seg.refinement == "noise_repeat" and not keep_noise_repeats:
            continue
        text = seg.text.strip()
        if not text or any(p.match(text) for p in patterns):
            continue

        nearby = repeat_window_sec > 0 and seg.start - last_end <= repeat_window_sec
        repeats = repeats + 1 if text == last_text and nearby else 1
        last_text, last_end = text, seg.end
        if repeats >= 3:
            # Spoken repetitions are common in dialogue. Preserve strong evidence
            # for those words and surface them in the optional review list.
            score = confidence(seg)
            if score is None or score < confidence_threshold or (seg.no_speech_prob or 0) >= 0.6:
                continue

        pieces = _split(seg, max_chars, max_duration, pause_sec) if smart_split else (seg,)
        has_previous_piece = False
        for part in pieces:
            cue = _cue(part, confidence_threshold)
            if not cue.text or any(p.match(cue.text) for p in patterns):
                continue
            if repeats >= 3:
                cue.review_reason = "、".join(filter(None, (cue.review_reason, "连续重复")))
            untimed_tail = has_previous_piece and part.end <= part.start
            has_previous_piece = True
            if cleaned:
                prev = cleaned[-1]
                if smart_split and _merge_fragment(prev, cue, max_chars, max_duration, pause_sec,
                                                   untimed_tail=untimed_tail):
                    continue
                if cue.start < prev.end:
                    boundary = cue.start
                    if boundary < prev.start + 0.01:
                        boundary = max(prev.start + 0.01, (prev.start + min(prev.end, cue.end)) / 2)
                    prev.end = cue.start = boundary
                    cue.end = max(boundary + 0.01, cue.end)
            cleaned.append(cue)
    if smart_split:
        _pad_short_cues(cleaned, max_duration, audio_duration)
    return cleaned
