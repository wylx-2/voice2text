"""Recheck dense transcription loops against the audio before hiding anything."""

import logging
import re
from itertools import groupby

from .audio_loader import SAMPLE_RATE
from .quality import RawSegment, confidence

logger = logging.getLogger("voice2text")


def _root(text):
    text = "".join(ch for ch in text.casefold() if ch.isalnum())
    for size in range(1, min(6, len(text)) + 1):
        if text[:size] * (len(text) // size) == text:
            return text[:size]
    return ""


def _loops(segments):
    """Ordinary short answers and distant repetitions must not trigger a scan."""
    for i, seg in enumerate(segments):
        # One decoder segment can itself contain an entire loop. Require low
        # scores from both the decoder and the word alignment before checking.
        text = "".join(ch for ch in seg.text if ch.isalnum())
        if (len(text) >= 8 and seg.avg_logprob is not None and seg.avg_logprob < -.8
                and confidence(seg) is not None and confidence(seg) < .6
                and re.fullmatch(r"(.{1,3}?)\1{3,}.{0,2}", text)):
            yield i, i
    for unit, group in groupby(enumerate(segments), key=lambda pair: _root(pair[1].text)):
        if not unit:
            continue
        first = previous = None
        for i, seg in group:
            if first is None or seg.start - segments[previous].end > 2:
                if first is not None and previous - first >= 4:
                    yield first, previous
                first = i
            previous = i
        if previous - first >= 4:
            yield first, previous


def _voices(samples):
    from faster_whisper.vad import VadOptions, get_speech_timestamps

    # A low threshold deliberately favors retaining soft speech.
    opts = VadOptions(threshold=0.2, min_speech_duration_ms=120,
                      min_silence_duration_ms=300, speech_pad_ms=180)
    return get_speech_timestamps(samples, opts)


def _weak_clusters(samples):
    """Look for a series of short, faint bursts in a long uncaptioned interval."""
    from faster_whisper.vad import VadOptions, get_speech_timestamps

    opts = VadOptions(threshold=.1, min_speech_duration_ms=150, min_silence_duration_ms=210, speech_pad_ms=0)
    group = []
    for item in get_speech_timestamps(samples, opts):
        a, b = item["start"] / SAMPLE_RATE, item["end"] / SAMPLE_RATE
        if group and a - group[-1][1] > 2.6:
            group.clear()
        if b - a >= 1.25:
            group.clear()
            continue
        group.append((a, b))
        if len(group) >= 3 and sum(y - x for x, y in group) >= 1.05:
            yield group
            group = []


def recover_whispers(segments, samples, offset, decode, patterns, control):
    """Re-decode short speech clusters. Require separate, aligned ASR evidence."""
    added = []
    end = offset + len(samples) / SAMPLE_RATE
    edges = [offset] + [s.end for s in segments]
    starts = [s.start for s in segments] + [end]
    for left, right in zip(edges, starts):
        if right - left < 8:
            continue
        control.check()
        a = round((left + .5 - offset) * SAMPLE_RATE)
        b = round((right - .5 - offset) * SAMPLE_RATE)
        origin = offset + a / SAMPLE_RATE
        for group in _weak_clusters(samples[a:b]):
            control.check()
            spans = [(origin + x, origin + y) for x, y in group]
            candidates = list(decode(spans[0][0] - .45, spans[-1][1] + .45))
            if len(candidates) != len(spans):
                continue
            if not all(
                min(s.end, y) - max(s.start, x) >= .1
                and (confidence(s) or 0) >= .45 and (s.no_speech_prob or 0) < .6
                and s.text.strip() and not any(re.match(p, s.text.strip()) for p in patterns)
                for s, (x, y) in zip(candidates, spans)
            ):
                continue
            if sum(confidence(s) for s in candidates) / len(candidates) >= .7:
                added.extend(s._replace(refinement="recovered") for s in candidates)
    if added:
        logger.info("  ↳ 轻声区域补识 %d 段，已标为待校对", len(added))
        return sorted(segments + added, key=lambda s: s.start)
    return segments


def check_loops(segments: list[RawSegment], samples, offset: float, decode, patterns, control):
    """Return a new list. Cached noise candidates remain recoverable on re-export."""
    changes = {}
    additions = []
    for first, last in _loops(segments):
        control.check()
        start, end = segments[first].start, segments[last].end
        if end - start < 3 or first in changes:
            continue
        left = max(offset, start - 10, segments[first - 1].end if first else offset)
        right = min(offset + len(samples) / SAMPLE_RATE, end + 10)
        if last + 1 < len(segments):
            right = min(right, segments[last + 1].start)
        if left > start or right < end:
            continue
        a, b = round((left - offset) * SAMPLE_RATE), round((right - offset) * SAMPLE_RATE)
        voices = [(offset + (a + v["start"]) / SAMPLE_RATE, offset + (a + v["end"]) / SAMPLE_RATE)
                  for v in _voices(samples[a:b])]
        if any(x < end and y > start for x, y in voices):
            continue
        logger.info("  ↳ %.2f–%.2f 秒密集重复且未检测到人声，保留 %d 段原始缓存供复核",
                    start, end, last - first + 1)
        for i in range(first, last + 1):
            changes[i] = segments[i]._replace(refinement="noise_repeat")
        # Rescue only a separate, sustained speech region in the adjacent gap.
        for x, y in voices:
            if y - x < 1.2 or x < left - .001 or y > right + .001:
                continue
            control.check()
            alternatives = decode(x, y)
            for item in alternatives:
                text = item.text.strip()
                if (not text or (confidence(item) or 0) < 0.5 or (item.no_speech_prob or 0) >= 0.6
                        or item.end - item.start < 0.35 or any(re.match(p, text) for p in patterns)
                        or re.search(r"(.{1,6}?)\1{4,}", text)):
                    continue
                additions.append(item._replace(refinement="recovered"))
    if not changes:
        return segments
    revised = [changes.get(i, s) for i, s in enumerate(segments)] + additions
    return sorted(revised, key=lambda s: s.start)
