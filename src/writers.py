from pathlib import Path
from typing import List, Sequence

from .quality import Cue
from .storage import write_atomic


def format_srt_time(seconds: float) -> str:
    if seconds < 0:
        seconds = 0.0
    ms = int(round(seconds * 1000))
    hrs, rem = divmod(ms, 3600_000)
    mins, rem = divmod(rem, 60_000)
    secs, ms = divmod(rem, 1000)
    return f"{hrs:02d}:{mins:02d}:{secs:02d},{ms:03d}"


def format_lrc_time(seconds: float) -> str:
    if seconds < 0:
        seconds = 0.0
    cs = int(round(seconds * 100))
    mins, rem = divmod(cs, 6000)
    secs, cs = divmod(rem, 100)
    return f"[{mins:02d}:{secs:02d}.{cs:02d}]"


def format_short_time(seconds: float) -> str:
    if seconds < 0:
        seconds = 0.0
    s = int(seconds)
    mins, secs = divmod(s, 60)
    hrs, mins = divmod(mins, 60)
    if hrs > 0:
        return f"{hrs:02d}:{mins:02d}:{secs:02d}"
    return f"{mins:02d}:{secs:02d}"


def write_lrc(
    cues: Sequence[Cue],
    path: Path,
    title: str,
    silence_clear_sec: float = 1.5,
    *,
    overwrite: bool = True,
) -> None:
    lines: List[str] = [f"[ti:{title}]", ""]
    if not cues:
        lines.append("[00:00.00]（無音声・環境音のみ）")
    else:
        for i, cue in enumerate(cues):
            lines.append(f"{format_lrc_time(cue.start)}{cue.text}")
            next_start = cues[i + 1].start if i + 1 < len(cues) else None
            if next_start is None or (next_start - cue.end) > silence_clear_sec:
                lines.append(format_lrc_time(cue.end))
    write_atomic(path, "\n".join(lines) + "\n", overwrite=overwrite)


def write_srt(cues: Sequence[Cue], path: Path, *, overwrite: bool = True) -> None:
    lines: List[str] = []
    for idx, cue in enumerate(cues, start=1):
        lines.append(str(idx))
        lines.append(f"{format_srt_time(cue.start)} --> {format_srt_time(cue.end)}")
        lines.append(cue.text)
        lines.append("")
    write_atomic(path, "\n".join(lines), overwrite=overwrite)


def render_txt(cues: Sequence[Cue], track_label: str) -> str:
    lines: List[str] = [f"# {track_label}", ""]
    if not cues:
        lines.append("（無音声・環境音のみ）")
    else:
        for cue in cues:
            lines.append(f"[{format_short_time(cue.start)} - {format_short_time(cue.end)}] {cue.text}")
    lines.append("")
    return "\n".join(lines)


def write_txt(cues: Sequence[Cue], path: Path, track_label: str, *, overwrite: bool = True) -> None:
    write_atomic(path, render_txt(cues, track_label), overwrite=overwrite)


def write_combined_txt(parts: Sequence[str], path: Path, *, overwrite: bool = True) -> None:
    """Only include transcripts produced or verified in this run."""
    sep = "\n\n" + ("=" * 60) + "\n\n"
    write_atomic(path, sep.join(part.rstrip() for part in parts) + "\n", overwrite=overwrite)


def write_review(cues: Sequence[Cue], path: Path, track_label: str, *, overwrite: bool = True) -> None:
    lines = [f"# {track_label} · 待校对台词", ""]
    for idx, cue in enumerate(cues, 1):
        if cue.review_reason:
            score = "未知" if cue.confidence is None else f"{cue.confidence:.2f}"
            lines.extend([
                f"{idx}   {format_srt_time(cue.start)} --> {format_srt_time(cue.end)}",
                f"置信度 {score} · {cue.review_reason}", cue.text, "",
            ])
    if len(lines) == 2:
        lines.append("本次未标出需要校对的台词。")
    write_atomic(path, "\n".join(lines) + "\n", overwrite=overwrite)
