from pathlib import Path
from typing import Iterable, List, Sequence, Tuple

from .transcriber import Cue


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
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def write_srt(cues: Sequence[Cue], path: Path) -> None:
    lines: List[str] = []
    for idx, cue in enumerate(cues, start=1):
        lines.append(str(idx))
        lines.append(f"{format_srt_time(cue.start)} --> {format_srt_time(cue.end)}")
        lines.append(cue.text)
        lines.append("")
    path.write_text("\n".join(lines), encoding="utf-8")


def write_txt(cues: Sequence[Cue], path: Path, track_label: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    lines: List[str] = [f"# {track_label}", ""]
    if not cues:
        lines.append("（無音声・環境音のみ）")
    else:
        for cue in cues:
            lines.append(f"[{format_short_time(cue.start)} - {format_short_time(cue.end)}] {cue.text}")
    lines.append("")
    path.write_text("\n".join(lines), encoding="utf-8")


def write_combined_txt(
    txt_entries: Iterable[Tuple[str, Path]],
    output_path: Path,
) -> int:
    """Combine per-track txt files into one neatly organized collection script."""
    parts: List[str] = []
    for _, txt_path in txt_entries:
        if txt_path.is_file():
            text = txt_path.read_text(encoding="utf-8").strip()
            if text:
                parts.append(text)
    if parts:
        sep = "\n\n" + ("=" * 60) + "\n\n"
        output_path.write_text(sep.join(parts) + "\n", encoding="utf-8")
    return len(parts)
