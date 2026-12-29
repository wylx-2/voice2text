"""Plan non-conflicting filenames before any transcription or writing."""

import os
import re
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

from .storage import write_atomic
from .writers import write_lrc, write_review, write_srt, write_txt

SKIP_DIR_NAMES = {"transcripts", "reviews", "diagnostics", "logs", "dist", "models", "bin", "__pycache__", ".git"}


def natural_sort_key(path: Path) -> tuple:
    return tuple(tuple(int(t) if t.isdecimal() else t for t in re.split(r"(\d+)", part.lower()))
                 for part in path.parts)


def collect_audio_files(target: Path, extensions: list[str], *, check=None) -> tuple[Path, list[Path]]:
    supported = {"." + e.lower().lstrip(".") for e in extensions}
    if target.is_file():
        if target.suffix.lower() not in supported:
            raise ValueError(f"不支持的音频格式 {target.suffix}")
        return target.parent, [target]
    if not target.is_dir():
        raise FileNotFoundError(f"目标路径不存在 {target}")

    def fail(exc):
        raise exc  # Never silently omit a subdirectory from a combined transcript.

    found = []
    for folder, subdirs, names in os.walk(target, onerror=fail):
        if check:
            check()
        subdirs[:] = [d for d in subdirs if d.lower() not in SKIP_DIR_NAMES]
        for name in names:
            if Path(name).suffix.lower() in supported:
                found.append(Path(folder) / name)
    return target, sorted(found, key=natural_sort_key)


def track_names(target: Path, files: list[Path], extensions: list[str],
                names_by_dir: dict | None = None) -> dict[Path, Path]:
    # A single-file drag must pick the same names as a subsequent directory run.
    siblings = files
    if target.is_file():
        if names_by_dir is not None and target in names_by_dir.get(target.parent, {}):
            return {target: names_by_dir[target.parent][target]}
        supported = {"." + e.lower().lstrip(".") for e in extensions}
        siblings = [p for p in target.parent.iterdir() if p.suffix.lower() in supported and p.is_file()]
    bases = {p: p.with_suffix("") for p in siblings}
    # A.wav and A.mp3 become A.wav.srt and A.mp3.srt. Resolve A.wav.mp3 too.
    while True:
        counts = Counter(bases.values())
        ambiguous = [p for p, base in bases.items() if counts[base] > 1 and base != p]
        if not ambiguous:
            if names_by_dir is not None and target.is_file():
                names_by_dir[target.parent] = bases
            return {p: bases[p] for p in files}
        for p in ambiguous:
            bases[p] = p


@dataclass
class Track:
    label: str
    paths: dict[str, Path]

    @classmethod
    def plan(cls, root: Path, base: Path, output: dict):
        relative = base.relative_to(root)
        paths = {
            "lrc": Path(str(base) + ".lrc"),
            "srt": Path(str(base) + ".srt"),
            "txt": root / "transcripts" / (str(relative) + ".txt"),
            "review": root / "reviews" / (str(relative) + ".txt"),
            "diagnostics": root / "diagnostics" / (str(relative) + ".txt"),
        }
        return cls(" / ".join(relative.parts), {k: p for k, p in paths.items() if output["write_" + k]})

    def pending(self, protect: bool) -> dict[str, Path]:
        # An empty SRT is valid only for a verified zero-cue result, checked on cache read.
        return {k: p for k, p in self.paths.items()
                if not protect or not p.is_file() or p.stat().st_size == 0}

    def write(self, pending, cues, protect, clear_sec, *, diagnostic_report=None):
        for kind, path in pending.items():
            exists = path.is_file()
            if protect and exists:
                if path.stat().st_size or (kind == "srt" and not cues):
                    continue
            replace = not protect or exists
            if kind == "lrc":
                write_lrc(cues, path, title=path.stem, silence_clear_sec=clear_sec, overwrite=replace)
            elif kind == "srt":
                write_srt(cues, path, overwrite=replace)
            elif kind == "txt":
                write_txt(cues, path, track_label=self.label, overwrite=replace)
            elif kind == "review":
                write_review(cues, path, track_label=self.label, overwrite=replace)
            elif kind == "diagnostics":
                write_atomic(path, diagnostic_report(), overwrite=replace)
            yield path
