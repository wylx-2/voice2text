"""Share one job, ordered progress stream and history record across CLI targets."""

import json
import time
from pathlib import Path

from . import history
from .job_control import JobControl

EVENT_PREFIX = "@@V2T@@"


def read_queue(path: Path) -> list[str]:
    names = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(names, list) or not names or not all(isinstance(p, str) and p.strip() for p in names):
        raise ValueError("队列文件应为非空的路径列表")
    return names


def gui_event(**fields):
    print(EVENT_PREFIX + json.dumps(fields, ensure_ascii=False, separators=(",", ": ")), flush=True)


def run_options(cfg: dict) -> dict:
    """Keep only controls the GUI can restore. Never persist the transcript or prompt."""
    return {
        "preset": cfg["preset"], "model": cfg["model"]["name"], "device": cfg["model"]["device"],
        "language": cfg["transcription"]["language"], "normalize": cfg["audio"]["normalize_loudness"],
        "smart_split": cfg["quality"]["smart_split"],
        "stable_decode": cfg["transcription"]["stable_decode"],
        "retry_low_confidence": cfg["transcription"]["retry_low_confidence"],
        "lexicon_file": cfg.get("lexicon_file", ""),
        "formats": [k for k, enabled in cfg["output"].items() if k.startswith("write_") and enabled],
    }


class Batch:
    def __init__(self, log_file: Path, targets: list[str], cfg: dict, mode: str, gui: bool,
                 control: JobControl | None = None):
        self.directory = log_file.parent
        self.control = control
        self.clock = control.active_time if control else time.monotonic
        self.gui = gui
        self.total = len(targets)
        self.position = 0
        self.target = ""
        self.names_by_dir = {}
        self.exported = {}
        self.finished_tracks = {}
        self.run_id = history.start_run(self.directory, log_file, targets, run_options(cfg), mode)
        self.emit(kind="run", run_id=self.run_id)

    def check(self):
        if self.control is not None:
            self.control.check()

    def emit(self, **data):
        if self.gui:
            gui_event(batch_index=self.position, batch_total=self.total, **data)

    def begin(self, index: int, target: str):
        self.check()
        self.position, self.target = index, target
        self.finished_tracks = {}
        self.emit(kind="begin", target=target)

    def record(self, status: str, audio: Path | None = None, outputs: dict | None = None,
               *, error: str = "", cues=None, duration=None):
        if status != "collection":
            self.finished_tracks[status] = self.finished_tracks.get(status, 0) + 1
        if status in ("done", "cached") and audio is not None:
            self.exported.setdefault(audio, set()).update((outputs or {}).values())
        indices = [i for i, c in enumerate(cues, 1) if c.review_reason] if cues is not None else None
        times = [cues[i - 1].start for i in indices] if indices is not None else None
        entry = {
            "target": self.target, "audio": str(audio) if audio else "",
            "outputs": {k: str(v) for k, v in (outputs or {}).items()},
            "status": status, "review": len(times) if times is not None else None,
            "review_times": times, "review_indices": indices, "error": error, "duration": duration,
        }
        if self.run_id:
            history.add_track(self.directory, self.run_id, entry)
        self.emit(kind="result", entry=entry)

    def finish(self, status: str):
        if self.run_id:
            history.finish_run(self.directory, self.run_id, status)
