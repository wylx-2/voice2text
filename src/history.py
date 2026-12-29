"""Local run metadata, committed one track at a time and independent of subtitles."""

import json
import logging
import sqlite3
import uuid
from contextlib import closing, contextmanager
from datetime import datetime
from functools import wraps
from pathlib import Path


_LOG = logging.getLogger("voice2text")
_DB = "history.sqlite3"
_SCHEMA = """
    CREATE TABLE IF NOT EXISTS runs (
        id TEXT PRIMARY KEY,
        started TEXT NOT NULL,
        finished TEXT,
        status TEXT NOT NULL DEFAULT 'running',
        mode TEXT NOT NULL,
        log_file TEXT NOT NULL,
        targets TEXT NOT NULL,
        options TEXT NOT NULL
    );
    CREATE TABLE IF NOT EXISTS tracks (
        seq INTEGER PRIMARY KEY,
        run_id TEXT NOT NULL REFERENCES runs(id) ON DELETE CASCADE,
        status TEXT NOT NULL,
        entry TEXT NOT NULL
    );
    CREATE INDEX IF NOT EXISTS tracks_by_run ON tracks(run_id);
"""


def _now() -> str:
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def _optional(fallback=None):
    """Fail independently of inference, even if opening or committing the DB fails."""
    def wrap(func):
        @wraps(func)
        def guarded(*args, **kwargs):
            try:
                return func(*args, **kwargs)
            except (sqlite3.Error, OSError, TypeError, ValueError, OverflowError, RecursionError) as exc:
                _LOG.warning("任务历史读写失败，%s", exc)
                return fallback() if fallback else None
        return guarded
    return wrap


@contextmanager
def _connection(log_dir: Path, *, create: bool = False):
    path = log_dir / _DB
    if create:
        log_dir.mkdir(parents=True, exist_ok=True)
    elif not path.is_file():
        yield None
        return
    with closing(sqlite3.connect(path, timeout=0.5)) as db, db:
        db.row_factory = sqlite3.Row
        db.execute("PRAGMA foreign_keys = ON")
        if create:
            db.executescript(_SCHEMA)
        yield db


def _metadata(data: dict) -> str:
    # Keep path and score metadata, including numeric cue counts. Raw speech and
    # token payloads belong exclusively to the original output files and cache.
    payload = {"text", "transcript", "subtitles", "cues", "raw_items", "segments", "words"}
    fields = {k: v for k, v in data.items()
              if k not in payload or not isinstance(v, (str, list, dict, tuple))}
    return json.dumps(fields, ensure_ascii=False, allow_nan=False, separators=(",", ":"))


@_optional(str)
def start_run(log_dir: Path, log_file: Path, targets: list[str], options: dict, mode: str) -> str:
    run_id = uuid.uuid4().hex
    with _connection(log_dir, create=True) as db:
        db.execute(
            "INSERT INTO runs (id, started, mode, log_file, targets, options) VALUES (?,?,?,?,?,?)",
            (run_id, _now(), mode, str(log_file), json.dumps(targets, ensure_ascii=False), _metadata(options)),
        )
    return run_id


@_optional()
def add_track(log_dir: Path, run_id: str, entry: dict) -> None:
    if not run_id:
        return
    with _connection(log_dir) as db:
        if db is not None:
            # A concurrent removal should neither recreate the run nor leave orphan tracks.
            db.execute(
                "INSERT INTO tracks (run_id, status, entry) SELECT id, ?, ? FROM runs WHERE id=?",
                (entry.get("status"), _metadata(entry), run_id),
            )


@_optional()
def finish_run(log_dir: Path, run_id: str, status: str) -> None:
    if not run_id:
        return
    with _connection(log_dir) as db:
        if db is not None:
            db.execute("UPDATE runs SET finished=?, status=? WHERE id=?", (_now(), status, run_id))


@_optional(list)
def list_runs(log_dir: Path, limit: int = 100) -> list[dict]:
    """Always compute counts from committed tracks, including after an interrupted run."""
    runs = []
    with _connection(log_dir) as db:
        if db is None:
            return []
        rows = db.execute(
            """
            SELECT r.id, r.started, r.finished, r.status, r.mode, r.log_file, r.targets, r.options,
                   COUNT(CASE WHEN t.status='done' THEN 1 END) AS done,
                   COUNT(CASE WHEN t.status='cached' THEN 1 END) AS cached,
                   COUNT(CASE WHEN t.status='skipped' THEN 1 END) AS skipped,
                   COUNT(CASE WHEN t.status='failed' THEN 1 END) AS failed
            FROM (SELECT rowid AS seq, * FROM runs ORDER BY rowid DESC LIMIT ?) AS r
            LEFT JOIN tracks AS t ON t.run_id=r.id
            GROUP BY r.id ORDER BY r.seq DESC
            """,
            (max(0, limit),),
        )
        for row in rows:
            run = dict(row)
            try:
                run["targets"] = json.loads(run["targets"])
                run["options"] = json.loads(run["options"])
                if not isinstance(run["targets"], list) or not isinstance(run["options"], dict):
                    raise ValueError("任务配置格式无效")
            except (ValueError, TypeError) as exc:
                _LOG.warning("跳过损坏的任务记录 %s，%s", run["id"], exc)
                continue
            run["success"] = run["done"] + run["cached"] + run["skipped"]
            run["total"] = run["success"] + run["failed"]
            runs.append(run)
    return runs


@_optional(list)
def list_tracks(log_dir: Path, run_id: str) -> list[dict]:
    entries = []
    with _connection(log_dir) as db:
        if db is None:
            return []
        rows = db.execute("SELECT entry FROM tracks WHERE run_id=? ORDER BY seq", (run_id,))
        for row in rows:
            try:
                entry = json.loads(row["entry"])
                if not isinstance(entry, dict):
                    raise ValueError("音轨记录格式无效")
            except (ValueError, TypeError) as exc:
                _LOG.warning("跳过损坏的音轨记录 %s，%s", run_id, exc)
                continue
            entries.append(entry)
    return entries


@_optional(bool)
def delete_run(log_dir: Path, run_id: str) -> bool:
    """Remove the run and its rows only. Never touch files referenced by them."""
    with _connection(log_dir) as db:
        if db is not None:
            return db.execute("DELETE FROM runs WHERE id=?", (run_id,)).rowcount == 1
    return False
