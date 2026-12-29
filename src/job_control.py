"""Cooperative control of a single CLI job through an optional GUI-owned pipe."""

import json
import os
import threading
import time
from typing import TextIO


class JobCancelled(Exception):
    """An explicit stop or a disconnected controller, not a recognition error."""


def _commands(stream: TextIO, stopping: threading.Event):
    """Poll an exclusive command pipe, including partial and batched lines.

    A blocking sys.stdin.readline() thread can deadlock interpreter shutdown if
    the GUI is still waiting for stdout to close. Use unbuffered reads only when
    bytes are ready. The owner of the stream remains responsible for closing it.
    """
    try:
        fd = stream.fileno()
    except (AttributeError, OSError):
        yield from stream  # in-memory text input
        return
    if os.name == "nt":
        import _winapi
        import msvcrt

        handle = msvcrt.get_osfhandle(fd)
    else:
        import select

    pending = b""
    while not stopping.is_set():
        if os.name == "nt":
            # PeekNamedPipe raises BrokenPipeError when the GUI closes its writer.
            if not _winapi.PeekNamedPipe(handle)[0]:
                stopping.wait(0.05)
                continue
        elif not select.select([fd], [], [], 0.05)[0]:
            continue
        block = os.read(fd, 4096)
        if not block:
            return
        *lines, pending = (pending + block).split(b"\n")
        for line in lines:
            yield line.decode("ascii", errors="replace")
        if len(pending) > 4096:
            return


class JobControl:
    def __init__(self):
        self._condition = threading.Condition()
        self._stopping = threading.Event()
        self._paused = False
        self._paused_seconds = 0.0
        self._reader: threading.Thread | None = None

    def listen(self, stream: TextIO) -> None:
        """Start a single reader when the CLI is launched by the GUI."""
        if self._reader is not None:
            raise RuntimeError("任务控制管道已启用")

        def read_commands():
            try:
                for line in _commands(stream, self._stopping):
                    self.command(line.strip())
                    if self._stopping.is_set():
                        break
            except (OSError, ValueError):
                pass  # A disconnected GUI also cancels a paused job.
            finally:
                self.command("stop")

        self._reader = threading.Thread(target=read_commands, name="voice2text-control", daemon=True)
        self._reader.start()

    def command(self, command: str) -> None:
        with self._condition:
            if command == "stop":
                self._stopping.set()
            elif command in ("pause", "resume"):
                self._paused = command == "pause"
            self._condition.notify_all()

    @staticmethod
    def _notify(status: str) -> None:
        try:
            print("@@V2T@@" + json.dumps({"control": status}), flush=True)
        except (OSError, ValueError) as exc:
            raise JobCancelled("界面连接已关闭") from exc

    def check(self) -> None:
        """Called only by the worker at a safe boundary, never inside a write."""
        with self._condition:
            if self._stopping.is_set():
                raise JobCancelled("任务已停止")
            if self._paused:
                started = time.monotonic()
                self._notify("paused")
                self._condition.wait_for(lambda: not self._paused or self._stopping.is_set())
                self._paused_seconds += time.monotonic() - started
                if self._stopping.is_set():
                    raise JobCancelled("任务已停止")
                self._notify("running")

    def active_time(self) -> float:
        """Elapsed time between worker checkpoints excludes acknowledged pauses."""
        return time.monotonic() - self._paused_seconds

    def close(self) -> None:
        self.command("stop")
        if self._reader is not None:
            self._reader.join(timeout=1)
