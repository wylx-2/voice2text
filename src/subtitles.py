"""Edit one subtitle at a time while preserving unrelated metadata and formatting."""

import codecs
import datetime
import os
import re
import tempfile
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path

from .storage import _filesystem_path
from .writers import format_srt_time

_TIME = r"\d+:[0-5]\d:[0-5]\d[,.]\d{3}"
_RANGE = re.compile(rf"^\s*({_TIME})\s*-->\s*({_TIME})")
_LRC = re.compile(r"^(\s*(?:\[\d+:[0-5]\d(?:[.:]\d{1,3})?\])+)(.*)$")
_TXT_TIME = r"(?:\d+:)?\d+:[0-5]\d"
_TXT = re.compile(rf"^(\[({_TXT_TIME}) - ({_TXT_TIME})\] )(.*)$")
_REVIEW = re.compile(rf"^(\d+)\s+({_TIME}) --> ({_TIME})$")


def milliseconds(value: str) -> int:
    """Parse SRT entry fields without rounding at second boundaries."""
    value = value.strip()
    if not re.fullmatch(_TIME, value):
        raise ValueError("时间请按 00:00:00,000 的格式填写。")
    h, m, s, ms = map(int, re.split(r"[:,.]", value))
    return ((h * 60 + m) * 60 + s) * 1000 + ms


def timestamp(value: int | None) -> str:
    return "" if value is None else format_srt_time(value / 1000)


def _minutes(value: str) -> int:
    minutes, seconds, *fraction = re.split("[.:]", value)
    return (int(minutes) * 60 + int(seconds)) * 1000 + int((fraction or ["0"])[0].ljust(3, "0"))


def _txt_time(value: str) -> int:
    return milliseconds(value + ",000") if value.count(":") == 2 else _minutes(value)


@dataclass(frozen=True)
class Caption:
    start: int | None
    end: int | None
    text: str


@dataclass
class Row:
    first: int
    stop: int
    prefix: str
    original: Caption
    value: Caption
    reason: str = ""
    number_line: int | None = None
    lrc_end_line: int | None = None


def _parse(lines: list[str], kind: str) -> list[Row]:
    rows = []
    i = 0
    while i < len(lines):
        line = lines[i].rstrip("\r\n")
        if not line.strip():
            i += 1
            continue
        start = end = None
        number_line = None
        prefix = ""
        first = i
        i += 1
        if kind == ".srt":
            # Keep sequence numbers, cue settings, blank lines and the original newline style.
            if line.strip().isdecimal() and i < len(lines):
                number_line = first
                line = lines[i].rstrip("\r\n")
                i += 1
            times = _RANGE.match(line)
            if not times:
                raise ValueError(f"SRT 第 {i} 行缺少有效时间轴。")
            start, end = map(milliseconds, times.groups())
            first = i
            while i < len(lines) and lines[i].strip():
                i += 1
            if i == first:
                raise ValueError(f"SRT 第 {first} 行的时间轴后没有台词。")
            text = "\n".join(s.rstrip("\r\n") for s in lines[first:i])
        elif kind == ".lrc":
            match = _LRC.fullmatch(line)
            if not match:
                continue  # Titles, metadata and comments remain untouched.
            prefix, text = match.groups()
            start = _minutes(prefix.split("[", 1)[1].split("]", 1)[0])
            if rows and rows[-1].value.end is None:
                previous = rows[-1]
                previous.lrc_end_line = first
                previous.value = previous.original = Caption(previous.value.start, start, previous.value.text)
            if not text.strip():
                continue  # An empty timestamp clears the displayed line during a pause.
        else:
            text = line
            match = _TXT.fullmatch(line)
            if match:
                prefix, left, right, text = match.groups()
                start, end = _txt_time(left), _txt_time(right)
        caption = Caption(start, end, text)
        rows.append(Row(first, i, prefix, caption, caption, number_line=number_line))
    return rows


def _review_entries(lines: list[str]):
    for i in range(len(lines) - 2):
        m = _REVIEW.fullmatch(lines[i])
        if m and lines[i + 1].startswith("置信度 "):
            yield m, lines[i + 1], lines[i + 2].strip()


def _mark_txt_reviews(rows: list[Row], lines: list[str] | None, times: list[float],
                      indices: list[int] | None) -> None:
    # Report ordinals count timed captions only, excluding headings and notes.
    timed = [r for r in rows if r.value.start is not None]
    for row in timed:
        row.reason = ""

    if lines is None:
        if indices is not None and len(indices) == len(times):
            by_start = defaultdict(list)
            for i, row in enumerate(timed, 1):
                by_start[row.value.start].append(i)
            for number, t in zip(indices, times):
                candidates = by_start[int(t) * 1000]
                if number in candidates:
                    timed[number - 1].reason = "待校对"
                elif len(candidates) == 1 and candidates[0] < number:
                    # Earlier deletions shift later captions toward the beginning.
                    timed[candidates[0] - 1].reason = "待校对"
        else:
            # Legacy history only has precise starts. A partial set of matches
            # within one TXT second cannot identify which rows to flag.
            counts = Counter(row.value.start for row in timed)
            flagged = Counter(int(t) * 1000 for t in times)
            for row in timed:
                if flagged[row.value.start] == counts[row.value.start]:
                    row.reason = "待校对"
        return

    matches = defaultdict(list)
    for i, row in enumerate(timed, 1):
        matches[row.value.start, row.value.end, row.value.text.strip()].append(i)
    for m, reason, text in _review_entries(lines):
        number, start, end = int(m[1]), milliseconds(m[2]), milliseconds(m[3])
        row = timed[number - 1] if 1 <= number <= len(timed) else None
        # TXT truncates seconds, but the report can round 2.9999 s up to 3.000 s.
        if (row and row.value.text.strip() == text and row.value.start <= start <= row.value.start + 1000
                and row.value.end <= end <= row.value.end + 1000):
            row.reason = reason
            continue
        # After removal, different utterances can still occupy the same TXT second.
        candidates = matches.get((start // 1000 * 1000, end // 1000 * 1000, text), ())
        if len(candidates) == 1:
            timed[candidates[0] - 1].reason = reason


class SubtitleDocument:
    def __init__(self, path: Path):
        self.path = Path(path)
        self.kind = self.path.suffix.lower()
        if self.kind not in (".srt", ".lrc", ".txt"):
            raise ValueError("请打开 SRT、LRC 或 TXT 文件。")
        self._data = _filesystem_path(self.path).read_bytes()
        try:
            source = self._data.decode("utf-8-sig")
        except UnicodeDecodeError as exc:
            raise ValueError("请先将文件转为 UTF-8 编码。") from exc
        if "\0" in source:
            raise ValueError("文件含无效字符，请检查是否为 UTF-8 文本。")
        self._lines = source.splitlines(keepends=True)
        self.rows = _parse(self._lines, self.kind)
        self.changes: set[int] = set()
        self._deleted: list[tuple[int, Row]] = []

    @property
    def can_undo_delete(self) -> bool:
        return bool(self._deleted)

    @property
    def dirty(self) -> bool:
        return bool(self.changes or self._deleted)

    def _reindex_changes(self) -> None:
        self.changes = {i for i, row in enumerate(self.rows) if row.value != row.original}

    def delete(self, index: int) -> None:
        """Keep original line offsets and any edits until a successful save."""
        if not 0 <= index < len(self.rows):
            raise IndexError("台词序号超出范围。")
        self._deleted.append((index, self.rows.pop(index)))
        self._reindex_changes()

    def undo_delete(self) -> int:
        if not self._deleted:
            raise ValueError("没有可撤销的删除。")
        index, row = self._deleted.pop()
        self.rows.insert(index, row)
        self._reindex_changes()
        return index

    def mark_reviews(self, path: Path | None = None, times: list[float] | None = None,
                     indices: list[int] | None = None) -> None:
        """Match the generated review report by time and text, ignoring stale entries."""
        lines = _filesystem_path(path).read_text(encoding="utf-8-sig").splitlines() if path else []
        if self.kind == ".txt":
            _mark_txt_reviews(self.rows, lines if path else None, times or [], indices)
            return

        def keys(ms: int):
            if self.kind == ".lrc":
                # The report is rounded to ms, LRC to centiseconds. A 5 ms tie
                # in the rounded report can come from either neighboring bucket.
                return (ms // 10, ms // 10 + 1) if ms % 10 == 5 else (round(ms / 10),)
            return (ms,)

        flags = {}
        for m, reason, text in _review_entries(lines):
            for key in keys(milliseconds(m[2])):
                flags[(key, text)] = reason
        flagged_times = {key for t in times or [] for key in keys(round(t * 1000))} if not path else set()
        for row in self.rows:
            cue = row.value
            if cue.start is None:
                continue
            position = keys(cue.start)[0]
            row.reason = flags.get((position, cue.text.strip()), "待校对" if position in flagged_times else "")

    def edit(self, index: int, text: str, start: str = "", end: str = "") -> None:
        row = self.rows[index]
        old = row.original
        left, right = old.start, old.end
        if self.kind == ".srt":
            left, right = milliseconds(start), milliseconds(end)
            if (left, right) != (old.start, old.end):
                if right <= left:
                    raise ValueError("结束时间须晚于开始时间。")
                if index and left < self.rows[index - 1].value.end:
                    raise ValueError("开始时间与上一条字幕重叠。")
                if index + 1 < len(self.rows) and right > self.rows[index + 1].value.start:
                    raise ValueError("结束时间与下一条字幕重叠。")
        if "\r" in text or "\0" in text or ("\n" in text and self.kind != ".srt"):
            raise ValueError("LRC 和 TXT 每条只能写一行，请检查换行或无效字符。")
        if not all(line.strip() for line in text.split("\n")):
            raise ValueError("台词不能留空行。如需移除整条台词，请点击「删除本条」。")
        row.value = Caption(left, right, text)
        if row.original == row.value:
            self.changes.discard(index)
        else:
            self.changes.add(index)

    def _render_deletions(self, lines: list[str]) -> None:
        # Keep offsets stable for any remaining edits, including multiline SRT.
        end_markers = {row.lrc_end_line for row in self.rows if row.lrc_end_line is not None}
        for _, row in self._deleted:
            if self.kind == ".srt":
                first = row.number_line if row.number_line is not None else row.first - 1
                stop = row.stop
                while stop < len(lines) and not self._lines[stop].strip():
                    stop += 1
                lines[first:stop] = [""] * (stop - first)
            elif row.first in end_markers:
                # A lyric's start may also be the preceding lyric's only end.
                # Keep just its first timestamp as an empty clear marker.
                line = lines[row.first]
                lines[row.first] = row.prefix.partition("]")[0] + "]" + line[len(line.rstrip("\r\n")):]
            else:
                lines[row.first] = ""

        if self.kind == ".srt":
            for number, row in enumerate(self.rows, 1):
                if row.number_line is not None:
                    i = row.number_line
                    lines[i] = re.sub(r"\d+", str(number), lines[i], count=1)

    def render(self) -> bytes:
        lines = self._lines.copy()
        if self._deleted:
            self._render_deletions(lines)
        for index in self.changes:
            row = self.rows[index]
            cue = row.value
            if self.kind == ".srt":
                timing = lines[row.first - 1]
                match = _RANGE.match(timing)
                if (cue.start, cue.end) != (row.original.start, row.original.end):
                    timing = (timing[:match.start(1)] + timestamp(cue.start)
                              + timing[match.end(1):match.start(2)] + timestamp(cue.end)
                              + timing[match.end(2):])
                lines[row.first - 1] = timing
            last = lines[row.stop - 1]
            ending = last[len(last.rstrip("\r\n")):]
            sep = "\r\n" if self._lines[row.first].endswith("\r\n") else "\n"
            lines[row.first] = row.prefix + cue.text.replace("\n", sep) + ending
            for i in range(row.first + 1, row.stop):
                lines[i] = ""
        bom = codecs.BOM_UTF8 if self._data.startswith(codecs.BOM_UTF8) else b""
        data = bom + "".join(lines).encode("utf-8")
        # Batch skip mode repairs zero-byte outputs. Preserve an intentionally
        # cleared transcript as one blank line so it is not transcribed again.
        if self._deleted and not data:
            return b"\r\n" if b"\r\n" in self._data else b"\n"
        return data

    def save(self, destination: Path | None = None) -> Path | None:
        """Save in place with a versioned backup, or create a new file exclusively."""
        target = Path(destination) if destination is not None else self.path
        if target.suffix.lower() != self.kind:
            raise ValueError(f"另存为时请保留 {self.kind} 扩展名。")
        if destination is None and not self.dirty:
            return None

        if self.kind == ".srt":
            for previous, current in zip(self.rows, self.rows[1:]):
                # Restoring an earlier time after moving its neighbor may introduce
                # an overlap. Do not reject pre-existing overlaps for text-only edits.
                boundary = previous.value.end, current.value.start
                original = previous.original.end, current.original.start
                if boundary != original and previous.value.end > current.value.start:
                    raise ValueError(f"{timestamp(current.value.start)} 附近的字幕重叠，请调整时间。")

        path = _filesystem_path(target)
        data = self.render()
        # Validate before touching any existing file.
        lines = data.decode("utf-8-sig").splitlines(keepends=True)
        rows = _parse(lines, self.kind)
        if len(self.rows) != len(rows) or any(a.value != b.value for a, b in zip(rows, self.rows)):
            raise ValueError("文本修改影响字幕结构，请检查时间标签和换行。")
        for after, before in zip(rows, self.rows):
            after.reason = before.reason
        backup = None
        with tempfile.NamedTemporaryFile(dir=path.parent, prefix=".voice2text-", suffix=".tmp",
                                         delete=False) as f:
            tmp = Path(f.name)
        try:
            tmp.write_bytes(data)
            if destination is not None:
                if os.name == "nt":
                    os.rename(tmp, path)
                else:
                    os.link(tmp, path)
            else:
                if not path.is_file() or path.read_bytes() != self._data:
                    raise ValueError("原文件已在外部修改或删除。请选择「另存为」保留当前校对稿。")
                stamp = datetime.datetime.now().strftime("%Y%m%d-%H%M%S-%f")
                backup = target.with_name(f"{target.name}.{stamp}.bak")
                with _filesystem_path(backup).open("xb") as f:
                    f.write(self._data)
                if path.read_bytes() != self._data:
                    raise ValueError("保存期间原文件发生变化，请另存为新文件。")
                os.replace(tmp, path)
        finally:
            tmp.unlink(missing_ok=True)
        self.path, self._data, self._lines, self.rows = target, data, lines, rows
        self.changes.clear()
        self._deleted.clear()
        return backup
