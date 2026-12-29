"""Compare two SRT trees offline. Only human references are used for CER."""

import argparse
import json
import os
import sys
import unicodedata
from bisect import bisect_right
from collections import Counter
from pathlib import Path

import numpy as np

from .subtitles import SubtitleDocument, timestamp


def normalize(text: str) -> str:
    """Keep letters, combining marks and numbers, including Japanese long vowels."""
    return "".join(c for c in unicodedata.normalize("NFKC", text).lower()
                   if unicodedata.category(c)[0] in "LMN")


def _costs(left: str, right: str) -> np.ndarray:
    """Levenshtein distance to every prefix of right, retaining only one row."""
    chars = np.array(list(right), dtype="U1")
    columns = np.arange(len(right) + 1)
    row = columns
    for char in left:
        new = row + 1
        new[1:] = np.minimum(new[1:], row[:-1] + (chars != char))
        # Insertions propagate from any earlier column k at a cost of j - k.
        row = np.minimum.accumulate(new - columns) + columns
    return row


def _edits(left: str, right: str, i: int = 0, j: int = 0):
    """Hirschberg alignment. Yield only edits, with positions in both transcripts."""
    prefix = 0
    while prefix < min(len(left), len(right)) and left[prefix] == right[prefix]:
        prefix += 1
    i, j = i + prefix, j + prefix
    left, right = left[prefix:], right[prefix:]
    suffix = 0
    while suffix < min(len(left), len(right)) and left[-1 - suffix] == right[-1 - suffix]:
        suffix += 1
    if suffix:
        left, right = left[:-suffix], right[:-suffix]
    if not left or not right:
        for k in range(len(left)):
            yield i + k, j, "deletions"
        for k in range(len(right)):
            yield i, j + k, "insertions"
    elif len(left) == 1:
        match = right.find(left)
        if match < 0:
            yield i, j, "substitutions"
            match = 0
        for k in range(len(right)):
            if k != match:
                yield i + int(k > match), j + k, "insertions"
    else:
        mid = len(left) // 2
        costs = _costs(left[:mid], right) + _costs(left[mid:][::-1], right[::-1])[::-1]
        split = int(costs.argmin())
        del costs
        yield from _edits(left[:mid], right[:split], i, j)
        yield from _edits(left[mid:], right[split:], i + mid, j + split)


class _Track:
    def __init__(self, path: Path):
        try:
            self.rows = SubtitleDocument(path).rows
        except ValueError as exc:
            raise ValueError(f"{path}  {exc}") from exc
        parts = []
        self.ends = []
        length = 0
        for row in self.rows:
            part = normalize(row.value.text)
            parts.append(part)
            length += len(part)
            self.ends.append(length)
        self.text = "".join(parts)

    def location(self, index: int, empty: bool) -> int | None:
        # Give context within a partially edited line. At a caption boundary
        # avoid attributing a whole new or missing line to the next speaker.
        pos = bisect_right(self.ends, index)
        if empty and (index == 0 or (pos > 0 and self.ends[pos - 1] == index)):
            return None
        return pos

    def describe(self, pos: int | None) -> str:
        if pos is None:
            return "—"
        cue = self.rows[pos].value
        return f"#{pos + 1}  {timestamp(cue.start)} --> {timestamp(cue.end)}  {cue.text}"


def _compare_track(path, before, after, reference, reviews):
    old, new = _Track(before / path), _Track(after / path)
    counts = Counter(before_chars=len(old.text), after_chars=len(new.text), edits=0,
                     insertions=0, deletions=0, substitutions=0, candidates=0)
    locations = {}
    for i, j, kind in _edits(old.text, new.text):
        counts[kind] += 1
        counts["edits"] += 1
        key = old.location(i, kind == "insertions"), new.location(j, kind == "deletions")
        locations.setdefault(key, Counter())[kind] += 1
    counts["candidates"] = len(locations)
    if reviews is not None:
        for (a, b), diff in locations.items():
            reviews.append(f"{path.as_posix()}  替换 {diff['substitutions']}  删减 {diff['deletions']}  "
                           f"新增 {diff['insertions']}\n旧版  {old.describe(a)}\n新版  {new.describe(b)}\n")
    if reference is not None:
        ref = _Track(reference / path).text
        counts["reference_chars"] = len(ref)
        counts["before_errors"] = sum(1 for _ in _edits(ref, old.text))
        counts["after_errors"] = sum(1 for _ in _edits(ref, new.text))
    return counts


def _metrics(counts):
    result = dict(counts)
    result["change_rate"] = counts["edits"] / counts["before_chars"] if counts["before_chars"] else None
    if "reference_chars" in counts:
        n = counts["reference_chars"]
        for version in ("before", "after"):
            result[version + "_cer"] = counts[version + "_errors"] / n if n else None
    return result


def _files(folder: Path) -> set[Path]:
    if not folder.is_dir():
        raise ValueError(f"找不到字幕目录 {folder}")

    def fail(exc):
        raise exc

    return {Path(base).relative_to(folder) / name
            for base, _, names in os.walk(folder, onerror=fail)
            for name in names if name.lower().endswith(".srt")}


def compare(before: Path, after: Path, reference: Path | None = None, output: Path | None = None) -> dict:
    """Score matched tracks only. Report missing inputs separately and never overwrite."""
    old, new = _files(before), _files(after)
    paired = old & new
    refs = _files(reference) if reference is not None else set()
    missing = {"before": new - old, "after": old - new}
    if reference is not None:
        missing.update(reference=paired - refs, unused_reference=refs - paired)
    report = {"missing": {key: [p.as_posix() for p in sorted(paths)] for key, paths in missing.items()},
              "tracks": []}
    totals = Counter(before_chars=0, after_chars=0, edits=0, insertions=0, deletions=0,
                     substitutions=0, candidates=0)
    reviews = [] if output is not None else None
    for path in sorted(paired):
        counts = _compare_track(path, before, after, reference if path in refs else None, reviews)
        totals.update(counts)
        report["tracks"].append({"path": path.as_posix(), **_metrics(counts)})
    report["summary"] = {"paired_tracks": len(paired), "reference_tracks": len(paired & refs),
                         **_metrics(totals)}
    if output is not None:
        output.mkdir(parents=True, exist_ok=False)
        with (output / "summary.json").open("x", encoding="utf-8") as f:
            json.dump(report, f, ensure_ascii=False, indent=2)
        with (output / "review.txt").open("x", encoding="utf-8") as f:
            f.write("双版本文字差异听审清单\n新增和删减均相对旧版，正误需对照音频。\n\n")
            if not paired:
                f.write("没有可配对的 SRT，请检查目录和相对路径。\n")
            elif reviews:
                f.write("\n".join(reviews))
            else:
                f.write("已配对音轨中没有文字差异。\n")
    return report


def _line(item):
    def rate(name):
        n = item[name]
        return f"{n:.2%}" if n is not None else "无可用分母"
    result = f"差异率 {rate('change_rate')}  编辑 {item.get('edits', 0)} 字"
    if "before_cer" in item:
        result += f"  旧版 CER {rate('before_cer')}  新版 CER {rate('after_cer')}"
    return result


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="按相对路径比较 SRT。提供完整音轨的人工参考稿时计算字符错误率。")
    parser.add_argument("before", type=Path, help="旧版字幕目录")
    parser.add_argument("after", type=Path, help="新版字幕目录")
    parser.add_argument("--reference", type=Path, help="人工校对的 SRT 目录，可只提供部分完整音轨")
    parser.add_argument("--output", type=Path, help="新建报告目录，保存 summary.json 和含台词的 review.txt")
    args = parser.parse_args(argv)
    try:
        report = compare(args.before, args.after, args.reference, args.output)
    except (OSError, ValueError) as exc:
        print(f"评测失败  {exc}", file=sys.stderr)
        return 1
    for item in report["tracks"]:
        print(item["path"], _line(item))
    total = report["summary"]
    print(f"已配对 {total['paired_tracks']} 轨，人工参考覆盖 {total['reference_tracks']} 轨", _line(total))
    labels = {"before": "缺少旧版", "after": "缺少新版", "reference": "缺少参考稿",
              "unused_reference": "未参与评测的参考稿"}
    for name, paths in report["missing"].items():
        for path in paths:
            print(labels[name], path)
    if not total["paired_tracks"] or (args.reference is not None and not total["reference_tracks"]):
        return 1
    return 2 if report["missing"]["before"] or report["missing"]["after"] else 0


if __name__ == "__main__":
    sys.exit(main())
