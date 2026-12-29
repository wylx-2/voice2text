"""Read optional local vocabulary hints for faster-whisper."""

import re
import unicodedata
from pathlib import Path


_MAX_BYTES = 64 * 1024
_MAX_TERMS = 64
_MAX_CHARS = 200


def load_hotwords(path: Path) -> str:
    """Preserve the chosen spelling and order. Never log a user's vocabulary."""
    with path.open("rb") as source:
        data = source.read(_MAX_BYTES + 1)
    if len(data) > _MAX_BYTES:
        raise ValueError("词表文件过大，请精简到 64 KiB 以内。")
    try:
        text = data.decode("utf-8-sig")
    except UnicodeDecodeError:
        raise ValueError("请将词表另存为 UTF-8 编码的文本文件。") from None
    if "\0" in text:
        raise ValueError("词表含空字符，请检查文件是否为 UTF-8 文本。")

    terms = {}
    for number, line in enumerate(text.splitlines(), 1):
        # A space before '#' permits a trailing note without breaking 'C#'.
        line = re.split(r"(?:^|\s)#", line, maxsplit=1)[0]
        phrase = unicodedata.normalize("NFC", " ".join(line.split()))
        if not phrase:
            continue
        if "<|" in phrase or not phrase.isprintable():
            raise ValueError(f"词表第 {number} 行含控制符或模型保留标记，请检查。")
        terms[phrase] = None
    hints = " ".join(terms)
    if len(terms) > _MAX_TERMS or len(hints) > _MAX_CHARS:
        raise ValueError(f"词表过长，请保留最多 {_MAX_TERMS} 个词条，含分隔空格共 {_MAX_CHARS} 个字符以内。")
    return hints
