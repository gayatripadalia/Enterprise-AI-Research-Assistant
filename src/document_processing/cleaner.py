from __future__ import annotations

import re

_INLINE_WHITESPACE = re.compile(r"[^\S\n]+")
_EXCESS_NEWLINES = re.compile(r"\n{3,}")
_BROKEN_WORD = re.compile(r"(?<=\w)-\n(?=\w)")


def clean_extracted_text(text: str) -> str:
    """Normalize PDF extraction artifacts without destroying paragraph boundaries."""
    text = text.replace("\x00", "").replace("\r\n", "\n").replace("\r", "\n")
    text = _BROKEN_WORD.sub("", text)
    text = _INLINE_WHITESPACE.sub(" ", text)
    text = "\n".join(line.strip() for line in text.splitlines())
    text = _EXCESS_NEWLINES.sub("\n\n", text)
    paragraphs = [
        " ".join(line.strip() for line in paragraph.splitlines() if line.strip())
        for paragraph in text.split("\n\n")
    ]
    return "\n\n".join(paragraph for paragraph in paragraphs if paragraph).strip()
