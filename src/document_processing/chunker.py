from __future__ import annotations

import re
from typing import Any

_BOUNDARY_PATTERN = re.compile(r"(?:\n\n|\n|(?<=[.!?])\s+|\s+)")


class PageAwareChunker:
    """Split within each page while preferring semantic boundaries and retaining overlap."""

    def __init__(self, chunk_size: int = 1000, chunk_overlap: int = 150):
        if chunk_size < 1:
            raise ValueError("chunk_size must be positive")
        if chunk_overlap < 0 or chunk_overlap >= chunk_size:
            raise ValueError("chunk_overlap must be non-negative and below chunk_size")
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap

    def _choose_end(self, text: str, start: int) -> int:
        hard_end = min(start + self.chunk_size, len(text))
        if hard_end == len(text):
            return hard_end

        minimum = start + int(self.chunk_size * 0.60)
        window = text[minimum:hard_end]
        boundaries = list(_BOUNDARY_PATTERN.finditer(window))
        if not boundaries:
            return hard_end
        return minimum + boundaries[-1].end()

    def chunk_pages(
        self, pages: list[dict[str, Any]], document_id: str
    ) -> list[dict[str, Any]]:
        chunks: list[dict[str, Any]] = []
        global_position = 0

        for page in pages:
            text = page["text"].strip()
            start = 0
            page_position = 0
            while start < len(text):
                end = self._choose_end(text, start)
                chunk_text = text[start:end].strip()
                if chunk_text:
                    chunks.append(
                        {
                            "id": (
                                f"{document_id}_p{page['page_number']}_"
                                f"c{page_position}"
                            ),
                            "document_id": document_id,
                            "page_number": page["page_number"],
                            "position": global_position,
                            "text": chunk_text,
                        }
                    )
                    global_position += 1
                    page_position += 1

                if end >= len(text):
                    break
                next_start = max(0, end - self.chunk_overlap)
                if next_start <= start:
                    next_start = end
                start = next_start

        return chunks

