from __future__ import annotations

from pathlib import Path
from typing import Any

import fitz

from .cleaner import clean_extracted_text


class InvalidPDFError(ValueError):
    pass


class PDFParser:
    """Extract page-scoped text and metadata with PyMuPDF."""

    def parse(self, path: str | Path, document_id: str) -> dict[str, Any]:
        pdf_path = Path(path)
        try:
            document = fitz.open(pdf_path)
        except Exception as exc:
            raise InvalidPDFError(f"Unable to open PDF: {exc}") from exc

        try:
            if not document.is_pdf:
                raise InvalidPDFError("The uploaded file is not a valid PDF")
            if document.needs_pass:
                raise InvalidPDFError("Password-protected PDFs are not supported")

            pages: list[dict[str, Any]] = []
            for page_index, page in enumerate(document):
                text = clean_extracted_text(page.get_text("text"))
                if text:
                    pages.append(
                        {
                            "document_id": document_id,
                            "page_number": page_index + 1,
                            "text": text,
                        }
                    )

            if not pages:
                raise InvalidPDFError(
                    "No machine-readable text was found; OCR is not enabled"
                )

            return {
                "document_id": document_id,
                "total_pages": document.page_count,
                "metadata": {
                    key: value
                    for key, value in (document.metadata or {}).items()
                    if value
                },
                "pages": pages,
            }
        finally:
            document.close()

