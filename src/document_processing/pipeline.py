from __future__ import annotations

import logging
from pathlib import Path

from src.database.models import ProcessingStatus
from src.database.repository import Repository
from src.ml.predictor import DocumentClassifier
from src.vector_store.manager import VectorIndexManager

from .chunker import PageAwareChunker
from .pdf_parser import PDFParser

logger = logging.getLogger(__name__)


class DocumentPipeline:
    def __init__(
        self,
        repository: Repository,
        parser: PDFParser,
        chunker: PageAwareChunker,
        classifier: DocumentClassifier,
        vector_index: VectorIndexManager,
    ):
        self.repository = repository
        self.parser = parser
        self.chunker = chunker
        self.classifier = classifier
        self.vector_index = vector_index

    def process(self, document_id: str, path: str | Path) -> None:
        self.repository.update_document_status(
            document_id, ProcessingStatus.PROCESSING
        )
        try:
            parsed = self.parser.parse(path, document_id)
            chunks = self.chunker.chunk_pages(parsed["pages"], document_id)
            if not chunks:
                raise ValueError("The PDF did not produce any searchable chunks")

            classification_text = "\n".join(
                page["text"] for page in parsed["pages"]
            )[:50_000]
            prediction = self.classifier.predict(classification_text)
            self.repository.replace_chunks(document_id, chunks)
            self.repository.complete_document(
                document_id,
                total_pages=parsed["total_pages"],
                total_chunks=len(chunks),
                category=prediction["category"],
                category_confidence=prediction["confidence"],
                classifier_provider=prediction["provider"],
            )
            self.vector_index.rebuild()
            logger.info("Processed document %s into %d chunks", document_id, len(chunks))
        except Exception as exc:
            logger.exception("Document processing failed for %s", document_id)
            self.repository.update_document_status(
                document_id,
                ProcessingStatus.FAILED,
                error_message=str(exc)[:500],
            )
