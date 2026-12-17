from __future__ import annotations

import json
import re
from collections import Counter
from typing import Any

from src.database.models import ProcessingStatus, SearchMode
from src.database.repository import Repository
from src.vector_store.manager import VectorIndexManager

from .llm import LLMClient
from .text_utils import ranked_sentences, words


def _parse_json_object(value: str) -> dict[str, Any] | None:
    cleaned = re.sub(r"^```(?:json)?\s*|\s*```$", "", value.strip())
    try:
        parsed = json.loads(cleaned)
    except json.JSONDecodeError:
        return None
    return parsed if isinstance(parsed, dict) else None


class AnalysisService:
    def __init__(
        self,
        repository: Repository,
        vector_index: VectorIndexManager,
        llm: LLMClient,
    ):
        self.repository = repository
        self.vector_index = vector_index
        self.llm = llm

    def _require_processed_document(self, document_id: str) -> dict[str, Any]:
        document = self.repository.get_document(document_id)
        if not document:
            raise LookupError(f"Document {document_id} was not found")
        if document["status"] != ProcessingStatus.PROCESSED.value:
            raise ValueError(f"Document {document_id} is not processed")
        return document

    async def summarize(self, document_id: str) -> dict[str, Any]:
        document = self._require_processed_document(document_id)
        chunks = self.repository.get_document_chunks(document_id)
        context = "\n\n".join(
            f"[Page {chunk['page_number']}] {chunk['text']}" for chunk in chunks
        )[:40_000]
        system_prompt = (
            "Summarize only the supplied document. Preserve factual qualifiers and page "
            "references. Return a JSON object with string fields executive_summary and "
            "technical_summary, plus arrays bullet_points and key_takeaways. Do not add "
            "facts absent from the source."
        )
        generated = await self.llm.complete(
            system_prompt,
            f"Document: {document['name']}\n\n{context}",
        )
        parsed = _parse_json_object(generated) if generated else None
        if parsed:
            summary = {
                "executive_summary": str(parsed.get("executive_summary", "")),
                "technical_summary": str(parsed.get("technical_summary", "")),
                "bullet_points": list(parsed.get("bullet_points", [])),
                "key_takeaways": list(parsed.get("key_takeaways", [])),
            }
            provider = "llm"
        else:
            selected = ranked_sentences(context, limit=8)
            summary = {
                "executive_summary": " ".join(selected[:2]),
                "technical_summary": " ".join(selected[2:5] or selected[:3]),
                "bullet_points": selected[:6],
                "key_takeaways": selected[-3:] if selected else [],
            }
            provider = "extractive-local"
        return {
            "document_id": document_id,
            "document_name": document["name"],
            "provider": provider,
            **summary,
        }

    async def compare(
        self,
        document_ids: list[str],
        focus: str | None = None,
    ) -> dict[str, Any]:
        documents = [self._require_processed_document(item) for item in document_ids]
        comparison_focus = focus or (
            "methodologies advantages disadvantages similarities differences "
            "conclusions implementation approaches"
        )
        evidence: list[dict[str, Any]] = []
        for document_id in document_ids:
            evidence.extend(
                self.vector_index.search(
                    comparison_focus,
                    mode=SearchMode.HYBRID,
                    top_k=5,
                    document_ids=[document_id],
                )
            )

        context = "\n\n".join(
            f"[{item['document_name']}, p. {item['page_number']}] {item['text']}"
            for item in evidence
        )[:50_000]
        system_prompt = (
            "Compare only the supplied document evidence. Explicitly cover methodologies, "
            "similarities, differences, advantages or disadvantages, conclusions, and "
            "implementation approaches when supported. Mark unsupported dimensions as "
            "'Not stated in the retrieved evidence'. Cite claims as [document, p. N]."
        )
        generated = await self.llm.complete(
            system_prompt,
            f"Comparison focus: {comparison_focus}\n\nEvidence:\n{context}",
        )
        if generated:
            comparison = generated
            provider = "llm"
        else:
            comparison = self._local_comparison(documents, evidence, comparison_focus)
            provider = "extractive-local"

        citations = []
        seen: set[tuple[str, int]] = set()
        for item in evidence:
            key = (item["document_id"], item["page_number"])
            if key not in seen:
                seen.add(key)
                citations.append(
                    {
                        "document_id": item["document_id"],
                        "document_name": item["document_name"],
                        "page_number": item["page_number"],
                    }
                )
        return {
            "document_ids": document_ids,
            "focus": focus,
            "provider": provider,
            "comparison": comparison,
            "citations": citations,
        }

    @staticmethod
    def _local_comparison(
        documents: list[dict[str, Any]],
        evidence: list[dict[str, Any]],
        focus: str,
    ) -> str:
        sections = ["Evidence by document:"]
        terms_by_document: list[set[str]] = []
        for document in documents:
            matching = [
                item for item in evidence if item["document_id"] == document["id"]
            ]
            text = " ".join(item["text"] for item in matching)
            selected = ranked_sentences(text, focus, limit=3)
            if not selected:
                sections.append(f"\n{document['name']}: No relevant evidence retrieved.")
                terms_by_document.append(set())
                continue
            bullets = []
            for sentence in selected:
                source = next(
                    (
                        item
                        for item in matching
                        if sentence[:60].lower() in item["text"].lower()
                    ),
                    matching[0],
                )
                bullets.append(
                    f"- {sentence} [{document['name']}, p. {source['page_number']}]"
                )
            sections.append(f"\n{document['name']}:\n" + "\n".join(bullets))
            frequent = Counter(words(text))
            terms_by_document.append({term for term, _ in frequent.most_common(20)})

        common = set.intersection(*terms_by_document) if terms_by_document else set()
        common.discard("document")
        if common:
            sections.append(
                "\nShared themes: " + ", ".join(sorted(common)[:8]) + "."
            )
        sections.append(
            "\nDifferences: The evidence above is presented separately because a local "
            "extractive comparison does not infer unstated relationships."
        )
        return "\n".join(sections)
