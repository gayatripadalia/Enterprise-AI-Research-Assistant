from __future__ import annotations

import re
import uuid
from typing import Any

from config.settings import Settings
from src.database.models import SearchMode
from src.database.repository import Repository
from src.vector_store.manager import VectorIndexManager

from .llm import LLMClient
from .text_utils import sentences, words

INSUFFICIENT_ANSWER = "I cannot determine the answer from the provided documents."
_FOLLOW_UP = re.compile(
    r"\b(it|its|they|their|them|this|that|these|those|former|latter)\b",
    re.IGNORECASE,
)


class QuestionAnsweringService:
    def __init__(
        self,
        repository: Repository,
        vector_index: VectorIndexManager,
        llm: LLMClient,
        settings: Settings,
    ):
        self.repository = repository
        self.vector_index = vector_index
        self.llm = llm
        self.settings = settings

    @staticmethod
    def _context_block(results: list[dict[str, Any]]) -> str:
        return "\n\n".join(
            (
                f"[S{index}] Document: {result['document_name']} | "
                f"Page: {result['page_number']}\n{result['text']}"
            )
            for index, result in enumerate(results, start=1)
        )

    @staticmethod
    def _citations(results: list[dict[str, Any]]) -> list[dict[str, Any]]:
        seen: set[tuple[str, int]] = set()
        citations = []
        for result in results:
            key = (result["document_id"], result["page_number"])
            if key in seen:
                continue
            seen.add(key)
            citations.append(
                {
                    "document_id": result["document_id"],
                    "document_name": result["document_name"],
                    "page_number": result["page_number"],
                }
            )
        return citations

    @staticmethod
    def _local_answer(
        query: str, results: list[dict[str, Any]]
    ) -> tuple[str, list[dict[str, Any]]]:
        query_terms = set(words(query))
        candidates: list[tuple[float, int, str, dict[str, Any]]] = []
        for result in results:
            for sentence_rank, sentence in enumerate(sentences(result["text"])):
                sentence_terms = set(words(sentence))
                overlap = len(query_terms & sentence_terms)
                if overlap == 0:
                    continue
                score = overlap / max(len(query_terms), 1)
                score += result["score"] * 0.5
                candidates.append((score, sentence_rank, sentence, result))

        if not candidates:
            return INSUFFICIENT_ANSWER, []

        chosen = sorted(candidates, key=lambda item: (-item[0], item[1]))[:3]
        statements = []
        used_sentences: set[str] = set()
        used_results: list[dict[str, Any]] = []
        for _, _, sentence, result in chosen:
            normalized = sentence.lower()
            if normalized in used_sentences:
                continue
            used_sentences.add(normalized)
            statements.append(
                f"{sentence} [{result['document_name']}, p. {result['page_number']}]"
            )
            used_results.append(result)
        if not statements:
            return INSUFFICIENT_ANSWER, []
        return " ".join(statements), used_results

    @staticmethod
    def _llm_citation_results(
        answer: str, results: list[dict[str, Any]]
    ) -> list[dict[str, Any]]:
        source_numbers = {
            int(match) for match in re.findall(r"\[S(\d+)\]", answer, re.IGNORECASE)
        }
        return [
            result
            for index, result in enumerate(results, start=1)
            if index in source_numbers
        ]

    async def answer(
        self,
        *,
        query: str,
        session_id: str | None,
        document_ids: list[str] | None,
        top_k: int,
        mode: SearchMode = SearchMode.HYBRID,
        user_id: str | None = None,
    ) -> dict[str, Any]:
        active_session = session_id or str(uuid.uuid4())
        history = self.repository.get_messages(
            active_session,
            limit=8,
            user_id=user_id,
        )
        retrieval_query = query
        if _FOLLOW_UP.search(query) and history:
            recent_context = " ".join(message["content"] for message in history[-2:])
            retrieval_query = f"{query}\nPrevious conversational context: {recent_context}"

        self.repository.add_message(active_session, "user", query, user_id)
        results = self.vector_index.search(
            retrieval_query,
            mode=mode,
            top_k=top_k,
            document_ids=document_ids,
        )
        top_score = results[0]["score"] if results else 0.0

        if not results or top_score < self.settings.min_answer_confidence:
            answer = INSUFFICIENT_ANSWER
            citation_results: list[dict[str, Any]] = []
        else:
            history_block = "\n".join(
                f"{message['role']}: {message['content']}" for message in history
            )
            system_prompt = (
            "You are a research assistant. Answer only from the supplied sources. "
            f"If evidence is insufficient, reply exactly: {INSUFFICIENT_ANSWER} "
            "Cite every material claim with source labels such as [S1]. Never use "
            "outside knowledge and never invent a page number."
            )
            user_prompt = (
                f"Conversation history:\n{history_block or '(none)'}\n\n"
                f"Sources:\n{self._context_block(results)}\n\nQuestion: {query}"
            )
            generated = await self.llm.complete(system_prompt, user_prompt)
            if generated:
                answer = generated
                citation_results = self._llm_citation_results(answer, results)
            else:
                answer, citation_results = self._local_answer(query, results)

        citations = self._citations(citation_results)
        confidence = round(top_score, 4)
        self.repository.add_message(active_session, "assistant", answer, user_id)
        self.repository.record_query(
            session_id=active_session,
            query=query,
            search_mode=mode.value,
            answer_available=answer != INSUFFICIENT_ANSWER,
            top_score=top_score,
            document_ids=[result["document_id"] for result in results],
            user_id=user_id,
        )
        return {
            "session_id": active_session,
            "answer": answer,
            "citations": citations,
            "retrieved_context": [
                {
                    "chunk_id": result["id"],
                    "document_id": result["document_id"],
                    "document_name": result["document_name"],
                    "page_number": result["page_number"],
                    "text": result["text"],
                    "score": result["score"],
                }
                for result in results
            ],
            "confidence_score": confidence,
        }
