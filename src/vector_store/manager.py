from __future__ import annotations

import math
import re
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from threading import RLock
from typing import Any

import joblib
import numpy as np
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.preprocessing import normalize

from src.database.models import SearchMode
from src.database.repository import Repository

_TOKEN_PATTERN = re.compile(r"[a-zA-Z0-9][a-zA-Z0-9_-]+")


def _tokens(text: str) -> list[str]:
    return _TOKEN_PATTERN.findall(text.lower())


@dataclass
class IndexSnapshot:
    chunks: list[dict[str, Any]]
    vectorizer: TfidfVectorizer
    reducer: TruncatedSVD | None
    semantic_matrix: Any


class VectorIndexManager:
    """Persisted LSA embeddings plus BM25 keyword scores and weighted hybrid retrieval."""

    def __init__(self, repository: Repository, index_dir: Path):
        self.repository = repository
        self.index_dir = Path(index_dir)
        self.index_path = self.index_dir / "index.joblib"
        self._snapshot: IndexSnapshot | None = None
        self._lock = RLock()

    def load_or_rebuild(self) -> None:
        with self._lock:
            if self.index_path.exists():
                try:
                    self._snapshot = joblib.load(self.index_path)
                    return
                except Exception:
                    self._snapshot = None
            self.rebuild()

    def rebuild(self) -> int:
        with self._lock:
            chunks = self.repository.get_chunks()
            self.index_dir.mkdir(parents=True, exist_ok=True)
            if not chunks:
                self._snapshot = None
                self.index_path.unlink(missing_ok=True)
                return 0

            texts = [chunk["text"] for chunk in chunks]
            vectorizer = TfidfVectorizer(
                stop_words="english",
                ngram_range=(1, 2),
                max_features=30_000,
                sublinear_tf=True,
            )
            try:
                sparse_matrix = vectorizer.fit_transform(texts)
            except ValueError:
                vectorizer = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5))
                sparse_matrix = vectorizer.fit_transform(texts)

            reducer: TruncatedSVD | None = None
            if sparse_matrix.shape[0] >= 3 and sparse_matrix.shape[1] >= 3:
                component_count = min(
                    128, sparse_matrix.shape[0] - 1, sparse_matrix.shape[1] - 1
                )
                reducer = TruncatedSVD(
                    n_components=component_count, n_iter=7, random_state=42
                )
                semantic_matrix = normalize(reducer.fit_transform(sparse_matrix))
            else:
                semantic_matrix = normalize(sparse_matrix)

            self._snapshot = IndexSnapshot(
                chunks=chunks,
                vectorizer=vectorizer,
                reducer=reducer,
                semantic_matrix=semantic_matrix,
            )
            temporary_path = self.index_path.with_suffix(".tmp")
            joblib.dump(self._snapshot, temporary_path)
            temporary_path.replace(self.index_path)
            return len(chunks)

    @staticmethod
    def _bm25_scores(query: str, texts: list[str]) -> np.ndarray:
        query_terms = _tokens(query)
        if not query_terms or not texts:
            return np.zeros(len(texts), dtype=float)

        tokenized = [_tokens(text) for text in texts]
        average_length = sum(map(len, tokenized)) / max(len(tokenized), 1)
        document_frequency = Counter(
            term for terms in tokenized for term in set(terms)
        )
        scores = np.zeros(len(texts), dtype=float)
        k1, b = 1.5, 0.75
        count = len(texts)

        for index, terms in enumerate(tokenized):
            frequencies = Counter(terms)
            length = len(terms)
            for term in query_terms:
                frequency = frequencies.get(term, 0)
                if not frequency:
                    continue
                df = document_frequency.get(term, 0)
                idf = math.log(1 + (count - df + 0.5) / (df + 0.5))
                denominator = frequency + k1 * (
                    1 - b + b * length / max(average_length, 1)
                )
                scores[index] += idf * frequency * (k1 + 1) / denominator

        maximum = float(scores.max(initial=0))
        return scores / maximum if maximum > 0 else scores

    def _semantic_scores(self, query: str, snapshot: IndexSnapshot) -> np.ndarray:
        query_vector = snapshot.vectorizer.transform([query])
        if snapshot.reducer is not None:
            query_embedding = normalize(snapshot.reducer.transform(query_vector))
            return np.asarray(snapshot.semantic_matrix @ query_embedding.T).ravel()
        return cosine_similarity(snapshot.semantic_matrix, query_vector).ravel()

    def search(
        self,
        query: str,
        *,
        mode: SearchMode | str = SearchMode.HYBRID,
        top_k: int = 4,
        document_ids: list[str] | None = None,
    ) -> list[dict[str, Any]]:
        if isinstance(mode, str):
            mode = SearchMode(mode)
        with self._lock:
            if self._snapshot is None:
                self.load_or_rebuild()
            snapshot = self._snapshot
            if snapshot is None:
                return []

            allowed_ids = None if document_ids is None else set(document_ids)
            selected_indices = [
                index
                for index, chunk in enumerate(snapshot.chunks)
                if allowed_ids is None or chunk["document_id"] in allowed_ids
            ]
            if not selected_indices:
                return []

            semantic_all = self._semantic_scores(query, snapshot)
            selected_texts = [snapshot.chunks[index]["text"] for index in selected_indices]
            keyword_selected = self._bm25_scores(query, selected_texts)
            semantic_selected = np.asarray(
                [semantic_all[index] for index in selected_indices], dtype=float
            )
            semantic_selected = np.clip(semantic_selected, 0, 1)

            if mode is SearchMode.SEMANTIC:
                final_scores = semantic_selected
            elif mode is SearchMode.KEYWORD:
                final_scores = keyword_selected
            else:
                final_scores = 0.65 * semantic_selected + 0.35 * keyword_selected

            ranked = np.argsort(-final_scores, kind="stable")[:top_k]
            results: list[dict[str, Any]] = []
            for rank in ranked:
                score = float(final_scores[rank])
                if score <= 0:
                    continue
                chunk = dict(snapshot.chunks[selected_indices[int(rank)]])
                chunk.update(
                    {
                        "score": round(score, 4),
                        "semantic_score": round(float(semantic_selected[rank]), 4),
                        "keyword_score": round(float(keyword_selected[rank]), 4),
                    }
                )
                results.append(chunk)
            return results
