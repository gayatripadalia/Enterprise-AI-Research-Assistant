from __future__ import annotations

import re
from collections import Counter

_SENTENCE_SPLIT = re.compile(r"(?<=[.!?])\s+|\n+")
_WORD = re.compile(r"[a-zA-Z][a-zA-Z0-9_-]+")
_STOP_WORDS = {
    "about",
    "after",
    "also",
    "and",
    "are",
    "because",
    "been",
    "before",
    "being",
    "between",
    "could",
    "does",
    "from",
    "have",
    "into",
    "more",
    "most",
    "other",
    "should",
    "that",
    "their",
    "there",
    "these",
    "they",
    "this",
    "through",
    "using",
    "were",
    "what",
    "when",
    "where",
    "which",
    "while",
    "with",
    "would",
}


def words(text: str) -> list[str]:
    return [
        token
        for token in (match.group(0).lower() for match in _WORD.finditer(text))
        if len(token) > 2 and token not in _STOP_WORDS
    ]


def sentences(text: str) -> list[str]:
    return [
        sentence.strip()
        for sentence in _SENTENCE_SPLIT.split(text)
        if 35 <= len(sentence.strip()) <= 700
        and len(_WORD.findall(sentence)) >= 6
    ]


def ranked_sentences(text: str, query: str = "", limit: int = 6) -> list[str]:
    candidates = sentences(text)
    if not candidates:
        return [text[:700].strip()] if text.strip() else []

    corpus_frequency = Counter(words(text))
    query_terms = set(words(query))
    scored: list[tuple[float, int, str]] = []
    for index, sentence in enumerate(candidates):
        sentence_terms = words(sentence)
        if not sentence_terms:
            continue
        frequency_score = sum(corpus_frequency[word] for word in set(sentence_terms))
        query_score = len(set(sentence_terms) & query_terms) * 5
        length_factor = min(len(sentence_terms), 35) / 35
        scored.append((frequency_score * length_factor + query_score, index, sentence))

    selected = sorted(scored, key=lambda item: (-item[0], item[1]))[:limit]
    return [item[2] for item in sorted(selected, key=lambda item: item[1])]
