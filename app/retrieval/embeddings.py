"""Embedding providers and in-memory cosine search for retrieval evaluation.

Two providers are included:

* ``HashedTfidfEmbedder`` is deterministic, offline, and dependency-free. It is
  the default for unit tests and reproducible local experiments.
* ``GeminiEmbedder`` calls the configured Gemini embedding model. Live use is
  explicit in the evaluation CLI (``--embeddings gemini --live``).

The retrieval evaluator ranks vectors in memory. This is not pgvector; the
report includes a read-only PostgreSQL extension probe so the actual pgvector
availability is documented rather than assumed.
"""

from __future__ import annotations

import hashlib
import math
import os
import re
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Protocol

_TOKEN_RE = re.compile(r"[a-z0-9]+")
_NUMBER_WORDS = {
    "zero": "0",
    "one": "1",
    "two": "2",
    "three": "3",
    "four": "4",
    "five": "5",
    "six": "6",
    "seven": "7",
    "eight": "8",
    "nine": "9",
    "ten": "10",
}


class EmbeddingError(RuntimeError):
    """An embedding provider could not produce vectors."""


class EmbeddingProvider(Protocol):
    """Minimal interface shared by local and live embedding providers."""

    label: str

    def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
        """Embed a corpus of property documents."""
        ...

    def embed_query(self, text: str) -> list[float]:
        """Embed one search query."""
        ...


class HashedTfidfEmbedder:
    """Deterministic hashed TF-IDF vectors over words and word bigrams."""

    def __init__(self, *, dimension: int = 512) -> None:
        if dimension <= 0:
            raise ValueError("dimension must be positive")
        self.dimension = dimension
        self.label = f"local-hashed-tfidf-{dimension}"
        self._idf: dict[str, float] = {}
        self._corpus_size = 0

    def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
        token_lists = [_tokenize(text) for text in texts]
        self._corpus_size = len(token_lists)
        document_frequency: Counter[str] = Counter()
        for tokens in token_lists:
            document_frequency.update(set(tokens))

        n = self._corpus_size
        self._idf = {
            token: math.log((n + 1) / (frequency + 1)) + 1.0
            for token, frequency in document_frequency.items()
        }
        return [self._vector(tokens) for tokens in token_lists]

    def embed_query(self, text: str) -> list[float]:
        return self._vector(_tokenize(text))

    def _vector(self, tokens: Sequence[str]) -> list[float]:
        if not tokens:
            return [0.0] * self.dimension

        vector = [0.0] * self.dimension
        counts = Counter(tokens)
        unseen_idf = math.log(self._corpus_size + 2.0)
        for token, count in counts.items():
            idf = self._idf.get(token, unseen_idf)
            weight = (1.0 + math.log(count)) * idf
            digest = hashlib.blake2b(
                token.encode("utf-8"), digest_size=8
            ).digest()
            hashed = int.from_bytes(digest, "big")
            bucket = hashed % self.dimension
            sign = 1.0 if ((hashed // self.dimension) % 2 == 0) else -1.0
            vector[bucket] += sign * weight
        return normalize_vector(vector)


class GeminiEmbedder:
    """Gemini embedding adapter using the official ``google-genai`` SDK."""

    def __init__(
        self,
        *,
        model: str = "gemini-embedding-001",
        api_key: str | None = None,
        output_dimensionality: int | None = 768,
        timeout_seconds: float = 30.0,
        batch_size: int = 20,
        client: Any | None = None,
    ) -> None:
        if output_dimensionality is not None and output_dimensionality <= 0:
            raise ValueError("output_dimensionality must be positive or None")
        if timeout_seconds <= 0:
            raise ValueError("timeout_seconds must be positive")
        if batch_size <= 0:
            raise ValueError("batch_size must be positive")

        self.model = model
        self.output_dimensionality = output_dimensionality
        self.timeout_seconds = timeout_seconds
        self.batch_size = batch_size
        self.label = (
            f"gemini:{model}:{output_dimensionality}"
            if output_dimensionality is not None
            else f"gemini:{model}:default"
        )

        if client is None:
            resolved_key = api_key or os.getenv("LLM_API_KEY")
            if not resolved_key:
                raise EmbeddingError("LLM_API_KEY is not set.")
            from google import genai

            client = genai.Client(api_key=resolved_key)
        self._client = client

    def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
        return self._embed(texts, task_type="RETRIEVAL_DOCUMENT")

    def embed_query(self, text: str) -> list[float]:
        return self._embed([text], task_type="RETRIEVAL_QUERY")[0]

    def _embed(self, texts: Sequence[str], *, task_type: str) -> list[list[float]]:
        if not texts:
            return []

        from google.genai import types

        config_kwargs: dict[str, Any] = {
            "task_type": task_type,
            "http_options": types.HttpOptions(
                timeout=max(1, int(self.timeout_seconds * 1000))
            ),
        }
        if self.output_dimensionality is not None:
            config_kwargs["output_dimensionality"] = self.output_dimensionality
        config = types.EmbedContentConfig(**config_kwargs)

        vectors: list[list[float]] = []
        for start in range(0, len(texts), self.batch_size):
            batch = list(texts[start : start + self.batch_size])
            try:
                response = self._client.models.embed_content(
                    model=self.model,
                    contents=batch,
                    config=config,
                )
            except Exception as exc:  # Provider/network errors become safe errors.
                raise EmbeddingError(
                    f"Gemini embedding request failed: {type(exc).__name__}"
                ) from exc

            embeddings = getattr(response, "embeddings", None)
            if not isinstance(embeddings, list) or len(embeddings) != len(batch):
                raise EmbeddingError(
                    "Gemini embedding response count did not match input count"
                )
            for item in embeddings:
                values = getattr(item, "values", None)
                if not values:
                    raise EmbeddingError("Gemini returned an empty embedding")
                vectors.append([float(value) for value in values])
        return vectors


def tokenize(text: str) -> list[str]:
    """Normalize text into lowercase words and word bigrams."""
    normalized = text.casefold().replace("’", "'")
    words: list[str] = []
    for raw_token in _TOKEN_RE.findall(normalized):
        token = _NUMBER_WORDS.get(raw_token, raw_token)
        if len(token) > 4 and token.endswith("ies"):
            token = token[:-3] + "y"
        elif (
            len(token) > 3
            and token.endswith("s")
            and not token.endswith("ss")
        ):
            token = token[:-1]
        words.append(token)
    bigrams = [f"{left}_{right}" for left, right in zip(words, words[1:])]
    return words + bigrams


def _tokenize(text: str) -> list[str]:
    return tokenize(text)


def normalize_vector(vector: Sequence[float]) -> list[float]:
    norm_squared = sum(float(value) * float(value) for value in vector)
    if norm_squared == 0.0:
        return [0.0 for _ in vector]
    norm = math.sqrt(norm_squared)
    return [float(value) / norm for value in vector]


def cosine_similarity(left: Sequence[float], right: Sequence[float]) -> float:
    if len(left) != len(right):
        raise ValueError("vectors must have the same dimension")
    left_norm = normalize_vector(left)
    right_norm = normalize_vector(right)
    return sum(a * b for a, b in zip(left_norm, right_norm))


@dataclass(frozen=True)
class VectorSearchHit:
    property_id: int
    score: float


class InMemoryVectorIndex:
    """Cosine similarity search over a small in-memory property vector set."""

    def __init__(self, vectors: Mapping[int, Sequence[float]]) -> None:
        normalized = {
            int(property_id): normalize_vector(vector)
            for property_id, vector in vectors.items()
        }
        dimensions = {len(vector) for vector in normalized.values()}
        if len(dimensions) > 1:
            raise ValueError("all vectors must have the same dimension")
        self._dimension = next(iter(dimensions), None)
        self._items = tuple(sorted(normalized.items()))

    @property
    def dimension(self) -> int | None:
        return self._dimension

    @property
    def property_ids(self) -> tuple[int, ...]:
        return tuple(property_id for property_id, _ in self._items)

    def score_all(
        self,
        query_vector: Sequence[float],
        *,
        candidate_ids: set[int] | None = None,
    ) -> list[VectorSearchHit]:
        """Score all eligible vectors without applying a top-k or threshold."""
        if self._dimension is not None and len(query_vector) != self._dimension:
            raise ValueError(
                f"query vector dimension {len(query_vector)} does not match "
                f"index dimension {self._dimension}"
            )
        query = normalize_vector(query_vector)
        if not any(value != 0.0 for value in query):
            # A zero query vector has no meaningful similarity to any
            # property. Returning arbitrary id-ordered ties would be a false
            # match, so abstain instead.
            return []
        scored: list[VectorSearchHit] = []
        for property_id, vector in self._items:
            if candidate_ids is not None and property_id not in candidate_ids:
                continue
            score = sum(a * b for a, b in zip(query, vector))
            scored.append(VectorSearchHit(property_id=property_id, score=score))
        scored.sort(key=lambda hit: (-hit.score, hit.property_id))
        return scored

    def search(
        self,
        query_vector: Sequence[float],
        k: int,
        *,
        candidate_ids: set[int] | None = None,
        min_score: float | None = None,
    ) -> list[VectorSearchHit]:
        """Return top-k hits, optionally gated by a minimum cosine score."""
        if k <= 0:
            return []
        hits = self.score_all(query_vector, candidate_ids=candidate_ids)
        if min_score is not None:
            hits = [hit for hit in hits if hit.score >= min_score]
        return hits[:k]
