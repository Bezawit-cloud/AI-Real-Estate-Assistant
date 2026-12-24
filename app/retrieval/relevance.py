"""Evidence-based relevance gating for semantic and hybrid retrieval.

The gate has two layers:

1. Every descriptive term extracted from the query must exist somewhere in the
   available property corpus. If a term is absent from the corpus, the listing
   data cannot verify that requirement, so the result is
   ``insufficient_evidence`` rather than ``no_match``.
2. A candidate property must satisfy all structured constraints, contain all
   descriptive terms in its searchable listing text, and clear the calibrated
   cosine similarity threshold.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping, Sequence

from app.retrieval.embeddings import tokenize

# Words that describe a search shape or are too generic to be evidence of a
# specific listing feature. Structured values (area, type, price, bedrooms)
# are already enforced by SQL filters.
_QUERY_STOPWORDS = frozenset(
    """
    a an the and or of to for in on at by with from as is are be been being
    this that these those find show me please looking look need want i you we
    they it its my our your their there here any all only very good new nice
    great suitable under over between below above near around max min maximum
    minimum budget price etb birr month year total per sale rent rental buy
    purchase available reserved sold rented property properties listing
    listings home house apartment apartments land commercial unit units
    building space spaces area areas shape customer
    bedroom bedrooms bed beds bathroom bathrooms bath sqm square meter meters
    private backup
    """.split()
)


def _normalized_words(text: str) -> list[str]:
    return [token for token in tokenize(text) if "_" not in token]


def property_evidence_tokens(record: Mapping[str, Any]) -> frozenset[str]:
    """Return the canonical word set for one property record's evidence."""
    parts: list[str] = []
    title = str(record.get("title") or "")
    if "|" in title:
        title = title.split("|", 1)[1]
    parts.append(title)
    for key in ("listing_type", "property_type", "area", "description"):
        value = record.get(key)
        if value:
            parts.append(str(value))
    amenities = record.get("amenities")
    if isinstance(amenities, (list, tuple, set)):
        parts.extend(str(item) for item in amenities)
    elif isinstance(amenities, str):
        parts.append(amenities)
    if record.get("furnished") is True:
        parts.append("furnished")
    elif record.get("furnished") is False:
        parts.append("unfurnished")
    tokens: set[str] = set()
    for part in parts:
        tokens.update(_normalized_words(part))
    return frozenset(tokens)


def extract_descriptive_terms(query: str) -> tuple[str, ...]:
    """Extract normalized descriptive requirement terms from a query.

    Terms are sorted and de-duplicated for deterministic reporting.
    """
    terms = {
        token
        for token in _normalized_words(query)
        if token not in _QUERY_STOPWORDS
        and not token.isdigit()
        and len(token) > 1
    }
    return tuple(sorted(terms))


def corpus_evidence_tokens(
    documents: Mapping[int, frozenset[str]] | Sequence[frozenset[str]],
) -> frozenset[str]:
    values = documents.values() if isinstance(documents, Mapping) else documents
    tokens: set[str] = set()
    for document in values:
        tokens.update(document)
    return frozenset(tokens)


def missing_corpus_terms(
    terms: Sequence[str],
    documents: Mapping[int, frozenset[str]] | Sequence[frozenset[str]],
) -> tuple[str, ...]:
    """Descriptive terms that no property listing mentions."""
    corpus = corpus_evidence_tokens(documents)
    return tuple(term for term in terms if term not in corpus)


def property_matches_evidence(
    terms: Sequence[str],
    document_tokens: frozenset[str],
) -> bool:
    """True when the listing text contains every descriptive query term."""
    return all(term in document_tokens for term in terms)


@dataclass(frozen=True)
class RelevancePolicy:
    """Evidence and score thresholds applied to semantic/hybrid candidates."""

    min_score: float
    evidence_terms: tuple[str, ...]
    corpus_terms: frozenset[str]
    semantic_enabled: bool = True

    def missing_terms(self) -> tuple[str, ...]:
        return tuple(
            term for term in self.evidence_terms if term not in self.corpus_terms
        )

    def accepts_evidence(
        self,
        property_id: int,
        document_tokens: Mapping[int, frozenset[str]],
    ) -> bool:
        tokens = document_tokens.get(property_id)
        if tokens is None:
            return False
        return property_matches_evidence(self.evidence_terms, tokens)

    def accepts_score(self, score: float) -> bool:
        return score >= self.min_score
