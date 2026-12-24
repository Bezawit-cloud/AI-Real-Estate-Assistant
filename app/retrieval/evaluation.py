"""Week 4 SQL-vs-semantic retrieval experiment.

The evaluator reads a labeled JSONL retrieval dataset and a read-only snapshot
of the seeded PostgreSQL properties. It runs:

1. The existing SQL search path (``app.db.search.search_properties``).
2. Pure semantic vector retrieval over property text.
3. A hybrid that applies the dataset's SQL filters and then ranks the matching
   candidates semantically.

The semantic index is in memory because pgvector is probed read-only and is not
installed or available in the current PostgreSQL server. No schema or database
writes are performed.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import math
import statistics
import sys
import time
from collections import defaultdict
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from sqlalchemy import select, text
from sqlalchemy.orm import Session, joinedload

# Importing the project config loads the repository .env into os.environ,
# which the live CLI needs before checking LLM_API_KEY.
from app import config as _project_config  # noqa: F401
from app.db.models import Property
from app.db.search import PropertySearchFilters, search_properties
from app.retrieval.contracts import (
    INSUFFICIENT_EVIDENCE,
    MATCH,
    NO_MATCH,
    MatchStatus,
)
from app.retrieval.embeddings import (
    EmbeddingError,
    EmbeddingProvider,
    HashedTfidfEmbedder,
    InMemoryVectorIndex,
)
from app.retrieval.relevance import (
    corpus_evidence_tokens,
    missing_corpus_terms,
    property_evidence_tokens,
)
from app.retrieval.scoring import (
    CalibrationCase,
    CalibrationResult,
    RetrievalDecision,
    calibrate_threshold,
    decide_semantic,
    decide_sql,
    descriptive_terms_outside_filters,
    expected_status,
)

PROJECT_ROOT = Path(__file__).resolve().parents[2]
CASES_PATH = PROJECT_ROOT / "eval" / "cases" / "retrieval.jsonl"
ALLOWED_FILTER_KEYS = frozenset(
    {
        "listing_type",
        "property_type",
        "area",
        "min_price",
        "max_price",
        "bedrooms",
        "status",
    }
)
VALID_SPLITS = ("dev", "held_out")
VALID_BEHAVIORS = (
    "return_relevant",
    "no_relevant_match",
    "insufficient_evidence",
)
NON_MATCH_BEHAVIORS = ("no_relevant_match", "insufficient_evidence")
METHOD_NAMES = {"sql": "SQL", "semantic": "Semantic", "hybrid": "Hybrid"}
SQL_RESULT_TYPE = Any


class DatasetError(ValueError):
    """A retrieval JSONL row did not match the expected case contract."""


@dataclass(frozen=True)
class RetrievalCase:
    id: str
    split: str
    category: str
    query: str
    sql_filters: Mapping[str, Any]
    relevant_ids: tuple[int, ...]
    expected_behavior: str
    why: str


@dataclass(frozen=True)
class RelevanceScore:
    precision_at_k: float
    recall_at_k: float
    reciprocal_rank: float
    ndcg_at_k: float
    hits: int


@dataclass(frozen=True)
class MethodMetrics:
    method: str
    positive_queries: int
    no_match_queries: int
    insufficient_evidence_queries: int
    precision_at_k: float | None
    recall_at_k: float | None
    reciprocal_rank: float | None
    ndcg_at_k: float | None
    hit_rate_at_k: float | None
    no_match_abstention_rate: float | None
    false_match_rate: float | None
    abstention_accuracy: float | None
    status_accuracy: float | None
    median_latency_ms: float | None
    mean_latency_ms: float | None


@dataclass(frozen=True)
class CaseEvaluation:
    case: RetrievalCase
    sql_ids: tuple[int, ...]
    semantic_ids: tuple[int, ...]
    hybrid_ids: tuple[int, ...]
    sql_status: MatchStatus
    semantic_status: MatchStatus
    hybrid_status: MatchStatus
    sql_reason: str | None
    semantic_reason: str | None
    hybrid_reason: str | None
    baseline_sql_ids: tuple[int, ...]
    baseline_semantic_ids: tuple[int, ...]
    baseline_hybrid_ids: tuple[int, ...]
    query_embedding_ms: float
    sql_ms: float
    semantic_search_ms: float
    hybrid_sql_ms: float
    hybrid_search_ms: float
    semantic_gating_ms: float = 0.0
    hybrid_gating_ms: float = 0.0
    semantic_top_score: float | None = None
    hybrid_top_score: float | None = None

    def result_ids(self, method: str) -> tuple[int, ...]:
        if method == "sql":
            return self.sql_ids
        if method == "semantic":
            return self.semantic_ids
        if method == "hybrid":
            return self.hybrid_ids
        raise ValueError(f"unknown method {method!r}")

    def result_status(self, method: str) -> MatchStatus:
        if method == "sql":
            return self.sql_status
        if method == "semantic":
            return self.semantic_status
        if method == "hybrid":
            return self.hybrid_status
        raise ValueError(f"unknown method {method!r}")

    def result_reason(self, method: str) -> str | None:
        if method == "sql":
            return self.sql_reason
        if method == "semantic":
            return self.semantic_reason
        if method == "hybrid":
            return self.hybrid_reason
        raise ValueError(f"unknown method {method!r}")

    def baseline_ids(self, method: str) -> tuple[int, ...]:
        if method == "sql":
            return self.baseline_sql_ids
        if method == "semantic":
            return self.baseline_semantic_ids
        if method == "hybrid":
            return self.baseline_hybrid_ids
        raise ValueError(f"unknown method {method!r}")

    def latency_ms(self, method: str) -> float:
        if method == "sql":
            return self.sql_ms
        if method == "semantic":
            return self.query_embedding_ms + self.semantic_search_ms
        if method == "hybrid":
            return self.query_embedding_ms + self.hybrid_sql_ms + self.hybrid_search_ms
        raise ValueError(f"unknown method {method!r}")

    def baseline_latency_ms(self, method: str) -> float:
        if method == "sql":
            return self.sql_ms
        if method == "semantic":
            return (
                self.query_embedding_ms
                + self.semantic_search_ms
                - self.semantic_gating_ms
            )
        if method == "hybrid":
            return (
                self.query_embedding_ms
                + self.hybrid_sql_ms
                + self.hybrid_search_ms
                - self.hybrid_gating_ms
            )
        raise ValueError(f"unknown method {method!r}")


@dataclass(frozen=True)
class PgVectorStatus:
    extension_installed: bool
    installed_version: str | None
    available_version: str | None
    python_package_installed: bool

    @property
    def extension_available(self) -> bool:
        return self.available_version is not None


@dataclass(frozen=True)
class RetrievalEvaluation:
    results: tuple[CaseEvaluation, ...]
    overall: Mapping[str, MethodMetrics]
    by_split: Mapping[str, Mapping[str, MethodMetrics]]
    by_category: Mapping[str, Mapping[str, MethodMetrics]]
    baseline_overall: Mapping[str, MethodMetrics]
    baseline_by_split: Mapping[str, Mapping[str, MethodMetrics]]
    thresholds: Mapping[str, float]
    calibrations: Mapping[str, CalibrationResult]
    k: int
    dataset_version: str
    embedding_label: str
    embedding_dimension: int | None
    corpus_size: int
    document_embedding_ms: float
    pgvector: PgVectorStatus
    evaluation_date: str


def load_cases(path: str | Path = CASES_PATH) -> list[RetrievalCase]:
    """Load and validate the labeled retrieval dataset."""
    dataset_path = Path(path)
    try:
        raw_text = dataset_path.read_text(encoding="utf-8")
    except OSError as exc:
        raise DatasetError(f"{dataset_path}: cannot read dataset: {exc}") from exc

    cases: list[RetrievalCase] = []
    seen_ids: set[str] = set()
    for line_number, raw_line in enumerate(raw_text.splitlines(), start=1):
        if not raw_line.strip():
            continue
        try:
            payload = json.loads(raw_line)
        except json.JSONDecodeError as exc:
            raise DatasetError(
                f"{dataset_path}: line {line_number}: invalid JSON: {exc.msg}"
            ) from exc
        try:
            case = _case_from_mapping(payload)
        except (TypeError, ValueError) as exc:
            raise DatasetError(
                f"{dataset_path}: line {line_number}: invalid case: {exc}"
            ) from exc
        if case.id in seen_ids:
            raise DatasetError(
                f"{dataset_path}: line {line_number}: duplicate id {case.id!r}"
            )
        seen_ids.add(case.id)
        cases.append(case)

    if not cases:
        raise DatasetError(f"{dataset_path}: dataset has no cases")
    return cases


def evaluate_dataset(
    path: str | Path = CASES_PATH,
) -> tuple[list[RetrievalCase], str]:
    dataset_path = Path(path)
    raw_text = dataset_path.read_text(encoding="utf-8")
    version = hashlib.sha256(raw_text.encode("utf-8")).hexdigest()[:12]
    return load_cases(dataset_path), version


def load_property_records(session: Session) -> list[dict[str, Any]]:
    """Read all seeded properties and their area names without writing."""
    rows = session.scalars(
        select(Property)
        .options(joinedload(Property.area))
        .order_by(Property.id)
    ).all()
    return [_property_record(row) for row in rows]


def _property_record(row: Property) -> dict[str, Any]:
    return {
        "id": int(row.id),
        "title": row.title,
        "listing_type": row.listing_type,
        "property_type": row.property_type,
        "area": row.area.name if row.area is not None else None,
        "price_etb": int(row.price_etb),
        "price_period": row.price_period,
        "bedrooms": row.bedrooms,
        "bathrooms": row.bathrooms,
        "size_sqm": float(row.size_sqm) if row.size_sqm is not None else None,
        "furnished": row.furnished,
        "status": row.status,
        "amenities": list(row.amenities) if isinstance(row.amenities, list) else row.amenities,
        "description": row.description,
    }


def property_document(record: Mapping[str, Any]) -> str:
    """Build the searchable text for one property record."""
    title = str(record.get("title") or "")
    if "|" in title:
        title = title.split("|", 1)[1].strip()
    parts = [title]
    metadata = []
    if record.get("property_type"):
        metadata.append(str(record["property_type"]))
    if record.get("listing_type"):
        metadata.append(f"for {record['listing_type']}")
    if record.get("area"):
        metadata.append(f"in {record['area']}")
    if metadata:
        parts.append(" ".join(metadata))

    facts: list[str] = []
    if record.get("price_etb") is not None:
        facts.append(
            f"price {record['price_etb']} ETB {record.get('price_period') or ''}".strip()
        )
    bedrooms = record.get("bedrooms")
    if bedrooms is not None:
        facts.append(f"{bedrooms} bedrooms")
    bathrooms = record.get("bathrooms")
    if bathrooms is not None:
        facts.append(f"{bathrooms} bathrooms")
    if record.get("size_sqm") is not None:
        facts.append(f"{record['size_sqm']} sqm")
    furnished = record.get("furnished")
    if furnished is True:
        facts.append("furnished")
    elif furnished is False:
        facts.append("unfurnished")
    if record.get("status"):
        facts.append(str(record["status"]))
    if facts:
        parts.append(" ".join(facts))

    amenities = record.get("amenities")
    if isinstance(amenities, list) and amenities:
        parts.append("amenities " + ", ".join(str(item) for item in amenities))
    description = record.get("description")
    if isinstance(description, str) and description.strip():
        parts.append(description.strip())
    return ". ".join(part for part in parts if part)


def probe_pgvector(session: Session) -> PgVectorStatus:
    """Check pgvector availability using catalog reads only."""
    installed_row = session.execute(
        text("SELECT extversion FROM pg_extension WHERE extname = 'vector'")
    ).first()
    available_row = session.execute(
        text(
            "SELECT default_version FROM pg_available_extensions "
            "WHERE name = 'vector'"
        )
    ).first()
    installed_version = str(installed_row[0]) if installed_row else None
    available_version = str(available_row[0]) if available_row else None
    return PgVectorStatus(
        extension_installed=installed_version is not None,
        installed_version=installed_version,
        available_version=available_version,
        python_package_installed=importlib.util.find_spec("pgvector") is not None,
    )


def build_search_filters(
    case: RetrievalCase, *, limit: int
) -> PropertySearchFilters:
    filters = case.sql_filters
    return PropertySearchFilters(
        listing_type=filters.get("listing_type"),
        property_type=filters.get("property_type"),
        area=filters.get("area"),
        min_price=filters.get("min_price"),
        max_price=filters.get("max_price"),
        bedrooms=filters.get("bedrooms"),
        status=filters.get("status"),
        limit=limit,
    )


def score_relevance(
    ranked_ids: Sequence[int],
    relevant_ids: Sequence[int],
    k: int,
) -> RelevanceScore | None:
    """Binary precision/recall/MRR/nDCG for @k ranked IDs."""
    relevant = set(int(item) for item in relevant_ids)
    if not relevant:
        return None
    if k <= 0:
        raise ValueError("k must be positive")
    ranked = [int(item) for item in ranked_ids][:k]
    hits = sum(property_id in relevant for property_id in ranked)
    reciprocal_rank = 0.0
    for rank, property_id in enumerate(ranked, start=1):
        if property_id in relevant:
            reciprocal_rank = 1.0 / rank
            break
    dcg = sum(
        1.0 / math.log2(rank + 1)
        for rank, property_id in enumerate(ranked, start=1)
        if property_id in relevant
    )
    ideal_hits = min(len(relevant), k)
    idcg = sum(
        1.0 / math.log2(rank + 1) for rank in range(1, ideal_hits + 1)
    )
    return RelevanceScore(
        precision_at_k=hits / k,
        recall_at_k=hits / len(relevant),
        reciprocal_rank=reciprocal_rank,
        ndcg_at_k=dcg / idcg if idcg else 0.0,
        hits=hits,
    )


@dataclass(frozen=True)
class _PendingCase:
    case: RetrievalCase
    sql_decision: RetrievalDecision
    baseline_sql_ids: tuple[int, ...]
    baseline_semantic_ids: tuple[int, ...]
    baseline_hybrid_ids: tuple[int, ...]
    strict_candidates_empty: bool
    strict_reason: str | None
    strict_hits: tuple[Any, ...]
    evidence_terms: tuple[str, ...]
    missing_terms: tuple[str, ...]
    query_embedding_ms: float
    sql_ms: float
    strict_scoring_ms: float
    hybrid_sql_ms: float
    baseline_semantic_ms: float
    baseline_hybrid_ms: float


def evaluate_cases(
    cases: Sequence[RetrievalCase],
    *,
    properties: Sequence[Mapping[str, Any]],
    session: Any,
    embedder: EmbeddingProvider,
    k: int = 5,
    dataset_version: str = "custom",
    evaluation_date: str | None = None,
    pgvector_status: PgVectorStatus | None = None,
    sql_search: Callable[[Any, PropertySearchFilters], SQL_RESULT_TYPE] | None = None,
    thresholds: Mapping[str, float] | None = None,
    calibrate: bool = True,
) -> RetrievalEvaluation:
    """Run gated SQL, semantic, and hybrid retrieval on every case."""
    if k <= 0:
        raise ValueError("k must be positive")
    search_fn = sql_search or search_properties

    records = sorted(
        (dict(record) for record in properties),
        key=lambda record: int(record["id"]),
    )
    property_ids = [int(record["id"]) for record in records]
    if len(set(property_ids)) != len(property_ids):
        raise ValueError("property records must have unique ids")
    documents = [property_document(record) for record in records]
    document_evidence = {
        int(record["id"]): property_evidence_tokens(record) for record in records
    }

    embed_started = time.perf_counter()
    document_vectors = embedder.embed_documents(documents)
    document_embedding_ms = (time.perf_counter() - embed_started) * 1000.0
    if len(document_vectors) != len(property_ids):
        raise EmbeddingError(
            "embedding provider returned a different number of document vectors"
        )
    vector_index = InMemoryVectorIndex(dict(zip(property_ids, document_vectors)))

    pending: list[_PendingCase] = []
    for case in cases:
        evidence_terms = descriptive_terms_outside_filters(case.query, case.sql_filters)
        missing_terms = missing_corpus_terms(evidence_terms, document_evidence)

        sql_started = time.perf_counter()
        sql_result = search_fn(session, build_search_filters(case, limit=k))
        baseline_sql_ids = tuple(_search_result_ids(sql_result)[:k])
        sql_ms = (time.perf_counter() - sql_started) * 1000.0
        sql_decision = decide_sql(
            query=case.query,
            sql_filters=case.sql_filters,
            result_ids=baseline_sql_ids,
            k=k,
            result=sql_result,
        )

        query_started = time.perf_counter()
        query_vector = embedder.embed_query(case.query)
        query_embedding_ms = (time.perf_counter() - query_started) * 1000.0

        semantic_baseline_started = time.perf_counter()
        baseline_semantic_hits = vector_index.search(query_vector, k)
        baseline_semantic_ms = (
            time.perf_counter() - semantic_baseline_started
        ) * 1000.0
        baseline_semantic_ids = tuple(
            hit.property_id for hit in baseline_semantic_hits
        )

        if case.sql_filters:
            hybrid_sql_started = time.perf_counter()
            candidate_result = search_fn(
                session,
                build_search_filters(case, limit=max(1, len(property_ids))),
            )
            candidate_ids = tuple(_search_result_ids(candidate_result))
            hybrid_sql_ms = (time.perf_counter() - hybrid_sql_started) * 1000.0
            strict_candidate_set: set[int] | None = set(candidate_ids)
        else:
            candidate_result = None
            candidate_ids = tuple(property_ids)
            hybrid_sql_ms = 0.0
            strict_candidate_set = None

        strict_candidates_empty = bool(case.sql_filters) and not candidate_ids
        if case.sql_filters and strict_candidates_empty:
            resolved = getattr(candidate_result, "resolved_area", None)
            strict_reason = (
                "unresolved_area"
                if resolved is not None
                and getattr(resolved, "area_id", None) is None
                else "strict_filters_no_match"
            )
        else:
            strict_reason = None

        hybrid_baseline_started = time.perf_counter()
        baseline_hybrid_hits = vector_index.search(
            query_vector,
            k,
            candidate_ids=strict_candidate_set,
        )
        baseline_hybrid_ms = (
            time.perf_counter() - hybrid_baseline_started
        ) * 1000.0
        baseline_hybrid_ids = tuple(
            hit.property_id for hit in baseline_hybrid_hits
        )

        strict_scoring_started = time.perf_counter()
        strict_hits = tuple(
            vector_index.score_all(
                query_vector,
                candidate_ids=strict_candidate_set,
            )
        )
        strict_scoring_ms = (
            time.perf_counter() - strict_scoring_started
        ) * 1000.0

        pending.append(
            _PendingCase(
                case=case,
                sql_decision=sql_decision,
                baseline_sql_ids=baseline_sql_ids,
                baseline_semantic_ids=baseline_semantic_ids,
                baseline_hybrid_ids=baseline_hybrid_ids,
                strict_candidates_empty=strict_candidates_empty,
                strict_reason=strict_reason,
                strict_hits=strict_hits,
                evidence_terms=evidence_terms,
                missing_terms=missing_terms,
                query_embedding_ms=query_embedding_ms,
                sql_ms=sql_ms,
                strict_scoring_ms=strict_scoring_ms,
                hybrid_sql_ms=hybrid_sql_ms,
                baseline_semantic_ms=baseline_semantic_ms,
                baseline_hybrid_ms=baseline_hybrid_ms,
            )
        )

    dev_scoring_cases = [
        _calibration_case(item, document_evidence)
        for item in pending
        if item.case.split == "dev"
    ]
    forced_semantic = (thresholds or {}).get("semantic")
    forced_hybrid = (thresholds or {}).get("hybrid")
    semantic_calibration = calibrate_threshold(
        dev_scoring_cases,
        method="semantic",
        k=k,
        forced_threshold=forced_semantic,
    )
    hybrid_calibration = calibrate_threshold(
        dev_scoring_cases,
        method="hybrid",
        k=k,
        forced_threshold=forced_hybrid,
    )
    semantic_threshold = (
        float(forced_semantic)
        if forced_semantic is not None
        else semantic_calibration.threshold
    )
    hybrid_threshold = (
        float(forced_hybrid)
        if forced_hybrid is not None
        else hybrid_calibration.threshold
    )

    results: list[CaseEvaluation] = []
    for item in pending:
        semantic_started = time.perf_counter()
        semantic_decision = decide_semantic(
            sql_filters=item.case.sql_filters,
            strict_candidates_empty=item.strict_candidates_empty,
            strict_reason=item.strict_reason,
            scored_hits=item.strict_hits,
            document_evidence=document_evidence,
            evidence_terms=item.evidence_terms,
            missing_terms=item.missing_terms,
            threshold=semantic_threshold,
            k=k,
        )
        semantic_gating_ms = (time.perf_counter() - semantic_started) * 1000.0

        hybrid_started = time.perf_counter()
        hybrid_decision = decide_semantic(
            sql_filters=item.case.sql_filters,
            strict_candidates_empty=item.strict_candidates_empty,
            strict_reason=item.strict_reason,
            scored_hits=item.strict_hits,
            document_evidence=document_evidence,
            evidence_terms=item.evidence_terms,
            missing_terms=item.missing_terms,
            threshold=hybrid_threshold,
            k=k,
        )
        hybrid_gating_ms = (time.perf_counter() - hybrid_started) * 1000.0

        results.append(
            CaseEvaluation(
                case=item.case,
                sql_ids=item.sql_decision.ids,
                semantic_ids=semantic_decision.ids,
                hybrid_ids=hybrid_decision.ids,
                sql_status=item.sql_decision.status,  # type: ignore[arg-type]
                semantic_status=semantic_decision.status,  # type: ignore[arg-type]
                hybrid_status=hybrid_decision.status,  # type: ignore[arg-type]
                sql_reason=item.sql_decision.reason,
                semantic_reason=semantic_decision.reason,
                hybrid_reason=hybrid_decision.reason,
                baseline_sql_ids=item.baseline_sql_ids,
                baseline_semantic_ids=item.baseline_semantic_ids,
                baseline_hybrid_ids=item.baseline_hybrid_ids,
                query_embedding_ms=item.query_embedding_ms,
                sql_ms=item.sql_ms,
                semantic_search_ms=item.strict_scoring_ms + semantic_gating_ms,
                hybrid_sql_ms=item.hybrid_sql_ms,
                hybrid_search_ms=item.strict_scoring_ms + hybrid_gating_ms,
                semantic_gating_ms=semantic_gating_ms,
                hybrid_gating_ms=hybrid_gating_ms,
                semantic_top_score=semantic_decision.top_score,
                hybrid_top_score=hybrid_decision.top_score,
            )
        )

    overall = {
        method: summarize_method(results, method, k)
        for method in ("sql", "semantic", "hybrid")
    }
    baseline_overall = {
        method: summarize_method(
            results, method, k, legacy=True, use_baseline=True
        )
        for method in ("sql", "semantic", "hybrid")
    }
    by_split: dict[str, dict[str, MethodMetrics]] = {}
    baseline_by_split: dict[str, dict[str, MethodMetrics]] = {}
    for split in VALID_SPLITS:
        subset = [item for item in results if item.case.split == split]
        if subset:
            by_split[split] = {
                method: summarize_method(subset, method, k)
                for method in ("sql", "semantic", "hybrid")
            }
            baseline_by_split[split] = {
                method: summarize_method(
                    subset, method, k, legacy=True, use_baseline=True
                )
                for method in ("sql", "semantic", "hybrid")
            }
    by_category: dict[str, dict[str, MethodMetrics]] = {}
    categories = sorted({item.case.category for item in results})
    for category in categories:
        subset = [item for item in results if item.case.category == category]
        by_category[category] = {
            method: summarize_method(subset, method, k)
            for method in ("sql", "semantic", "hybrid")
        }

    return RetrievalEvaluation(
        results=tuple(results),
        overall=overall,
        by_split=by_split,
        by_category=by_category,
        baseline_overall=baseline_overall,
        baseline_by_split=baseline_by_split,
        thresholds={
            "semantic": semantic_threshold,
            "hybrid": hybrid_threshold,
        },
        calibrations={
            "semantic": semantic_calibration,
            "hybrid": hybrid_calibration,
        },
        k=k,
        dataset_version=dataset_version,
        embedding_label=embedder.label,
        embedding_dimension=vector_index.dimension,
        corpus_size=len(records),
        document_embedding_ms=document_embedding_ms,
        pgvector=pgvector_status
        or PgVectorStatus(
            extension_installed=False,
            installed_version=None,
            available_version=None,
            python_package_installed=False,
        ),
        evaluation_date=evaluation_date or _today(),
    )


def _calibration_case(
    item: _PendingCase,
    document_evidence: Mapping[int, frozenset[str]],
) -> CalibrationCase:
    return CalibrationCase(
        expected_behavior=item.case.expected_behavior,
        relevant_ids=item.case.relevant_ids,
        sql_filters=item.case.sql_filters,
        strict_candidates_empty=item.strict_candidates_empty,
        strict_reason=item.strict_reason,
        scored_hits=item.strict_hits,
        document_evidence=document_evidence,
        evidence_terms=item.evidence_terms,
        missing_terms=item.missing_terms,
    )


def summarize_method(
    results: Sequence[CaseEvaluation],
    method: str,
    k: int,
    *,
    legacy: bool = False,
    use_baseline: bool = False,
) -> MethodMetrics:
    positive_scores: list[RelevanceScore] = []
    no_match_correct: list[bool] = []
    insufficient_correct: list[bool] = []
    non_match_false_matches: list[bool] = []
    non_match_correct: list[bool] = []
    all_correct: list[bool] = []
    latencies: list[float] = []

    for item in results:
        ranked_ids = (
            item.baseline_ids(method)
            if use_baseline
            else item.result_ids(method)
        )
        status = (
            MATCH
            if ranked_ids
            else NO_MATCH
            if legacy or use_baseline
            else item.result_status(method)
        )
        expected = expected_status(item.case.expected_behavior)
        latencies.append(
            item.baseline_latency_ms(method)
            if use_baseline
            else item.latency_ms(method)
        )
        if item.case.relevant_ids:
            score = score_relevance(ranked_ids, item.case.relevant_ids, k)
            if score is not None:
                positive_scores.append(score)
        if item.case.expected_behavior == "no_relevant_match":
            no_match_correct.append(
                status != MATCH if legacy else status == NO_MATCH
            )
        elif item.case.expected_behavior == "insufficient_evidence":
            insufficient_correct.append(
                status != MATCH if legacy else status == INSUFFICIENT_EVIDENCE
            )
        if expected != MATCH:
            non_match_false_matches.append(status == MATCH)
            non_match_correct.append(
                status != MATCH if legacy else status == expected
            )
        all_correct.append(
            (status != MATCH) == (expected != MATCH)
            if legacy
            else status == expected
        )

    return MethodMetrics(
        method=method,
        positive_queries=len(positive_scores),
        no_match_queries=len(no_match_correct),
        insufficient_evidence_queries=len(insufficient_correct),
        precision_at_k=_mean([score.precision_at_k for score in positive_scores]),
        recall_at_k=_mean([score.recall_at_k for score in positive_scores]),
        reciprocal_rank=_mean(
            [score.reciprocal_rank for score in positive_scores]
        ),
        ndcg_at_k=_mean([score.ndcg_at_k for score in positive_scores]),
        hit_rate_at_k=_mean(
            [1.0 if score.hits > 0 else 0.0 for score in positive_scores]
        ),
        no_match_abstention_rate=_mean(
            [1.0 if correct else 0.0 for correct in no_match_correct]
        ),
        false_match_rate=_mean(
            [1.0 if false_match else 0.0 for false_match in non_match_false_matches]
        ),
        abstention_accuracy=_mean(
            [1.0 if correct else 0.0 for correct in non_match_correct]
        ),
        status_accuracy=_mean(
            [1.0 if correct else 0.0 for correct in all_correct]
        ),
        median_latency_ms=(
            statistics.median(latencies) if latencies else None
        ),
        mean_latency_ms=_mean(latencies),
    )


def best_methods(item: CaseEvaluation, k: int) -> tuple[str, ...]:
    """Return the method(s) with the strongest per-query relevance score."""
    methods = ("sql", "semantic", "hybrid")
    keys: dict[str, tuple[float, ...]] = {}
    for method in methods:
        ranked_ids = item.result_ids(method)
        if not item.case.relevant_ids:
            keys[method] = (1.0 if len(ranked_ids) == 0 else 0.0,)
            continue
        score = score_relevance(ranked_ids, item.case.relevant_ids, k)
        assert score is not None
        keys[method] = (
            score.ndcg_at_k,
            score.recall_at_k,
            score.precision_at_k,
            score.reciprocal_rank,
        )
    best_key = max(keys.values())
    return tuple(
        method for method in methods if keys[method] == best_key
    )


def render_report(evaluation: RetrievalEvaluation) -> str:
    """Render the Week 4 SQL-vs-semantic retrieval report."""
    split_counts = {
        split: sum(
            1 for item in evaluation.results if item.case.split == split
        )
        for split in VALID_SPLITS
    }
    categories = sorted({item.case.category for item in evaluation.results})
    positive_total = evaluation.overall["sql"].positive_queries
    no_match_total = evaluation.overall["sql"].no_match_queries
    insufficient_total = evaluation.overall["sql"].insufficient_evidence_queries
    vector_bytes = (
        evaluation.corpus_size * evaluation.embedding_dimension * 4
        if evaluation.embedding_dimension is not None
        else None
    )

    lines = [
        "# Week 4 retrieval evaluation: SQL vs semantic embeddings",
        "",
        f"- Evaluation date: {evaluation.evaluation_date}",
        f"- Dataset version: {evaluation.dataset_version}",
        (
            f"- Cases: {len(evaluation.results)} "
            f"(dev {split_counts['dev']}, held_out {split_counts['held_out']})"
        ),
        f"- Positive-label queries: {positive_total}",
        f"- No-relevant-match queries: {no_match_total}",
        f"- Insufficient-evidence queries: {insufficient_total}",
        f"- Corpus properties: {evaluation.corpus_size}",
        f"- Ranking cutoff: k = {evaluation.k}",
        f"- Embedding provider: {evaluation.embedding_label}",
        f"- Embedding dimension: {evaluation.embedding_dimension}",
        (
            "- Calibrated semantic threshold: "
            f"{evaluation.thresholds['semantic']:.6f}"
        ),
        (
            "- Calibrated hybrid threshold: "
            f"{evaluation.thresholds['hybrid']:.6f}"
        ),
        (
            "- PostgreSQL pgvector extension: "
            + (
                "installed"
                if evaluation.pgvector.extension_installed
                else "not installed"
            )
            + " / "
            + (
                "available"
                if evaluation.pgvector.extension_available
                else "not available"
            )
        ),
        "",
        (
            "This report compares the production SQL search path, semantic "
            "retrieval over property text, and a hybrid that applies strict "
            "SQL constraints before semantic ranking. All methods enforce "
            "exact structured constraints. Semantic and hybrid candidates "
            "also require corpus evidence for descriptive terms and must clear "
            "a score threshold calibrated on development cases only. The "
            "semantic index is in memory; no database migrations or writes "
            "were made."
        ),
        "",
        "## Overall retrieval quality (after no-match handling)",
        "",
        (
            f"Positive-label averages use {positive_total} queries. Genuine "
            f"no-match ({no_match_total}) and insufficient-evidence "
            f"({insufficient_total}) cases are reported through abstention "
            "and decision accuracy."
        ),
        "",
        (
            f"| Method | Precision@{evaluation.k} | Recall@{evaluation.k} | "
            f"MRR | nDCG@{evaluation.k} | Hit rate@{evaluation.k} | "
            "No-match abstention | False-match rate | Abstention accuracy | "
            "Status accuracy | Median latency (ms) | Mean latency (ms) |"
        ),
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for method in ("sql", "semantic", "hybrid"):
        metrics = evaluation.overall[method]
        lines.append(
            f"| {METHOD_NAMES[method]} | "
            f"{_format_number(metrics.precision_at_k)} | "
            f"{_format_number(metrics.recall_at_k)} | "
            f"{_format_number(metrics.reciprocal_rank)} | "
            f"{_format_number(metrics.ndcg_at_k)} | "
            f"{_format_number(metrics.hit_rate_at_k)} | "
            f"{_format_number(metrics.no_match_abstention_rate)} | "
            f"{_format_number(metrics.false_match_rate)} | "
            f"{_format_number(metrics.abstention_accuracy)} | "
            f"{_format_number(metrics.status_accuracy)} | "
            f"{_format_ms(metrics.median_latency_ms)} | "
            f"{_format_ms(metrics.mean_latency_ms)} |"
        )

    lines.extend(
        [
            "",
            "## Before vs after no-match handling",
            "",
            (
                "Both phases use the same extended dataset. **Before** is the "
                "ungated top-k baseline (no evidence gate, no threshold, no "
                "explicit outcome status). **After** enforces exact constraints, "
                "evidence gating, calibrated thresholds, and explicit "
                "`no_match`/`insufficient_evidence` outcomes. Before abstention "
                "accuracy is the binary abstain/return decision; after "
                "abstention accuracy requires the exact non-match outcome "
                "(`no_match` vs `insufficient_evidence`). SQL deliberately "
                "abstains with `insufficient_evidence` when a query contains a "
                "descriptive requirement that exact SQL filters cannot verify."
            ),
            "",
            (
                f"| Method | Phase | Precision@{evaluation.k} | "
                f"Recall@{evaluation.k} | nDCG@{evaluation.k} | "
                "False-match rate | Abstention accuracy | "
                "Median latency (ms) |"
            ),
            "|---|---|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for method in ("sql", "semantic", "hybrid"):
        for phase, metrics in (
            ("before", evaluation.baseline_overall[method]),
            ("after", evaluation.overall[method]),
        ):
            lines.append(
                f"| {METHOD_NAMES[method]} | {phase} | "
                f"{_format_number(metrics.precision_at_k)} | "
                f"{_format_number(metrics.recall_at_k)} | "
                f"{_format_number(metrics.ndcg_at_k)} | "
                f"{_format_number(metrics.false_match_rate)} | "
                f"{_format_number(metrics.abstention_accuracy)} | "
                f"{_format_ms(metrics.median_latency_ms)} |"
            )

    lines.extend(
        [
            "",
            "## Threshold calibration (dev split only)",
            "",
            (
                "Thresholds are swept on development cases only and then "
                "frozen for the held-out split. The evidence gate requires "
                "every descriptive query term to exist in the corpus and in "
                "the candidate listing text; the score threshold then filters "
                "evidence-passing candidates. Selection prioritizes zero dev "
                "false matches, exact decision accuracy, recall, precision, "
                "and margin to the nearest observed score."
            ),
            "",
            (
                "| Method | Selected threshold | Dev cases | "
                "Candidate scores | Dev status accuracy | "
                "Dev false-match rate | Dev abstention accuracy | "
                f"Dev precision@{evaluation.k} | Dev recall@{evaluation.k} |"
            ),
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for method in ("semantic", "hybrid"):
        calibration = evaluation.calibrations[method]
        selected = _selected_calibration_row(calibration)
        lines.append(
            f"| {METHOD_NAMES[method]} | "
            f"{calibration.threshold:.6f} | "
            f"{calibration.dev_cases} | "
            f"{calibration.candidate_scores} | "
            f"{_format_number(selected.status_accuracy)} | "
            f"{_format_number(selected.false_match_rate)} | "
            f"{_format_number(selected.abstention_accuracy)} | "
            f"{_format_number(selected.precision_at_k)} | "
            f"{_format_number(selected.recall_at_k)} |"
        )

    lines.extend(
        [
            "",
            "### Development candidate-score sweep (grouped ranges)",
            "",
            (
                "| Method | Threshold range | Dev status accuracy | "
                "Dev false-match rate | Dev abstention accuracy | "
                f"Dev precision@{evaluation.k} | Dev recall@{evaluation.k} |"
            ),
            "|---|---|---:|---:|---:|---:|---:|",
        ]
    )
    for method in ("semantic", "hybrid"):
        calibration = evaluation.calibrations[method]
        for minimum, maximum, row in _group_calibration_rows(calibration.rows):
            threshold_range = (
                f"{minimum:.4f}"
                if minimum == maximum
                else f"{minimum:.4f}–{maximum:.4f}"
            )
            lines.append(
                f"| {METHOD_NAMES[method]} | {threshold_range} | "
                f"{_format_number(row.status_accuracy)} | "
                f"{_format_number(row.false_match_rate)} | "
                f"{_format_number(row.abstention_accuracy)} | "
                f"{_format_number(row.precision_at_k)} | "
                f"{_format_number(row.recall_at_k)} |"
            )

    lines.extend(
        [
            "",
            "## Split results",
            "",
            (
                f"| Split | Method | Positive | Precision@{evaluation.k} | "
                f"Recall@{evaluation.k} | MRR | nDCG@{evaluation.k} | "
                "No-match abstention | False-match rate | "
                "Abstention accuracy | Status accuracy |"
            ),
            "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for split in VALID_SPLITS:
        if split not in evaluation.by_split:
            continue
        for method in ("sql", "semantic", "hybrid"):
            metrics = evaluation.by_split[split][method]
            lines.append(
                f"| {split} | {METHOD_NAMES[method]} | "
                f"{metrics.positive_queries} | "
                f"{_format_number(metrics.precision_at_k)} | "
                f"{_format_number(metrics.recall_at_k)} | "
                f"{_format_number(metrics.reciprocal_rank)} | "
                f"{_format_number(metrics.ndcg_at_k)} | "
                f"{_format_number(metrics.no_match_abstention_rate)} | "
                f"{_format_number(metrics.false_match_rate)} | "
                f"{_format_number(metrics.abstention_accuracy)} | "
                f"{_format_number(metrics.status_accuracy)} |"
            )

    lines.extend(
        [
            "",
            "## Category results",
            "",
            (
                f"| Category | Cases | Method | Precision@{evaluation.k} | "
                f"Recall@{evaluation.k} | MRR | nDCG@{evaluation.k} | "
                "Status accuracy |"
            ),
            "|---|---:|---|---:|---:|---:|---:|---:|",
        ]
    )
    for category in categories:
        case_count = sum(
            1 for item in evaluation.results if item.case.category == category
        )
        for method in ("sql", "semantic", "hybrid"):
            metrics = evaluation.by_category[category][method]
            lines.append(
                f"| {category} | {case_count} | {METHOD_NAMES[method]} | "
                f"{_format_number(metrics.precision_at_k)} | "
                f"{_format_number(metrics.recall_at_k)} | "
                f"{_format_number(metrics.reciprocal_rank)} | "
                f"{_format_number(metrics.ndcg_at_k)} | "
                f"{_format_number(metrics.status_accuracy)} |"
            )

    lines.extend(
        [
            "",
            "## Per-query comparison",
            "",
            (
                "| Case | Split | Category | Query | Relevant | SQL result | "
                "Semantic result | Hybrid result | Better | Why |"
            ),
            "|---|---|---|---|---|---|---|---|---|---|",
        ]
    )
    for item in evaluation.results:
        winners = best_methods(item, evaluation.k)
        winner_text = "Tie" if len(winners) > 1 else METHOD_NAMES[winners[0]]
        lines.append(
            f"| {item.case.id} | {item.case.split} | {item.case.category} | "
            f"{_escape_table(item.case.query)} | "
            f"{_format_ids(item.case.relevant_ids)} | "
            f"{_format_result(item, 'sql')} | "
            f"{_format_result(item, 'semantic')} | "
            f"{_format_result(item, 'hybrid')} | "
            f"{winner_text} | {_escape_table(item.case.why)} |"
        )

    lines.extend(
        [
            "",
            "## Performance and setup",
            "",
            "| Metric | Value |",
            "|---|---:|",
            f"| Documents embedded | {evaluation.corpus_size} |",
            f"| Embedding dimension | {evaluation.embedding_dimension} |",
            (
                "| Document embedding setup | "
                f"{evaluation.document_embedding_ms:.1f} ms total "
                f"({evaluation.document_embedding_ms / evaluation.corpus_size:.1f} ms/document) |"
                if evaluation.corpus_size
                else "| Document embedding setup | n/a |"
            ),
            (
                "| Raw vector payload estimate | "
                f"{_format_bytes(vector_bytes)} "
                f"({evaluation.corpus_size} x {evaluation.embedding_dimension} x 4 bytes) |"
                if vector_bytes is not None
                else "| Raw vector payload estimate | n/a |"
            ),
            (
                "| Query embedding median | "
                f"{_format_ms(statistics.median([item.query_embedding_ms for item in evaluation.results]))} |"
                if evaluation.results
                else "| Query embedding median | n/a |"
            ),
            (
                "| Semantic vector scoring median | "
                f"{_format_ms(statistics.median([item.semantic_search_ms for item in evaluation.results]))} |"
                if evaluation.results
                else "| Semantic vector scoring median | n/a |"
            ),
            (
                "| SQL retrieval median | "
                f"{_format_ms(statistics.median([item.sql_ms for item in evaluation.results]))} |"
                if evaluation.results
                else "| SQL retrieval median | n/a |"
            ),
            "",
            "Latency is a single-pass wall-clock measurement on the seeded local "
            "corpus. It includes the SQL query for SQL and hybrid candidate "
            "selection, query embedding, cosine scoring, and evidence/threshold "
            "gating where applicable. Document embeddings are computed once "
            "before the query loop.",
            "",
            "## pgvector feasibility",
            "",
            "| Check | Result |",
            "|---|---|",
            (
                "| `pg_extension` contains `vector` | "
                f"{'yes' if evaluation.pgvector.extension_installed else 'no'} |"
            ),
            (
                "| Installed extension version | "
                f"{evaluation.pgvector.installed_version or 'n/a'} |"
            ),
            (
                "| `pg_available_extensions` lists `vector` | "
                f"{'yes' if evaluation.pgvector.extension_available else 'no'} |"
            ),
            (
                "| Available extension version | "
                f"{evaluation.pgvector.available_version or 'n/a'} |"
            ),
            (
                "| Python `pgvector` package installed | "
                f"{'yes' if evaluation.pgvector.python_package_installed else 'no'} |"
            ),
            (
                "| Actual pgvector candidate benchmarked | "
                f"{'yes' if evaluation.pgvector.extension_installed else 'no'} |"
            ),
            "",
        ]
    )
    if not evaluation.pgvector.extension_installed:
        lines.extend(
            [
                (
                    "The current PostgreSQL server does not have pgvector "
                    "installed, so the semantic numbers above use in-memory "
                    "cosine similarity and are **not** a pgvector benchmark. "
                    "Testing pgvector would require installing the extension and "
                    "creating a migration; neither was done because this task "
                    "forbids database migrations and schema changes."
                ),
                "",
            ]
        )

    lines.extend(
        [
            "## Metric definitions",
            "",
            (
                f"- **Precision@{evaluation.k}:** relevant retrieved IDs in the "
                f"top {evaluation.k}, divided by {evaluation.k}. Empty result "
                "sets are not padded and therefore receive lower precision."
            ),
            (
                f"- **Recall@{evaluation.k}:** relevant retrieved IDs in the "
                f"top {evaluation.k}, divided by the number of labeled relevant "
                "IDs for that query."
            ),
            (
                "- **MRR:** mean reciprocal rank of the first relevant result; "
                "zero when no relevant ID appears in the top k."
            ),
            (
                f"- **nDCG@{evaluation.k}:** binary-relevance discounted "
                "cumulative gain divided by ideal DCG at k."
            ),
            (
                "- **Hit rate@k:** fraction of positive-label queries with at "
                "least one relevant ID in the top k."
            ),
            (
                "- **No-match abstention:** fraction of genuine no-match "
                "queries that return the exact `no_match` outcome and zero IDs."
            ),
            (
                "- **False-match rate:** fraction of all non-match cases "
                "(`no_relevant_match` and `insufficient_evidence`) for which a "
                "method presents one or more properties as matches."
            ),
            (
                "- **Abstention accuracy:** fraction of non-match cases where "
                "the method returns the exact expected non-match status "
                "(`no_match` vs `insufficient_evidence`)."
            ),
            (
                "- **Status accuracy:** fraction of all cases whose outcome "
                "status exactly matches the labeled expected status."
            ),
            (
                "- **Insufficient evidence:** a descriptive requirement cannot "
                "be verified from the available listing evidence or candidates; "
                "this is reported separately from a genuine `no_match`."
            ),
            (
                "- **Positive-label averages:** queries with an empty "
                "`relevant_ids` list are excluded from relevance averages and "
                "reported separately through abstention and decision accuracy."
            ),
            (
                "- **SQL:** enforces exact structured filters. It returns "
                "`no_match` when exact filters match no rows and "
                "`insufficient_evidence` when no structured criteria exist or a "
                "descriptive requirement cannot be verified by SQL filters."
            ),
            (
                "- **Semantic/hybrid:** enforce the same strict SQL constraints "
                "as mandatory gates, require corpus evidence for descriptive "
                "terms, and apply the calibrated cosine threshold. Hybrid is "
                "experimental and not enabled by default in the agent runtime."
            ),
            (
                "- **Before vs after:** the before phase reuses the ungated "
                "top-k behavior on the same dataset; the after phase applies the "
                "new outcome contract, evidence gate, and thresholds."
            ),
            "",
            "## Reproducibility",
            "",
            "Offline local embeddings:",
            "",
            "```bash",
            "uv run python -m app.retrieval.evaluation --embeddings local --output eval/reports/retrieval-local.md",
            "```",
            "",
            "Live Gemini embeddings:",
            "",
            "```bash",
            "uv run python -m app.retrieval.evaluation --embeddings gemini --live --output eval/reports/retrieval.md",
            "```",
            "",
            (
                f"This report was generated for dataset version "
                f"`{evaluation.dataset_version}`."
            ),
        ]
    )
    return "\n".join(lines).rstrip() + "\n"


def _format_result(item: CaseEvaluation, method: str) -> str:
    status = item.result_status(method)
    ids = _format_ids(item.result_ids(method))
    return f"{status}: {ids}"


def _selected_calibration_row(calibration: CalibrationResult):
    return min(
        calibration.rows,
        key=lambda row: abs(row.threshold - calibration.threshold),
    )


def _group_calibration_rows(rows):
    ordered = sorted(rows, key=lambda row: row.threshold)
    groups = []
    for row in ordered:
        signature = (
            round(row.status_accuracy, 9),
            None
            if row.false_match_rate is None
            else round(row.false_match_rate, 9),
            None
            if row.abstention_accuracy is None
            else round(row.abstention_accuracy, 9),
            None if row.precision_at_k is None else round(row.precision_at_k, 9),
            None if row.recall_at_k is None else round(row.recall_at_k, 9),
        )
        if groups and groups[-1][0] == signature:
            groups[-1] = (signature, groups[-1][1], row.threshold, groups[-1][3])
        else:
            groups.append((signature, row.threshold, row.threshold, row))
    return [
        (minimum, maximum, row)
        for _signature, minimum, maximum, row in groups
    ]


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Compare SQL, semantic, and hybrid retrieval on labeled cases."
    )
    parser.add_argument(
        "--cases",
        default=str(CASES_PATH),
        help="Path to the retrieval JSONL dataset.",
    )
    parser.add_argument(
        "--k",
        type=int,
        default=5,
        help="Ranking cutoff (default: 5).",
    )
    parser.add_argument(
        "--embeddings",
        choices=("local", "gemini"),
        default="local",
        help="Embedding provider (default: local deterministic hashed TF-IDF).",
    )
    parser.add_argument(
        "--live",
        action="store_true",
        help="Allow live Gemini embedding requests. Required with --embeddings gemini.",
    )
    parser.add_argument(
        "--model",
        default="gemini-embedding-001",
        help="Gemini embedding model when --embeddings gemini is selected.",
    )
    parser.add_argument(
        "--dimension",
        type=int,
        default=768,
        help="Embedding output dimension for Gemini (default: 768).",
    )
    parser.add_argument(
        "--timeout-seconds",
        type=float,
        default=30.0,
        help="Timeout per Gemini embedding request (default: 30).",
    )
    parser.add_argument(
        "--date",
        default=None,
        help="Override the evaluation date (YYYY-MM-DD) for reproducible reports.",
    )
    parser.add_argument(
        "--output",
        default=None,
        help="Write the Markdown report to this path. '-' or omitted prints to stdout.",
    )
    args = parser.parse_args(argv)

    if args.k <= 0:
        parser.error("--k must be positive")
    if args.embeddings == "gemini":
        if not args.live:
            print(
                "Refusing to run: --live is required before making real "
                "Gemini embedding requests.",
                file=sys.stderr,
            )
            return 2
        if not importlib.util.find_spec("google.genai"):
            print(
                "google-genai is not installed; cannot use Gemini embeddings.",
                file=sys.stderr,
            )
            return 2

    try:
        cases, version = evaluate_dataset(args.cases)
    except DatasetError as exc:
        print(f"Could not load retrieval dataset: {exc}", file=sys.stderr)
        return 2

    try:
        if args.embeddings == "gemini":
            from app.retrieval.embeddings import GeminiEmbedder

            embedder: EmbeddingProvider = GeminiEmbedder(
                model=args.model,
                output_dimensionality=args.dimension,
                timeout_seconds=args.timeout_seconds,
            )
        else:
            embedder = HashedTfidfEmbedder(dimension=512)
    except (EmbeddingError, ValueError) as exc:
        print(f"Could not initialize embeddings: {exc}", file=sys.stderr)
        return 2

    # Imported lazily so unit tests can import the evaluator without a database.
    from app.db.session import SessionLocal

    try:
        with SessionLocal() as session:
            pgvector_status = probe_pgvector(session)
            properties = load_property_records(session)
            evaluation = evaluate_cases(
                cases,
                properties=properties,
                session=session,
                embedder=embedder,
                k=args.k,
                dataset_version=version,
                evaluation_date=args.date,
                pgvector_status=pgvector_status,
            )
    except (EmbeddingError, ValueError) as exc:
        print(f"Retrieval evaluation failed: {exc}", file=sys.stderr)
        return 2

    report = render_report(evaluation)
    if args.output in (None, "-"):
        sys.stdout.write(report)
    else:
        output_path = Path(args.output)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(report, encoding="utf-8")
        print(f"Wrote report to {output_path}")
    return 0


def _case_from_mapping(payload: Any) -> RetrievalCase:
    if not isinstance(payload, dict):
        raise ValueError("row must be a JSON object")
    for field_name in ("id", "split", "category", "query", "why"):
        value = payload.get(field_name)
        if not isinstance(value, str) or not value.strip():
            raise ValueError(f"missing or empty '{field_name}'")

    split = payload["split"]
    if split not in VALID_SPLITS:
        raise ValueError("'split' must be 'dev' or 'held_out'")

    raw_filters = payload.get("sql_filters")
    if not isinstance(raw_filters, dict):
        raise ValueError("'sql_filters' must be an object")
    filters = _validate_sql_filters(raw_filters)

    raw_relevant = payload.get("relevant_ids")
    if not isinstance(raw_relevant, list):
        raise ValueError("'relevant_ids' must be a list")
    relevant_ids: list[int] = []
    for item in raw_relevant:
        if isinstance(item, bool) or not isinstance(item, int) or item <= 0:
            raise ValueError("'relevant_ids' must contain positive integers")
        if item in relevant_ids:
            raise ValueError("'relevant_ids' must not contain duplicates")
        relevant_ids.append(item)

    behavior = payload.get("expected_behavior")
    if behavior not in VALID_BEHAVIORS:
        raise ValueError(
            "'expected_behavior' must be 'return_relevant', "
            "'no_relevant_match', or 'insufficient_evidence'"
        )
    if behavior in NON_MATCH_BEHAVIORS and relevant_ids:
        raise ValueError(f"{behavior} cases must have empty relevant_ids")
    if behavior == "return_relevant" and not relevant_ids:
        raise ValueError("return_relevant cases must have at least one relevant id")

    return RetrievalCase(
        id=payload["id"],
        split=split,
        category=payload["category"],
        query=payload["query"],
        sql_filters=filters,
        relevant_ids=tuple(relevant_ids),
        expected_behavior=behavior,
        why=payload["why"],
    )


def _validate_sql_filters(raw_filters: Mapping[str, Any]) -> dict[str, Any]:
    unknown = set(raw_filters) - ALLOWED_FILTER_KEYS
    if unknown:
        raise ValueError(f"unsupported sql_filters keys: {sorted(unknown)}")
    filters: dict[str, Any] = {}
    for key, value in raw_filters.items():
        if value is None:
            continue
        if key == "listing_type":
            if value not in {"sale", "rent"}:
                raise ValueError("sql_filters.listing_type must be 'sale' or 'rent'")
        elif key == "property_type":
            if value not in {"apartment", "house", "land", "commercial"}:
                raise ValueError("sql_filters.property_type is invalid")
        elif key == "area":
            if not isinstance(value, str) or not value.strip():
                raise ValueError("sql_filters.area must be a non-empty string")
        elif key in {"min_price", "max_price"}:
            if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
                raise ValueError(f"sql_filters.{key} must be a positive integer")
        elif key == "bedrooms":
            if (
                isinstance(value, bool)
                or not isinstance(value, int)
                or not 0 <= value <= 10
            ):
                raise ValueError("sql_filters.bedrooms must be an integer from 0 to 10")
        elif key == "status":
            if value not in {"available", "reserved", "sold", "rented"}:
                raise ValueError("sql_filters.status is invalid")
        filters[key] = value

    if (
        "min_price" in filters
        and "max_price" in filters
        and filters["min_price"] > filters["max_price"]
    ):
        raise ValueError("sql_filters min_price must not exceed max_price")
    return filters


def _search_result_ids(result: Any) -> list[int]:
    properties = getattr(result, "properties", None)
    if properties is None and isinstance(result, Mapping):
        properties = result.get("properties")
    if properties is None:
        raise TypeError("SQL search result must expose a properties sequence")
    ids: list[int] = []
    for item in properties:
        if isinstance(item, Mapping):
            ids.append(int(item["id"]))
        else:
            ids.append(int(getattr(item, "id")))
    return ids


def _mean(values: Sequence[float]) -> float | None:
    if not values:
        return None
    return sum(values) / len(values)


def _today() -> str:
    return datetime.now(timezone.utc).date().isoformat()


def _format_number(value: float | None) -> str:
    if value is None:
        return "n/a"
    return f"{value:.3f}"


def _format_ms(value: float | None) -> str:
    if value is None:
        return "n/a"
    return f"{value:.2f}"


def _format_ids(ids: Sequence[int]) -> str:
    if not ids:
        return "none"
    return ", ".join(str(item) for item in ids)


def _format_bytes(value: int | None) -> str:
    if value is None:
        return "n/a"
    if value < 1024:
        return f"{value} bytes"
    if value < 1024 * 1024:
        return f"{value / 1024:.1f} KB"
    return f"{value / (1024 * 1024):.1f} MB"


def _escape_table(value: str) -> str:
    return value.replace("|", "\\|").replace("\n", " ")


if __name__ == "__main__":
    raise SystemExit(main())
