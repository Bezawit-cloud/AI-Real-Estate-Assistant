"""Outcome decisions and threshold calibration for retrieval evaluation."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping, Sequence

from app.retrieval.contracts import (
    INSUFFICIENT_EVIDENCE,
    MATCH,
    NO_MATCH,
)
from app.retrieval.embeddings import VectorSearchHit, tokenize
from app.retrieval.relevance import (
    extract_descriptive_terms,
    property_matches_evidence,
)

FILTER_VALUE_KEYS = (
    "listing_type",
    "property_type",
    "area",
    "status",
)


def expected_status(expected_behavior: str) -> str:
    """Map a labeled dataset behavior to the expected outcome status."""
    if expected_behavior == "return_relevant":
        return MATCH
    if expected_behavior == "no_relevant_match":
        return NO_MATCH
    if expected_behavior == "insufficient_evidence":
        return INSUFFICIENT_EVIDENCE
    raise ValueError(f"unknown expected_behavior {expected_behavior!r}")


def descriptive_terms_outside_filters(
    query: str,
    sql_filters: Mapping[str, Any],
) -> tuple[str, ...]:
    """Descriptive query terms not already enforced by structured SQL filters."""
    terms = set(extract_descriptive_terms(query))
    excluded: set[str] = set()
    for key in FILTER_VALUE_KEYS:
        value = sql_filters.get(key)
        if isinstance(value, str):
            for token in tokenize(value):
                if "_" not in token:
                    excluded.add(token)
    return tuple(sorted(terms - excluded))


@dataclass(frozen=True)
class RetrievalDecision:
    """One method's terminal decision for one case."""

    status: str
    ids: tuple[int, ...]
    reason: str | None = None
    top_score: float | None = None


def decide_sql(
    *,
    query: str,
    sql_filters: Mapping[str, Any],
    result_ids: Sequence[int],
    k: int,
    result: Any = None,
) -> RetrievalDecision:
    """Decide whether the production SQL path can certify a match."""
    ids = tuple(int(item) for item in result_ids[:k])
    if not sql_filters:
        return RetrievalDecision(
            status=INSUFFICIENT_EVIDENCE,
            ids=(),
            reason="no_structured_criteria",
        )

    result_resolved = getattr(result, "resolved_area", None)
    unresolved_area = (
        result_resolved is not None
        and getattr(result_resolved, "area_id", None) is None
    )
    if not ids:
        if unresolved_area:
            return RetrievalDecision(
                status=NO_MATCH,
                ids=(),
                reason="unresolved_area",
            )
        return RetrievalDecision(
            status=NO_MATCH,
            ids=(),
            reason="strict_filters_no_match",
        )

    descriptive = descriptive_terms_outside_filters(query, sql_filters)
    if descriptive:
        # SQL exact filters cannot verify a free-text/descriptive requirement.
        return RetrievalDecision(
            status=INSUFFICIENT_EVIDENCE,
            ids=(),
            reason="unsupported_descriptive_requirement",
        )
    return RetrievalDecision(status=MATCH, ids=ids)


def decide_semantic(
    *,
    sql_filters: Mapping[str, Any],
    strict_candidates_empty: bool,
    strict_reason: str | None,
    scored_hits: Sequence[VectorSearchHit],
    document_evidence: Mapping[int, frozenset[str]],
    evidence_terms: Sequence[str],
    missing_terms: Sequence[str],
    threshold: float,
    k: int,
) -> RetrievalDecision:
    """Apply strict constraints, evidence coverage, and score threshold."""
    if sql_filters and strict_candidates_empty:
        return RetrievalDecision(
            status=NO_MATCH,
            ids=(),
            reason=strict_reason or "strict_filters_no_match",
        )
    if not evidence_terms:
        if sql_filters:
            ids = tuple(hit.property_id for hit in scored_hits[:k])
            return RetrievalDecision(status=MATCH, ids=ids)
        return RetrievalDecision(
            status=INSUFFICIENT_EVIDENCE,
            ids=(),
            reason="no_structured_criteria",
        )
    if missing_terms:
        return RetrievalDecision(
            status=INSUFFICIENT_EVIDENCE,
            ids=(),
            reason="unsupported_descriptive_requirement",
        )

    evidence_hits = [
        hit
        for hit in scored_hits
        if property_matches_evidence(
            evidence_terms,
            document_evidence.get(hit.property_id, frozenset()),
        )
    ]
    if not evidence_hits:
        return RetrievalDecision(
            status=INSUFFICIENT_EVIDENCE,
            ids=(),
            reason="descriptive_evidence_missing",
        )

    top_score = max(hit.score for hit in evidence_hits)
    accepted = [hit for hit in evidence_hits if hit.score >= threshold]
    if not accepted:
        return RetrievalDecision(
            status=NO_MATCH,
            ids=(),
            reason="below_relevance_threshold",
            top_score=top_score,
        )
    ids = tuple(hit.property_id for hit in accepted[:k])
    return RetrievalDecision(
        status=MATCH,
        ids=ids,
        top_score=top_score,
    )


@dataclass(frozen=True)
class CalibrationCase:
    expected_behavior: str
    relevant_ids: tuple[int, ...]
    sql_filters: Mapping[str, Any]
    strict_candidates_empty: bool
    strict_reason: str | None
    scored_hits: tuple[VectorSearchHit, ...]
    document_evidence: Mapping[int, frozenset[str]]
    evidence_terms: tuple[str, ...]
    missing_terms: tuple[str, ...]


@dataclass(frozen=True)
class CalibrationRow:
    threshold: float
    status_accuracy: float
    abstention_accuracy: float | None
    false_match_rate: float | None
    precision_at_k: float | None
    recall_at_k: float | None
    margin: float


@dataclass(frozen=True)
class CalibrationResult:
    method: str
    threshold: float
    dev_cases: int
    candidate_scores: int
    rows: tuple[CalibrationRow, ...]


def calibrate_threshold(
    cases: Sequence[CalibrationCase],
    *,
    method: str,
    k: int,
    forced_threshold: float | None = None,
) -> CalibrationResult:
    """Choose a semantic/hybrid score threshold using development cases only."""
    scores = sorted(
        {
            hit.score
            for case in cases
            for hit in _evidence_hits(case)
        }
    )
    thresholds = _candidate_thresholds(scores)
    if forced_threshold is not None:
        thresholds = [float(forced_threshold)]

    rows: list[CalibrationRow] = []
    for threshold in thresholds:
        statuses: list[str] = []
        ranked_by_case: list[tuple[int, ...]] = []
        expected_by_case: list[str] = []
        relevant_by_case: list[tuple[int, ...]] = []
        for case in cases:
            decision = decide_semantic(
                sql_filters=case.sql_filters,
                strict_candidates_empty=case.strict_candidates_empty,
                strict_reason=case.strict_reason,
                scored_hits=case.scored_hits,
                document_evidence=case.document_evidence,
                evidence_terms=case.evidence_terms,
                missing_terms=case.missing_terms,
                threshold=threshold,
                k=k,
            )
            statuses.append(decision.status)
            ranked_by_case.append(decision.ids)
            expected_by_case.append(expected_status(case.expected_behavior))
            relevant_by_case.append(case.relevant_ids)

        total = len(statuses)
        status_accuracy = (
            sum(actual == expected for actual, expected in zip(statuses, expected_by_case))
            / total
            if total
            else 1.0
        )
        non_match_indexes = [
            index
            for index, expected in enumerate(expected_by_case)
            if expected != MATCH
        ]
        false_match_rate = (
            sum(statuses[index] == MATCH for index in non_match_indexes)
            / len(non_match_indexes)
            if non_match_indexes
            else None
        )
        abstention_accuracy = (
            sum(
                statuses[index] == expected_by_case[index]
                for index in non_match_indexes
            )
            / len(non_match_indexes)
            if non_match_indexes
            else None
        )

        precision_values: list[float] = []
        recall_values: list[float] = []
        for ranked, relevant, expected in zip(
            ranked_by_case, relevant_by_case, expected_by_case
        ):
            if expected != MATCH or not relevant:
                continue
            hits = sum(item in set(relevant) for item in ranked[:k])
            precision_values.append(hits / k)
            recall_values.append(hits / len(set(relevant)))
        precision = (
            sum(precision_values) / len(precision_values)
            if precision_values
            else None
        )
        recall = (
            sum(recall_values) / len(recall_values) if recall_values else None
        )
        margin = (
            min((abs(threshold - score) for score in scores), default=0.0)
            if scores
            else 0.0
        )
        rows.append(
            CalibrationRow(
                threshold=threshold,
                status_accuracy=status_accuracy,
                abstention_accuracy=abstention_accuracy,
                false_match_rate=false_match_rate,
                precision_at_k=precision,
                recall_at_k=recall,
                margin=margin,
            )
        )

    best = max(
        rows,
        key=lambda row: (
            -(row.false_match_rate if row.false_match_rate is not None else 0.0),
            row.status_accuracy,
            row.abstention_accuracy if row.abstention_accuracy is not None else 0.0,
            row.recall_at_k if row.recall_at_k is not None else 0.0,
            row.precision_at_k if row.precision_at_k is not None else 0.0,
            row.margin,
            -row.threshold,
        ),
    )
    return CalibrationResult(
        method=method,
        threshold=best.threshold,
        dev_cases=len(cases),
        candidate_scores=len(scores),
        rows=tuple(rows),
    )


def _evidence_hits(case: CalibrationCase) -> list[VectorSearchHit]:
    if not case.evidence_terms or case.missing_terms:
        return []
    return [
        hit
        for hit in case.scored_hits
        if property_matches_evidence(
            case.evidence_terms,
            case.document_evidence.get(hit.property_id, frozenset()),
        )
    ]


def _candidate_thresholds(scores: Sequence[float]) -> list[float]:
    unique = sorted({round(float(score), 9) for score in scores if score > 0.0})
    boundaries = sorted({0.0, *unique})
    thresholds: set[float] = set()
    for left, right in zip(boundaries, boundaries[1:]):
        thresholds.add(round((left + right) / 2.0, 9))
    if unique:
        thresholds.add(round(min(1.0, max(unique) + 0.01), 9))
    else:
        thresholds.add(1.0)
    # Keep 0.0 only when a zero/negative score must be accepted to preserve
    # a genuine dev match; otherwise choose a positive calibrated boundary.
    if any(float(score) <= 0.0 for score in scores):
        thresholds.add(0.0)
    return sorted(thresholds)
