"""Tests for the Week 4 SQL-vs-semantic retrieval experiment."""

from __future__ import annotations

import json
from types import SimpleNamespace

import pytest

from app.retrieval.embeddings import (
    EmbeddingError,
    GeminiEmbedder,
    HashedTfidfEmbedder,
    InMemoryVectorIndex,
    cosine_similarity,
    normalize_vector,
    tokenize,
)
from app.retrieval.evaluation import (
    CASES_PATH,
    DatasetError,
    PgVectorStatus,
    RetrievalCase,
    best_methods,
    evaluate_cases,
    evaluate_dataset,
    load_cases,
    main,
    probe_pgvector,
    property_document,
    render_report,
    score_relevance,
)

REQUIRED_CATEGORIES = {
    "structured_filter",
    "descriptive_amenity",
    "descriptive_description",
    "mixed_filter_description",
    "no_relevant_match",
    "near_match",
    "insufficient_evidence",
}


def retrieval_case(
    case_id="RET-900",
    *,
    split="dev",
    category="structured_filter",
    query="apartment with a gym",
    sql_filters=None,
    relevant_ids=(1,),
    expected_behavior="return_relevant",
):
    return RetrievalCase(
        id=case_id,
        split=split,
        category=category,
        query=query,
        sql_filters=sql_filters or {},
        relevant_ids=tuple(relevant_ids),
        expected_behavior=expected_behavior,
        why="Synthetic retrieval test case.",
    )


PROPERTIES = [
    {
        "id": 1,
        "title": "SYNTH-101 | Bright apartment with gym and balcony",
        "listing_type": "rent",
        "property_type": "apartment",
        "area": "Bole",
        "price_etb": 50000,
        "price_period": "month",
        "bedrooms": 2,
        "bathrooms": 2,
        "size_sqm": 90.0,
        "furnished": True,
        "status": "available",
        "amenities": ["gym", "balcony", "parking"],
        "description": "Bright two-bedroom apartment with shared gym and balcony.",
    },
    {
        "id": 2,
        "title": "SYNTH-102 | Fenced land plot with road access",
        "listing_type": "sale",
        "property_type": "land",
        "area": "Yeka",
        "price_etb": 15000000,
        "price_period": "total",
        "bedrooms": None,
        "bathrooms": None,
        "size_sqm": 500.0,
        "furnished": None,
        "status": "available",
        "amenities": ["fenced", "road access"],
        "description": "Fenced corner land plot with easy road access.",
    },
    {
        "id": 3,
        "title": "SYNTH-103 | Family house with garden",
        "listing_type": "sale",
        "property_type": "house",
        "area": "Arada",
        "price_etb": 22000000,
        "price_period": "total",
        "bedrooms": 3,
        "bathrooms": 2,
        "size_sqm": 180.0,
        "furnished": True,
        "status": "available",
        "amenities": ["garden", "parking"],
        "description": "Three-bedroom house with a private garden and parking.",
    },
    {
        "id": 4,
        "title": "SYNTH-104 | Apartment with secure entry",
        "listing_type": "rent",
        "property_type": "apartment",
        "area": "Kirkos",
        "price_etb": 30000,
        "price_period": "month",
        "bedrooms": 1,
        "bathrooms": 1,
        "size_sqm": 55.0,
        "furnished": False,
        "status": "available",
        "amenities": ["security", "water tank"],
        "description": "Compact one-bedroom apartment with secure entry.",
    },
]


def fake_sql_search(records):
    def search(_session, filters):
        matches = []
        for record in records:
            if filters.listing_type and record["listing_type"] != filters.listing_type:
                continue
            if filters.property_type and record["property_type"] != filters.property_type:
                continue
            if filters.area and record["area"].casefold() != filters.area.casefold():
                continue
            if filters.min_price is not None and record["price_etb"] < filters.min_price:
                continue
            if filters.max_price is not None and record["price_etb"] > filters.max_price:
                continue
            if filters.bedrooms is not None and record["bedrooms"] != filters.bedrooms:
                continue
            if filters.status and record["status"] != filters.status:
                continue
            matches.append(record)
        matches.sort(key=lambda record: record["id"])
        resolved_area = None
        if filters.area:
            known_areas = {record["area"].casefold() for record in records}
            resolved_area = SimpleNamespace(
                raw=filters.area,
                area_id=1 if filters.area.casefold() in known_areas else None,
                canonical_name=(
                    filters.area if filters.area.casefold() in known_areas else None
                ),
                matched_alias=None,
            )
        return SimpleNamespace(
            properties=[
                SimpleNamespace(id=record["id"])
                for record in matches[: filters.limit]
            ],
            resolved_area=resolved_area,
        )

    return search


def test_real_retrieval_dataset_has_forty_two_labeled_cases():
    cases, version = evaluate_dataset()

    assert len(cases) == 42
    assert len({case.id for case in cases}) == 42
    assert len(version) == 12
    assert sum(case.split == "dev" for case in cases) == 24
    assert sum(case.split == "held_out" for case in cases) == 18
    assert REQUIRED_CATEGORIES <= {case.category for case in cases}
    assert any(case.relevant_ids for case in cases)
    assert any(not case.relevant_ids for case in cases)
    for case in cases:
        assert all(346 <= property_id <= 395 for property_id in case.relevant_ids)
        if case.expected_behavior in ("no_relevant_match", "insufficient_evidence"):
            assert case.relevant_ids == ()
        else:
            assert case.relevant_ids


def test_loader_rejects_duplicate_ids_and_invalid_filters(tmp_path):
    valid_row = {
        "id": "RET-1",
        "split": "dev",
        "category": "structured_filter",
        "query": "Find a rental apartment.",
        "sql_filters": {"listing_type": "rent"},
        "relevant_ids": [346],
        "expected_behavior": "return_relevant",
        "why": "Test.",
    }
    duplicate = tmp_path / "duplicate.jsonl"
    duplicate.write_text(
        json.dumps(valid_row) + "\n" + json.dumps(valid_row) + "\n",
        encoding="utf-8",
    )
    with pytest.raises(DatasetError, match="duplicate id"):
        load_cases(duplicate)

    bad_filter = {**valid_row, "id": "RET-2", "sql_filters": {"unknown": 1}}
    path = tmp_path / "bad_filter.jsonl"
    path.write_text(json.dumps(bad_filter) + "\n", encoding="utf-8")
    with pytest.raises(DatasetError, match="unsupported sql_filters"):
        load_cases(path)

    inconsistent = {
        **valid_row,
        "id": "RET-3",
        "relevant_ids": [],
        "expected_behavior": "return_relevant",
    }
    path = tmp_path / "inconsistent.jsonl"
    path.write_text(json.dumps(inconsistent) + "\n", encoding="utf-8")
    with pytest.raises(DatasetError, match="at least one relevant id"):
        load_cases(path)


def test_score_relevance_metrics_and_empty_labels():
    first = score_relevance([346, 999], [346, 350], 2)
    assert first is not None
    assert first.hits == 1
    assert first.precision_at_k == pytest.approx(0.5)
    assert first.recall_at_k == pytest.approx(0.5)
    assert first.reciprocal_rank == pytest.approx(1.0)
    expected_ndcg = 1.0 / (1.0 + 1.0 / 1.584962500721156)
    assert first.ndcg_at_k == pytest.approx(expected_ndcg)

    second = score_relevance([999, 346], [346], 2)
    assert second is not None
    assert second.precision_at_k == pytest.approx(0.5)
    assert second.recall_at_k == pytest.approx(1.0)
    assert second.reciprocal_rank == pytest.approx(0.5)
    assert second.ndcg_at_k == pytest.approx(1.0 / 1.584962500721156)

    assert score_relevance([346], [], 5) is None
    assert score_relevance([], [346], 5).hits == 0


def test_property_document_strips_synthetic_code_and_includes_text_fields():
    document = property_document(PROPERTIES[0])

    assert "SYNTH-101" not in document
    assert "Bright apartment" in document
    assert "gym" in document
    assert "balcony" in document
    assert "furnished" in document
    assert "50000 ETB month" in document


def test_tokenizer_normalizes_number_words_plurals_and_bigrams():
    tokens = tokenize("Two-bedroom Apartments with shared gyms")

    assert "2" in tokens
    assert "bedroom" in tokens
    assert "apartment" in tokens
    assert "gym" in tokens
    assert "2_bedroom" in tokens


def test_hashed_tfidf_embedder_is_deterministic_and_lexically_meaningful():
    documents = [
        "Bright apartment with shared gym and balcony",
        "Fenced land plot with road access and electricity nearby",
        "Family house with private garden and parking",
    ]
    first = HashedTfidfEmbedder(dimension=128)
    second = HashedTfidfEmbedder(dimension=128)

    vectors = first.embed_documents(documents)
    again = second.embed_documents(documents)
    assert vectors == again
    assert all(len(vector) == 128 for vector in vectors)
    assert all(
        cosine_similarity(vector, vector) == pytest.approx(1.0)
        for vector in vectors
    )

    query = first.embed_query("apartment with gym and balcony")
    assert cosine_similarity(query, vectors[0]) > cosine_similarity(query, vectors[1])
    assert cosine_similarity(query, vectors[0]) > cosine_similarity(query, vectors[2])
    assert normalize_vector([0.0, 0.0]) == [0.0, 0.0]


def test_in_memory_vector_index_orders_scores_and_filters_candidates():
    index = InMemoryVectorIndex(
        {
            1: [1.0, 0.0],
            2: [0.0, 1.0],
            3: [1.0, 1.0],
        }
    )

    assert [hit.property_id for hit in index.search([1.0, 0.0], 2)] == [1, 3]
    assert [hit.property_id for hit in index.search([0.0, 1.0], 2)] == [2, 3]
    assert [
        hit.property_id
        for hit in index.search([1.0, 0.0], 2, candidate_ids={2, 3})
    ] == [3, 2]
    assert index.dimension == 2
    assert index.property_ids == (1, 2, 3)
    with pytest.raises(ValueError, match="dimension"):
        index.search([1.0, 0.0, 0.0], 1)


class _FakeEmbedResponse:
    def __init__(self, embeddings):
        self.embeddings = embeddings


class _FakeModels:
    def __init__(self, *, fail=False, mismatch=False):
        self.calls = []
        self.fail = fail
        self.mismatch = mismatch

    def embed_content(self, *, model, contents, config):
        self.calls.append((model, list(contents), config))
        if self.fail:
            raise RuntimeError("provider down")
        count = len(contents) - 1 if self.mismatch else len(contents)
        return _FakeEmbedResponse(
            [
                SimpleNamespace(values=[float(index + 1), 0.5])
                for index in range(count)
            ]
        )


class _FakeGenaiClient:
    def __init__(self, models):
        self.models = models


def test_gemini_embedder_uses_task_types_batches_and_query_embedding():
    models = _FakeModels()
    embedder = GeminiEmbedder(
        model="gemini-embedding-001",
        output_dimensionality=2,
        batch_size=2,
        client=_FakeGenaiClient(models),
    )

    document_vectors = embedder.embed_documents(["one", "two", "three"])
    query_vector = embedder.embed_query("find a gym")

    assert len(document_vectors) == 3
    assert len(models.calls) == 3
    assert len(models.calls[0][1]) == 2
    assert len(models.calls[1][1]) == 1
    assert "RETRIEVAL_DOCUMENT" in str(models.calls[0][2].task_type)
    assert "RETRIEVAL_QUERY" in str(models.calls[2][2].task_type)
    assert models.calls[0][2].output_dimensionality == 2
    assert query_vector == [1.0, 0.5]
    assert embedder.label == "gemini:gemini-embedding-001:2"


def test_gemini_embedder_wraps_provider_and_response_errors():
    with pytest.raises(EmbeddingError, match="request failed"):
        GeminiEmbedder(
            client=_FakeGenaiClient(_FakeModels(fail=True))
        ).embed_query("query")

    with pytest.raises(EmbeddingError, match="did not match input count"):
        GeminiEmbedder(
            client=_FakeGenaiClient(_FakeModels(mismatch=True))
        ).embed_documents(["one", "two"])


def test_probe_pgvector_reads_catalog_only():
    class FakeResult:
        def __init__(self, rows):
            self.rows = rows

        def first(self):
            return self.rows[0] if self.rows else None

    class FakeSession:
        def __init__(self, responses):
            self.responses = list(responses)
            self.queries = []

        def execute(self, statement):
            self.queries.append(str(statement))
            return FakeResult(self.responses.pop(0))

    session = FakeSession([[], []])
    status = probe_pgvector(session)
    assert status.extension_installed is False
    assert status.extension_available is False
    assert status.available_version is None
    assert len(session.queries) == 2
    assert all("pg_" in query for query in session.queries)

    installed = probe_pgvector(FakeSession([[("0.8.0",)], [("0.8.0",)]]))
    assert installed.extension_installed is True
    assert installed.extension_available is True
    assert installed.installed_version == "0.8.0"
    assert installed.available_version == "0.8.0"


def test_evaluate_cases_reports_quality_abstention_and_performance():
    cases = [
        retrieval_case(
            "RET-1",
            category="structured_filter",
            query="rental apartment in Bole",
            sql_filters={"listing_type": "rent", "property_type": "apartment", "area": "Bole"},
            relevant_ids=(1,),
        ),
        retrieval_case(
            "RET-2",
            split="held_out",
            category="descriptive_description",
            query="fenced land plot with road access",
            relevant_ids=(2,),
        ),
        retrieval_case(
            "RET-3",
            split="held_out",
            category="no_relevant_match",
            query="quiet home near a school",
            relevant_ids=(),
            expected_behavior="no_relevant_match",
        ),
    ]
    embedder = HashedTfidfEmbedder(dimension=64)
    evaluation = evaluate_cases(
        cases,
        properties=PROPERTIES,
        session=object(),
        embedder=embedder,
        k=2,
        dataset_version="test-version",
        evaluation_date="2026-12-24",
        pgvector_status=PgVectorStatus(
            extension_installed=False,
            installed_version=None,
            available_version=None,
            python_package_installed=False,
        ),
        sql_search=fake_sql_search(PROPERTIES),
    )

    assert len(evaluation.results) == 3
    assert evaluation.corpus_size == 4
    assert evaluation.embedding_dimension == 64
    assert evaluation.document_embedding_ms >= 0.0
    assert evaluation.overall["sql"].positive_queries == 2
    assert evaluation.overall["sql"].no_match_queries == 1
    assert evaluation.overall["sql"].precision_at_k == pytest.approx(0.25)
    assert evaluation.overall["sql"].recall_at_k == pytest.approx(0.5)
    assert evaluation.overall["sql"].no_match_abstention_rate == 0.0
    assert evaluation.overall["sql"].false_match_rate == 0.0
    assert evaluation.overall["sql"].abstention_accuracy == 0.0
    assert evaluation.overall["sql"].status_accuracy == pytest.approx(1 / 3)
    assert evaluation.overall["semantic"].recall_at_k is not None
    assert evaluation.overall["hybrid"].recall_at_k is not None
    assert evaluation.overall["sql"].median_latency_ms is not None
    assert all(
        result.query_embedding_ms >= 0.0 and result.sql_ms >= 0.0
        for result in evaluation.results
    )
    assert set(evaluation.by_split) == {"dev", "held_out"}
    assert set(evaluation.by_category) == {
        "structured_filter",
        "descriptive_description",
        "no_relevant_match",
    }

    for item in evaluation.results:
        winners = best_methods(item, evaluation.k)
        assert winners
        assert set(winners) <= {"sql", "semantic", "hybrid"}


def test_render_report_is_deterministic_and_documents_pgvector_gap():
    cases = [retrieval_case(query="apartment with gym", relevant_ids=(1,))]
    embedder = HashedTfidfEmbedder(dimension=32)
    evaluation = evaluate_cases(
        cases,
        properties=PROPERTIES,
        session=object(),
        embedder=embedder,
        k=2,
        dataset_version="test-version",
        evaluation_date="2026-12-24",
        pgvector_status=PgVectorStatus(
            extension_installed=False,
            installed_version=None,
            available_version=None,
            python_package_installed=False,
        ),
        sql_search=fake_sql_search(PROPERTIES),
    )

    first = render_report(evaluation)
    second = render_report(evaluation)
    assert first == second
    assert "# Week 4 retrieval evaluation" in first
    assert "| SQL |" in first
    assert "| Semantic |" in first
    assert "| Hybrid |" in first
    assert "## Per-query comparison" in first
    assert "## pgvector feasibility" in first
    assert "**not** a pgvector benchmark" in first
    assert "Actual pgvector candidate benchmarked | no" in first
    assert "test-version" in first


def test_cli_requires_live_flag_for_gemini_embeddings(capsys):
    assert main(["--embeddings", "gemini"]) == 2
    captured = capsys.readouterr()
    assert "--live is required" in captured.err


def test_in_memory_vector_index_applies_threshold_and_abstains_on_zero_query():
    index = InMemoryVectorIndex(
        {
            1: [1.0, 0.0],
            2: [0.0, 1.0],
            3: [1.0, 1.0],
        }
    )

    hits = index.score_all([1.0, 0.0])
    assert [hit.property_id for hit in hits] == [1, 3, 2]
    assert [hit.property_id for hit in index.search([1.0, 0.0], 2, min_score=0.7)] == [
        1,
        3,
    ]
    assert index.search([0.0, 0.0], 2) == []
    assert index.score_all([0.0, 0.0]) == []


def test_loader_rejects_insufficient_evidence_case_with_relevant_ids(tmp_path):
    row = {
        "id": "RET-1",
        "split": "dev",
        "category": "insufficient_evidence",
        "query": "quiet home near a school",
        "sql_filters": {},
        "relevant_ids": [1],
        "expected_behavior": "insufficient_evidence",
        "why": "Test.",
    }
    path = tmp_path / "bad.jsonl"
    path.write_text(json.dumps(row) + "\n", encoding="utf-8")
    with pytest.raises(DatasetError, match="insufficient_evidence"):
        load_cases(path)


def test_evaluation_distinguishes_outcomes_and_freezes_dev_calibration():
    cases = [
        retrieval_case(
            "RET-VALID-STRUCTURED",
            query="rental apartment in Bole",
            sql_filters={
                "listing_type": "rent",
                "property_type": "apartment",
                "area": "Bole",
            },
            relevant_ids=(1,),
        ),
        retrieval_case(
            "RET-VALID-DESCRIPTIVE",
            query="apartment with gym in Bole",
            sql_filters={
                "listing_type": "rent",
                "property_type": "apartment",
                "area": "Bole",
            },
            relevant_ids=(1,),
        ),
        retrieval_case(
            "RET-NO-MATCH",
            query="rental apartment in Atlantis",
            sql_filters={
                "listing_type": "rent",
                "property_type": "apartment",
                "area": "Atlantis",
            },
            relevant_ids=(),
            expected_behavior="no_relevant_match",
        ),
        retrieval_case(
            "RET-INSUFFICIENT",
            query="apartment with a swimming pool",
            sql_filters={"property_type": "apartment"},
            relevant_ids=(),
            expected_behavior="insufficient_evidence",
        ),
        retrieval_case(
            "RET-HELDOUT-VALID",
            split="held_out",
            query="rental apartment with gym and balcony in Bole",
            sql_filters={
                "listing_type": "rent",
                "property_type": "apartment",
                "area": "Bole",
            },
            relevant_ids=(1,),
        ),
        retrieval_case(
            "RET-HELDOUT-NO-MATCH",
            split="held_out",
            query="rental apartment in Bole under 1,000 ETB",
            sql_filters={
                "listing_type": "rent",
                "property_type": "apartment",
                "area": "Bole",
                "max_price": 1000,
            },
            relevant_ids=(),
            expected_behavior="no_relevant_match",
        ),
    ]
    evaluation = evaluate_cases(
        cases,
        properties=PROPERTIES,
        session=object(),
        embedder=HashedTfidfEmbedder(dimension=64),
        k=2,
        dataset_version="test-version",
        evaluation_date="2026-12-24",
        sql_search=fake_sql_search(PROPERTIES),
    )

    by_id = {item.case.id: item for item in evaluation.results}
    assert by_id["RET-VALID-STRUCTURED"].sql_status == "match"
    assert by_id["RET-NO-MATCH"].sql_status == "no_match"
    assert by_id["RET-INSUFFICIENT"].sql_status == "insufficient_evidence"
    assert by_id["RET-VALID-DESCRIPTIVE"].sql_status == "insufficient_evidence"
    assert (
        by_id["RET-VALID-DESCRIPTIVE"].semantic_status == "match"
    )
    assert by_id["RET-HELDOUT-VALID"].semantic_status == "match"
    assert by_id["RET-HELDOUT-NO-MATCH"].semantic_status == "no_match"
    assert by_id["RET-INSUFFICIENT"].semantic_status == "insufficient_evidence"
    assert by_id["RET-INSUFFICIENT"].sql_reason == (
        "unsupported_descriptive_requirement"
    )
    assert by_id["RET-NO-MATCH"].sql_reason == "unresolved_area"
    assert by_id["RET-HELDOUT-NO-MATCH"].sql_reason == "strict_filters_no_match"

    assert evaluation.calibrations["semantic"].dev_cases == 4
    assert evaluation.thresholds["semantic"] > 0.0
    assert evaluation.thresholds["hybrid"] > 0.0
    assert evaluation.overall["semantic"].false_match_rate == 0.0
    assert evaluation.overall["semantic"].abstention_accuracy == 1.0
    assert evaluation.overall["hybrid"].status_accuracy == 1.0
    assert evaluation.overall["sql"].false_match_rate == 0.0
    assert evaluation.overall["sql"].abstention_accuracy == 1.0
    assert evaluation.baseline_overall["semantic"].false_match_rate == 1.0

    report = render_report(evaluation)
    assert "Insufficient-evidence queries: 1" in report
    assert "## Before vs after no-match handling" in report
    assert "## Threshold calibration (dev split only)" in report
    assert "False-match rate" in report
    assert "Abstention accuracy" in report
