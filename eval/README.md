# Search evaluation cases

## Week 4 evaluation assets

- `eval/cases/grounding.jsonl` — 38 labeled deterministic grounding cases with
  reply, current-turn tool results, expected `grounded` value and violation
  signature, and rationale.
- `eval/cases/retrieval.jsonl` — 42 labeled retrieval queries (24 dev, 18
  held-out): 30 valid-match, 7 genuine no-match/near-match, and 5
  insufficient-evidence cases. Coverage includes structured filters, descriptive
  amenities, descriptions, mixed filters/descriptions, strict no-match
  constraints, near matches, and unverifiable descriptive requirements. Each
  row has `sql_filters`, `relevant_ids`, `expected_behavior`, and `why`.
- `eval/reports/grounding.md` — generated deterministic grounding report.
- `eval/reports/retrieval.md` — live Gemini embedding comparison with in-memory
  cosine ranking, evidence gating, dev-calibrated thresholds, before/after
  metrics, and abstention metrics; not a pgvector benchmark.
- `eval/reports/retrieval-local.md` — deterministic hashed-TF-IDF fallback for
  offline reproduction.
- `docs/decisions/rag-retrieval-decision.md` — evidence-backed Week 4
  SQL/semantic/pgvector decision note, including no-match and
  insufficient-evidence behavior.

Run from the repository root:

```bash
uv run python -m app.grounding.evaluation --output eval/reports/grounding.md
uv run python -m app.retrieval.evaluation \
  --embeddings local --output eval/reports/retrieval-local.md
uv run python -m app.retrieval.evaluation \
  --embeddings gemini --live --output eval/reports/retrieval.md
```

The retrieval runner reads seeded properties using a read-only session and
never creates migrations or writes database rows.

## Search evaluation cases

`eval/cases/search.jsonl` contains 15 direct API search cases for
`GET /properties`. They follow the project's case conventions from
`docs/project-plan.md` (`id`, `category`, `input`, `expected`, `held_out`) and
add `request` and `why` so each case is executable and self-explanatory.

## JSONL format

- One UTF-8 JSON object per line.
- No JSON array, comment lines, or blank lines.
- Every object has these fields:

| Field | Type | Meaning |
| --- | --- | --- |
| `id` | string | Unique case ID, `search-001` through `search-015`. |
| `category` | string | Always `search` for this file. |
| `input` | string | Human-readable description of the search intent. |
| `request` | object | Exact read-only API request. |
| `request.method` | string | Always `GET`. |
| `request.path` | string | Always `/properties`. |
| `request.query` | object | Query parameters passed to the API. |
| `expected` | object | Expected HTTP and response behavior. |
| `why` | string | Why the case matters. |
| `held_out` | boolean | Reserved for a future held-out split. All are `false` today. |

### Expected list results

Successful list cases use:

```json
{
  "status_code": 200,
  "result_type": "list",
  "count": 1,
  "ids": [347],
  "seed_codes": ["SYNTH-002"],
  "assertions": [
    {"path": "listing_type", "equals": "sale"},
    {"path": "price_etb", "lte": 20000000}
  ]
}
```

- `status_code` is the required HTTP status.
- `result_type` is `list` for successful searches and `error` for validation failures.
- `count` is the expected number of returned items.
- `ids` is the expected ordered list of current database IDs.
- `seed_codes` is the stable synthetic code embedded in each seeded title.
  Current IDs can change if the database is rebuilt; seed codes should remain stable.
- `assertions` are field checks applied to every returned item. Supported operators
  in this file are `equals`, `gte`, and `lte`. Dot paths such as `area.name` refer
  to nested response fields.
- An empty successful result uses `count: 0`, `ids: []`, `seed_codes: []`, and
  no assertions.

### Expected validation errors

Invalid-input cases use a clearly different shape:

```json
{
  "status_code": 422,
  "result_type": "error",
  "error": {"detail_contains": "min_price must be less than or equal to max_price"}
}
```

## Verification status

These 15 cases were manually validated with a one-off FastAPI `TestClient`
script against the current seeded PostgreSQL database on 2026-10-20. They are
not run by an automated evaluation runner, and no such runner exists in this
milestone.

The current database contains 10 areas, 25 aliases, and 50 synthetic properties.
The seeded property IDs used above are a snapshot of that database.

## Limitations

- These cases test the HTTP search API directly; they do not test natural-language
  extraction or the future AI agent.
- There is no held-out split yet, so every case has `held_out: false`.
- Only one validation-error case is included. The pytest suite covers more
  validation combinations.
- Expected `ids` are tied to the current seeded database. `seed_codes` provide a
  stable alternative for future reruns.
