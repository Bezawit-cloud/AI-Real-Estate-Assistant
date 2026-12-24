# Week 4 decision: SQL, semantic retrieval, no-match handling, and pgvector

Date: 2026-12-24

Dataset: `eval/cases/retrieval.jsonl` (42 labeled queries: 24 dev, 18
held-out; 30 valid-match queries, 7 genuine no-match queries, and 5
insufficient-evidence queries).

Reports:

- [Gemini embedding report](../../eval/reports/retrieval.md) — live
  `gemini-embedding-001`, 768 dimensions, in-memory cosine index.
- [Local fallback report](../../eval/reports/retrieval-local.md) —
  deterministic hashed TF-IDF, 512 dimensions.

## Decision

**Keep SQL as the production retrieval path. Keep hybrid retrieval only as an
experimental, disabled-by-default candidate for descriptive/free-text queries;
do not replace SQL with pure semantic retrieval. Drop/defer pgvector adoption
for Week 4.**

The no-match and insufficient-evidence policy is now explicit:

1. Exact structured constraints (listing type, property type, area, price,
   bedrooms, status) are mandatory and are never silently relaxed.
2. Retrieval returns one of four explicit outcomes: `match`, `no_match`,
   `insufficient_evidence`, or `error` (provider/tool failures remain separate
   from retrieval outcomes and are never presented as a match or a no-match).
3. `no_match` means the exact constraints cannot be satisfied (for example an
   unknown area or an empty strict-filter result). `insufficient_evidence`
   means a descriptive requirement such as "quiet" or "near a school" cannot
   be verified from the available listing data, or no structured criteria were
   supplied to the agent search tool.
4. Agent `search_properties` requires at least one structured criterion; an
   unfiltered call returns `insufficient_evidence` / `no_structured_criteria`
   with zero properties instead of arbitrary records.
5. Alternatives relax one structured constraint at a time, are returned in a
   separate `alternatives` list with `is_match: false` and the unmet
   requirement, and never appear in `properties` or `count`.
6. `GET /properties` retains its existing browse behavior; the agent-tool
   outcome contract does not change the browse API.
7. SQL remains the production search path. Because exact SQL filters cannot
   verify descriptive/free-text requirements, SQL abstains with
   `insufficient_evidence` for those queries instead of presenting structurally
   matching rows as genuine matches. Hybrid remains experimental and disabled
   by default in the agent runtime.

## Evidence

### Final retrieval quality after no-match handling

From `eval/reports/retrieval.md` (live Gemini embeddings, k = 5, 30
positive-label queries, 12 non-match cases):

| Method | Precision@5 | Recall@5 | MRR | nDCG@5 | No-match abstention | False-match rate | Abstention accuracy | Status accuracy | Median latency (ms) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| SQL | 0.107 | 0.300 | 0.300 | 0.300 | 1.000 | 0.000 | 1.000 | 0.500 | 6.15 |
| Semantic | 0.420 | 0.994 | 1.000 | 1.000 | 1.000 | 0.000 | 1.000 | 1.000 | 371.43 |
| Hybrid | 0.420 | 0.994 | 1.000 | 1.000 | 1.000 | 0.000 | 1.000 | 1.000 | 377.62 |

The SQL relevance averages intentionally drop for descriptive positive-label
queries: SQL now abstains instead of returning rows whose descriptive
requirements it cannot verify. The improvement in safety is reflected in the
false-match rate (`0.000`) and abstention accuracy (`1.000`).

### Where each approach performs best

Category breakdown from the live Gemini report (k = 5). Precision/recall/MRR/nDCG
are shown for positive-label categories; `n/a` means the category contains only
non-match cases and is measured by status accuracy.

| Category | Cases | SQL best behavior | Semantic / Hybrid behavior |
|---|---:|---|---|
| `structured_filter` | 9 | Precision 0.356, recall 1.000, MRR/nDCG 1.000, status accuracy 1.000 | Identical quality; adds embedding latency without a gain |
| `descriptive_amenity` | 7 | Abstains with `insufficient_evidence` (status accuracy 0.000) | Precision 0.771, recall 0.976, MRR/nDCG 1.000, status accuracy 1.000 |
| `descriptive_description` | 6 | Abstains with `insufficient_evidence` (status accuracy 0.000) | Precision 0.233, recall 1.000, MRR/nDCG 1.000, status accuracy 1.000 |
| `mixed_filter_description` | 8 | Abstains with `insufficient_evidence` (status accuracy 0.000) | Precision 0.325, recall 1.000, MRR/nDCG 1.000, status accuracy 1.000 |
| `no_relevant_match` | 4 | Status accuracy 1.000 | Status accuracy 1.000 |
| `near_match` | 4 | Status accuracy 1.000 | Status accuracy 1.000 |
| `insufficient_evidence` | 4 | Status accuracy 1.000 | Status accuracy 1.000 |

- **SQL is best** for exact structured filters, numeric comparisons, and
  latency: it is the only production path that directly enforces listing type,
  property type, area, price, bedrooms, and status, and it runs in ~6 ms without
  an external dependency. Its deliberate weakness is descriptive requirements,
  where it abstains instead of guessing.
- **Semantic retrieval is best** for descriptive amenities and free-text
  descriptions, where it reaches MRR/nDCG 1.000 and recall 0.976–1.000 versus
  SQL status accuracy 0.000 for those categories. Its precision is lower for
  broad description/mixed categories because the cutoff returns extra
  k-5 candidates.
- **Hybrid retrieval is best** as the safe architecture for descriptive queries
  that also carry structured constraints: strict SQL constraints are applied
  before ranking, and then evidence and score gates decide whether to return
  matches or abstain. On this 50-property corpus it ties semantic quality
  because both enforce the same strict candidate gate; its expected advantage
  is efficiency and constraint safety on larger corpora.
- **Pure semantic without the gate** performed worse on the before baseline:
  false-match rate 1.000 and abstention accuracy 0.000. That is why semantic
  and hybrid must share the strict SQL gate and cannot replace SQL.

### Before vs after no-match handling

Both phases use the same 42-case dataset. **Before** is the ungated top-k
baseline with no evidence gate, threshold, or outcome status. **After** adds
strict constraint gates, evidence checks, dev-calibrated thresholds, and
explicit `no_match` / `insufficient_evidence` outcomes.

| Method | Phase | Precision@5 | Recall@5 | nDCG@5 | False-match rate | Abstention accuracy | Median latency (ms) |
|---|---|---:|---:|---:|---:|---:|---:|
| SQL | before | 0.313 | 0.810 | 0.773 | 0.417 | 0.583 | 6.15 |
| SQL | after | 0.107 | 0.300 | 0.300 | 0.000 | 1.000 | 6.15 |
| Semantic | before | 0.400 | 0.972 | 0.955 | 1.000 | 0.000 | 371.43 |
| Semantic | after | 0.420 | 0.994 | 1.000 | 0.000 | 1.000 | 371.43 |
| Hybrid | before | 0.413 | 0.989 | 0.995 | 0.417 | 0.583 | 377.59 |
| Hybrid | after | 0.420 | 0.994 | 1.000 | 0.000 | 1.000 | 377.62 |

The local hashed-TF-IDF report shows the same pattern with much lower latency:

| Method | Phase | Precision@5 | Recall@5 | nDCG@5 | False-match rate | Abstention accuracy | Median latency (ms) |
|---|---|---:|---:|---:|---:|---:|---:|
| SQL | before | 0.313 | 0.810 | 0.773 | 0.417 | 0.583 | 6.79 |
| SQL | after | 0.107 | 0.300 | 0.300 | 0.000 | 1.000 | 6.79 |
| Semantic | before | 0.320 | 0.791 | 0.705 | 1.000 | 0.000 | 0.61 |
| Semantic | after | 0.420 | 0.994 | 1.000 | 0.000 | 1.000 | 0.62 |
| Hybrid | before | 0.380 | 0.949 | 0.956 | 0.417 | 0.583 | 6.19 |
| Hybrid | after | 0.420 | 0.994 | 1.000 | 0.000 | 1.000 | 6.20 |

### Threshold calibration (dev only)

An evidence gate first requires every descriptive query term to exist in the
corpus and in the candidate listing text. A cosine similarity threshold is then
swept on the 24 development cases only and frozen for the 18 held-out cases.

| Embedding | Method | Selected threshold | Dev status accuracy | Dev false-match rate | Dev precision@5 | Dev recall@5 |
|---|---|---:|---:|---:|---:|---:|
| Gemini | Semantic | 0.337073 | 1.000 | 0.000 | 0.378 | 1.000 |
| Gemini | Hybrid | 0.337073 | 1.000 | 0.000 | 0.378 | 1.000 |
| Local | Semantic | 0.048201 | 1.000 | 0.000 | 0.378 | 1.000 |
| Local | Hybrid | 0.048201 | 1.000 | 0.000 | 0.378 | 1.000 |

Held-out split (18 cases, 12 positive-label queries; Gemini):

| Method | Precision@5 | Recall@5 | MRR | nDCG@5 | False-match rate | Abstention accuracy | Status accuracy |
|---|---:|---:|---:|---:|---:|---:|---:|
| SQL | 0.017 | 0.083 | 0.083 | 0.083 | 0.000 | 1.000 | 0.389 |
| Semantic | 0.483 | 0.986 | 1.000 | 1.000 | 0.000 | 1.000 | 1.000 |
| Hybrid | 0.483 | 0.986 | 1.000 | 1.000 | 0.000 | 1.000 | 1.000 |

The held-out split confirms the pattern on this synthetic corpus: semantic and
hybrid ranking answer descriptive queries, while SQL abstains rather than
guessing. The thresholds are thin-sample artifacts: the development sweep has a
wide separation for Gemini (roughly 0.337 vs. 0.680) but the corpus is only 50
synthetic properties, so thresholds must be recalibrated before production use.

### Embeddings and pgvector value assessment (Task 6)

**Decision: keep embeddings/hybrid as an experimental evaluation path only; defer
pgvector adoption for Week 4.**

Evidence:

- **Quality value:** semantic/hybrid ranking is the only approach that answers
  descriptive queries without returning unverified matches, reaching recall
  0.994 and MRR/nDCG 1.000 overall after gating. However, most of that gain is
  concentrated in the synthetic descriptive categories; exact structured
  queries gain nothing over SQL (identical 1.000 recall/nDCG).
- **Operational cost:** live Gemini query embedding adds ~371 ms median per
  query (~60x SQL's ~6 ms) plus ~4.2 s one-time document embedding for only 50
  properties. It also introduces an external API dependency, quota/cost, and
  threshold-calibration maintenance.
- **Local alternative:** hashed TF-IDF reproduces the quality pattern on this
  small synthetic corpus at sub-millisecond latency, but it is a lexical
  fallback and not evidence that lexical matching would generalize to real
  listing language.
- **pgvector value:** pgvector would add database extension installation,
  schema/migration work, vector indexing, and operational complexity. The
  in-memory cosine experiment already costs only ~0.30 ms (local) / ~0.44 ms
  (Gemini) of vector scoring for 50 properties, with a ~100–150 KB payload. The
  `vector` extension and Python `pgvector` package are not installed or
  available here, and task rules forbid migrations/schema changes. At the
  current corpus size and with no production hybrid rollout, pgvector's
  complexity is not justified. Revisit only when the corpus grows enough to
  need indexed database vectors and the deployment can install the extension.

### Performance

From the live Gemini report:

- SQL median latency: **6.15 ms** (mean 7.14 ms).
- Semantic median latency: **371.43 ms** (mean 416.42 ms), including one live
  query-embedding request per query and in-memory cosine scoring.
- Hybrid median latency: **377.62 ms** (mean 423.03 ms).
- Document setup: 50 properties embedded in 4,186.1 ms total (~83.7 ms/document);
  embedding dimension 768; raw vector payload estimate 150 KB.
- Local fallback: query embedding median 0.27 ms, vector scoring median 0.30 ms,
  document setup ~16 ms for the 50-property corpus.

The external embedding API dominates live latency; in-memory vector scoring is
sub-millisecond.

### pgvector feasibility probe

Read-only checks recorded in the report:

| Check | Result |
|---|---|
| `pg_extension` contains `vector` | no |
| `pg_available_extensions` lists `vector` | no |
| Python `pgvector` package installed | no |
| Actual pgvector candidate benchmarked | no |

Because the extension is unavailable and this task forbids migrations and
destructive database operations, no vector column, index, or pgvector query was
created. An in-memory cosine index over the 50 seeded properties was used only
to measure embedding and ranking quality.

## Known limitations

- Properties and labels are synthetic; 42 queries are too small to establish
  production calibration. Held-out results are reported separately from dev.
- SQL does not verify descriptive requirements, so it deliberately abstains
  with `insufficient_evidence` on those queries. Hybrid is still experimental
  and not enabled by default in the agent runtime.
- The core rule-based evidence gate checks exact term presence in listing text;
  it is deterministic and auditable but not a semantic parser, so synonyms or
  negation in descriptions may need stronger evidence handling later.
- pgvector remains untested because the extension and Python package are
  unavailable and database migrations are out of scope.
- Latency is a single-pass local measurement against the seeded database and
  live embedding provider; it is not a production load benchmark.

## Final retrieval architecture (Task 7)

The production architecture remains:

1. **Browse API:** `GET /properties` keeps existing filtered-list behavior and
   is not governed by the agent outcome contract.
2. **Production retrieval:** `app/db/search.py` SQL exact filters are the source
   of truth. Exact constraints are mandatory and never relaxed silently.
3. **Agent search tool:** `search_properties` requires structured criteria and
   returns explicit `match_status` metadata. No structured criteria produces
   `insufficient_evidence` / `no_structured_criteria`; genuine strict-filter or
   unknown-area misses produce `no_match`; rows returned as matches only appear
   under `match`; alternatives live in a separate `alternatives` array with
   unmet requirements and `is_match: false`.
4. **Descriptive requirements:** SQL never fabricates a match for a descriptive
   requirement it cannot verify; it returns `insufficient_evidence`. The
   deterministic grounding checker and runtime prompt prevent unverified
   property claims from being presented as matches.
5. **Experimental path:** embeddings, semantic ranking, hybrid ranking, and
   threshold calibration remain in `app/retrieval/` for evaluation only and are
   disabled by default. Hybrid is the preferred future candidate for
   descriptive queries because it preserves the strict SQL gate, but it must
   first prove value on a larger real corpus and meet latency/cost budgets.
6. **pgvector:** no extension, vector column, index, or migration is added in
   this milestone; adoption is deferred.

## Consequences and next steps

- Keep the existing SQL search path as the source of truth and as the only
  production retrieval path.
- Keep the agent search tool's explicit outcome contract (`match_status`,
  `no_match_reason`, applied filters, and separate labeled alternatives).
- Keep hybrid evaluation available for descriptive-query experiments, but
  require before enabling it:
  - integration into the agent search flow with the same strict constraint gate;
  - calibration on a larger, less synthetic labeled corpus;
  - latency/cost budgeting for live query embeddings.
- Revisit pgvector only if the corpus grows enough to need an indexed database
  vector store and the PostgreSQL deployment can install the `vector`
  extension; that work must be its own migration and benchmark.
- Do not treat the 42-query synthetic results as proof of production RAG
  quality.
