# AI Real Estate Assistant

An AI-powered natural-language property search assistant for Addis Ababa.
A user writes a request in English, Amharic, or mixed language; Gemini extracts
structured search requirements; Pydantic validates them; and the backend
resolves the area and queries the PostgreSQL property inventory.

The core rule is **the LLM proposes, the backend decides**. The model never
receives database access and never supplies property rows. All returned
properties come from SQL queries.

> **Current status: Week 3 implementation complete; live provider verification
> blocked.**
> The repository contains a working PostgreSQL inventory, property API,
> Gemini-backed extraction, a bounded agent loop, five permission-aware tools,
> persistent conversation history, and per-turn tracing. Automated tests pass.
> Live Gemini verification is blocked by provider HTTP 503/504 responses, so no
> successful live tool-calling interaction or live model accuracy is claimed.
> A chat HTTP endpoint, consent UI, messaging channels, lead administration, and
> deployment are **not implemented yet**.

---

## What is implemented

- Read-only property listing and detail endpoints backed by PostgreSQL.
- Pydantic contracts for `Requirements` and `Clarification`.
- Provider-independent `LLMClient` contract plus a deterministic fake client.
- Google Gemini adapter using the official `google-genai` SDK.
- 40 labeled synthetic extraction cases: 30 development, 10 held-out.
- 10 separate synthetic Week 3 tool-selection cases.
- Exact-match, per-field, clarification, language, and failure-category metrics.
- A separate tool-selection evaluator that captures model tool calls without
  executing handlers or touching PostgreSQL.
- PostgreSQL area resolution using canonical names and aliases.
- A backend search flow from free-text message to database rows.
- A bounded hand-written agent loop with a default five-iteration limit.
- Five permission-aware tools:
  - `search_properties`
  - `get_property_details`
  - `save_customer_lead`
  - `create_viewing_request`
  - `handoff_to_agent`
- Persistent conversation history and per-turn traces.
- Conversation-bound consent records for lead capture.
- Trusted authorization before storing viewing/handoff contact details.
- Best-effort PII redaction in persisted tool-call arguments and trace text.
- 392 automated tests, including PostgreSQL-backed integration tests.

Not implemented: chat HTTP endpoint, frontend, consent UI, lead administration,
WhatsApp/Telegram integration, authentication, or production deployment. See
[`docs/project-plan.md`](docs/project-plan.md) for the wider roadmap.

## Week 3 acceptance checklist

| Requirement | Status | Evidence |
|---|---|---|
| Provider-neutral LLM contracts | Complete | `app/llm/client.py`; unit tests |
| Gemini tool-calling adapter | Complete | `app/llm/gemini.py`; mocked tests; live provider blocked |
| Tool registry and permission allow-list | Complete | `app/agent/tools.py`; unit/integration tests |
| Five real-estate tools | Complete | property and action tool modules; tests |
| Pydantic argument validation | Complete | tool argument models; malformed-argument tests |
| Bounded agent loop | Complete | `app/agent/runtime.py`; iteration-limit tests |
| Trusted consent enforcement | Complete | conversation-bound consent; cross-conversation tests |
| Conversation persistence | Complete | `conversations`/`conversation_messages`; integration tests |
| Turn tracing | Complete | `turn_traces`; persisted trace tests |
| Error handling | Complete | safe provider/tool/persistence outcomes; tests |
| Malformed-argument demonstration | Complete | persisted invalid-argument trace; handler spy |
| Ten-case tool-selection evaluation | Complete infrastructure; live result blocked | dataset, evaluator, 13 tests; live HTTP 504 |

**Live verification status:** blocked by external Gemini availability. The
implementation and automated tests are complete, but no successful live
tool-calling interaction or live model accuracy has been demonstrated.

## Architecture

```text
User message
    │
    ▼
app/llm/extraction.py
    │  system prompt, response schema, one retry
    ▼
app/llm/gemini.py  (google-genai SDK)
    │  structured JSON response
    ▼
Pydantic validation: Requirements | Clarification
    │
    ├── Clarification ──► one customer-facing question (no database access)
    │
    ▼
app/db/search.py
    │  exact area/alias resolution against PostgreSQL
    │  SQL filters for listing type, property type, price, bedrooms
    ▼
PostgreSQL property inventory
    │
    ▼
Database-backed results
```

`app/llm/search_flow.py` wires extraction, area resolution, and property search
together as a Python function. There is no chat HTTP endpoint yet.

### Agent runtime

`app/agent/runtime.py` exposes:

```python
run_agent(conversation_id, user_message, *, client, ...)
```

Flow:

```text
Conversation history
    │
    ▼
run_agent()
    │  load history + append user message
    │  create turn trace
    ▼
Gemini with authorized tool definitions
    │
    ├── final text ──────────────────────────► grounding check
    │                                              │
    │                                  passed ─────┴──── blocked → safe fallback
    │                                              ▼
    │                                      persist assistant reply
    │
    └── tool call(s)
            │
            ▼
      ToolRegistry
      - unknown/permission checks
      - Pydantic argument validation
      - trusted ToolContext
            │
            ▼
      Python tool handler → PostgreSQL
            │
            ▼
      structured ToolResult
            │
            ▼
      append tool result → Gemini again
            │
            └── repeat up to LLM_MAX_ITERATIONS (default 5)
```

The model never executes SQL or Python directly. Tool errors are returned to
Gemini as structured results so it can recover or explain the problem. Final
replies are checked by the deterministic grounding checker against successful
tool results from the current turn only; unverified property claims are replaced
with a safe fallback rather than returned or persisted to history. Provider
failures, empty responses, and iteration exhaustion produce safe customer replies
and a failed-turn trace.

### Module responsibilities

| Module | Responsibility |
| --- | --- |
| `app/llm/client.py` | Provider-independent `LLMClient` protocol, request/response models, usage, and error classes. |
| `app/llm/requirements.py` | Pydantic `Requirements`, `Clarification`, and `ExtractionResult` contracts. |
| `app/llm/extraction.py` | Extraction prompt, JSON parsing, Pydantic validation, one retry, and the clarification policy. |
| `app/llm/gemini.py` | Official Google Gemini adapter: schema adaptation, timeout mapping, token usage, provider error mapping, temperature 0 for structured extraction. |
| `app/llm/fake.py` | Deterministic fake client used by unit tests; makes no network calls. |
| `app/llm/search_flow.py` | `search_from_message()`: extraction → clarification or area resolution → property search. |
| `app/db/search.py` | Reusable `resolve_area()` and `search_properties()` query helpers. |
| `app/api/properties.py` | `GET /properties` and `GET /properties/{id}`; uses the shared search helper. |
| `app/llm/evaluation.py` | JSONL loader, scoring, failure categories, Markdown reports, and the guarded live CLI. |
| `app/agent/runtime.py` | Bounded model → tool → model loop, grounding checks, safe fallbacks, history loading, and trace completion. |
| `app/grounding/checker.py` | Deterministic claim verification against successful current-turn tool results. |
| `app/agent/tools.py` | `RegisteredTool`, `ToolRegistry`, permission allow-list, argument validation, safe errors, and trusted `ToolContext`. |
| `app/agent/real_estate_tools.py` | Read-only property search/detail tools and JSON-safe serializers. |
| `app/agent/action_tools.py` | Consented lead, viewing-request, and handoff tools. |
| `app/agent/registry.py` | Combined five-tool registry for the agent loop. |
| `app/db/actions.py` | Transactional lead, consent, viewing, and handoff writes. |
| `app/db/conversations.py` | Conversation/message persistence and turn-trace helpers. |
| `app/db/models/` | SQLAlchemy models for properties, areas, action records, conversations, and traces. |
| `app/db/seed.py` | Idempotent synthetic seed data: 10 areas, 25 aliases, 50 properties. |

## Technology stack

| Area | Technology |
| --- | --- |
| Language / packaging | Python 3.12+, `uv`, `pyproject.toml`, `uv.lock` |
| Web framework | FastAPI |
| Database | PostgreSQL 16 (Docker Compose service `db`) |
| ORM / migrations | SQLAlchemy 2.x, Alembic |
| Validation | Pydantic v2 |
| LLM provider | Google Gemini via the official `google-genai` SDK |
| HTTP / client | `httpx` (tests), `psycopg` 3 (PostgreSQL driver) |
| Testing | pytest |
| Configuration | `python-dotenv`, `.env` |

`google-genai` is pinned in `pyproject.toml`/`uv.lock` as `>=3.0.0`. The
evaluation reports in this repository were produced with
`gemini-3.1-flash-lite` because the free-tier quota for newer Flash models was
exhausted.

## Evaluation methodology

The evaluation set contains **40 synthetic messages**:

- 30 development cases in `eval/cases/dev.jsonl`
- 10 held-out cases in `eval/cases/held_out.jsonl`
- English, Amharic, and mixed English–Amharic coverage

Each case has an expected result: either validated `Requirements` or a single
`Clarification` question. The runner reports:

- exact-match accuracy: result type and full value must match;
- outcome-type accuracy: `Requirements` vs `Clarification` only;
- per-field accuracy for area, min/max budget, property type, bedrooms, listing
  type, and furnished;
- clarification-policy accuracy and exact-question accuracy;
- language-specific results and failure categories.

Per-field accuracy treats `null` as the meaningful label "unknown", but also
reports a non-null-only accuracy so easy null-null matches do not inflate the
result. Area comparison is exact and raw; aliases are not normalized in
evaluation.

Development cases were used to improve prompts and policy. **Held-out results
are the more honest estimate of generalization.** Two cases are flagged
`needs_human_review` (`DEV-024`, `HELD-010`); their labels remain provisional,
and a separate metric excludes them.

## Evaluation results

Model: `gemini-3.1-flash-lite`

Evaluation date: 2026-11-09

| Metric | Development | Held-out | Combined |
| --- | ---: | ---: | ---: |
| Exact match | 30/30 (100%) | 6/10 (60%) | 36/40 (90%) |
| Outcome type | 30/30 (100%) | 9/10 (90%) | 39/40 (97.5%) |
| Requirements exact | 18/18 (100%) | 5/7 (71.4%) | 23/25 (92%) |
| Clarification policy | 12/12 (100%) | 2/3 (66.7%) | 14/15 (93.3%) |
| Exact clarification question | 12/12 (100%) | 1/3 (33.3%) | 13/15 (86.7%) |

Reports:

- [Development report](eval/reports/final/dev.md)
- [Held-out report](eval/reports/final/held_out.md)
- [Combined report](eval/reports/final/combined.md)
- [Initial development baseline](eval/reports/dev-baseline-lite.md) — 19/30
  exact matches before the development-driven improvements

**The 60% held-out exact-match score is the honest generalization estimate.**
The 100% development score reflects in-sample iteration. The 90% combined score
is useful for reporting the complete set, but it must not be presented as the
model's generalization accuracy.

## Week 3 tool-selection evaluation

This evaluation is separate from Week 2 extraction accuracy.

- Dataset: `eval/cases/tool_selection.jsonl` — exactly 10 synthetic messages.
- Coverage: all five tools plus no-tool, ambiguous, missing-information, and
  prompt-injection cases.
- The evaluator captures model tool calls without executing any tool handler or
  writing to PostgreSQL.
- It checks tool choice, Pydantic argument validity, required arguments,
  expected argument values, no-tool decisions, and trusted-only argument keys.
- Live report: [tool-selection-live.md](eval/reports/tool-selection-live.md).

The live run was **blocked** by a provider HTTP 504 before any tool call. The
report therefore contains no actual model tool-selection accuracy; it must not
be interpreted as a model-quality result.

## Week 4 grounding and retrieval evaluation

- `app/grounding/checker.py` deterministically verifies property claims against
  successful tool results from the current turn; report:
  [eval/reports/grounding.md](eval/reports/grounding.md) (`38/38` passed).
- `app/retrieval/` contains the SQL vs. semantic vs. hybrid experiment,
  evidence-gated relevance policy, dev-only threshold calibration, and explicit
  `match` / `no_match` / `insufficient_evidence` outcomes. Reports:
  [eval/reports/retrieval.md](eval/reports/retrieval.md) (live Gemini) and
  [eval/reports/retrieval-local.md](eval/reports/retrieval-local.md) (offline
  local fallback).
- Decision: keep SQL as the production retrieval path and hybrid retrieval
  experimental/disabled by default. Exact constraints are mandatory;
  descriptive requirements that listing data cannot verify return
  `insufficient_evidence` instead of arbitrary matches or a false no-match
  claim. Details:
  [docs/decisions/rag-retrieval-decision.md](docs/decisions/rag-retrieval-decision.md).

## Database integration

- Area resolution is owned by `app/db/search.py`.
- Canonical names and aliases are matched exactly, after trimming and
  lower-casing.
- The original raw area text is preserved on `Requirements.area`; resolution
  adds only `area_id`, canonical name, and matched alias.
- Unknown areas return no properties rather than silently dropping the area
  filter.
- Property filters are applied in SQL: listing type, property type, min/max
  price, bedrooms, and status where supplied by the API.
- Consent, leads, viewing requests, handoffs, conversations, messages, and turn
  traces are persisted in PostgreSQL.
- Lead capture requires a granted `lead_capture` consent record that belongs to
  the current conversation, supplied through trusted `ToolContext`, never
  through model arguments.
- Legacy consent records without a conversation association cannot authorize
  new leads.
- Viewing-request and handoff contact details require separate trusted
  `contact_storage_authorized` context; lead-capture consent is not reused for
  those purposes.
- Conversation messages are isolated by `conversation_id`; traces record model,
  tokens, latency, tool events, errors, grounding results/violations, and outcome.
- Runtime grounding uses only successful tool results from the current turn;
  previous conversation turns are never current-turn evidence.
- Sensitive contact arguments in persisted tool calls and traces are redacted,
  including `preferred_time_text`. Trace user/assistant text is best-effort
  redacted for phone numbers and email addresses.
- Conversation history retains message text needed for continuity.
- The database is the source of truth. The LLM never supplies rows, prices,
  addresses, or availability.
- The 50 seeded properties are **fictional demonstration data**, not verified
  live listings.

## Setup

Prerequisites: Python 3.12+, `uv`, Docker with Docker Compose, and a Gemini API
key for live extraction.

```bash
# 1. Install Python dependencies
uv sync

# 2. Create local configuration
cp .env.example .env
# Edit .env:
#   DATABASE_URL=postgresql+psycopg://realestate:change-me@localhost:5432/realestate
#   LLM_API_KEY=<your Gemini API key>
#   LLM_MODEL=<optional model override>

# 3. Start PostgreSQL
docker compose up -d db

# 4. Apply migrations
uv run alembic upgrade head

# 5. Seed the synthetic inventory (idempotent)
uv run python scripts/seed.py

# 6. Start the API (optional for the NLU milestone)
uv run uvicorn app.main:app --reload
```

The API is read-only:

- `GET /health`
- `GET /properties`
- `GET /properties/{id}`
- Interactive docs: `http://127.0.0.1:8000/docs`

`.env` is ignored by Git. Never commit real keys or credentials. `.env.example`
contains placeholders only.

## Testing

With PostgreSQL running:

```bash
uv run pytest -o addopts= --tb=no -q
```

Expected result: **392 passed**. Unit tests do not make live Gemini calls. The
integration suite needs the Docker database and seeded inventory.

## Running the evaluation

The evaluation CLI refuses to call a provider without `--live`:

```bash
# Development only
uv run python -m app.llm.evaluation \
  --split dev --live --model gemini-3.1-flash-lite --delay-seconds 4

# Held-out only
uv run python -m app.llm.evaluation \
  --split held_out --live --model gemini-3.1-flash-lite --delay-seconds 4

# Development, held-out, and combined reports from one run
uv run python -m app.llm.evaluation \
  --split all --live --model gemini-3.1-flash-lite --delay-seconds 4 \
  --output-dir eval/reports/my-run
```

- `--live` is mandatory before any real provider request.
- Without `--output`/`--output-dir`, the report is printed to stdout.
- `--output-dir` writes `dev.md`, `held_out.md`, and `combined.md` for
  `--split all`.
- Use a new output directory to preserve the committed reports.
- `--delay-seconds` spaces requests for Gemini free-tier rate limits.
- The model override defaults to the adapter default (`gemini-3.8-flash`) when
  omitted; the committed results used `gemini-3.1-flash-lite`.
- No API key is printed or included in reports.
- Normal unit tests never make live API calls.

### Week 3 tool selection

```bash
uv run python -m app.agent.tool_selection_evaluation \
  --live --delay-seconds 4 \
  --output eval/reports/tool-selection.md
```

This runner captures requested tool calls without executing any tool handler or
writing to PostgreSQL. Without `--live` it exits before creating a provider
client. It stops after the first provider error rather than retrying repeatedly.

## Limitations

- **Held-out exact match is 60%**, not 90%. The combined figure is not a
  generalization estimate.
- Amharic `ቤት` ("house") is sometimes classified as `apartment`.
- The model sometimes infers sale/rent when the message does not state it
  (held-out `HELD-003`).
- Irrelevant-message handling is inconsistent; an Amharic restaurant request
  was answered with a buy/rent question instead of a property-search redirect.
- Area matching is exact only. There is no fuzzy matching or child-area
  expansion.
- `furnished` is extracted, but the property search does not apply a furnished
  filter yet.
- Human-review labels (`DEV-024`, `HELD-010`) remain provisional.
- Gemini free-tier quotas vary by model and day; the committed evaluation used
  `gemini-3.1-flash-lite`. Newer Flash models were rate-limited or unavailable
  during evaluation.
- All properties are synthetic demonstration data. There are no live listings.
- There is no production deployment, chat HTTP endpoint, frontend, consent UI,
  or messaging integration yet.
- The agent runtime is a Python API, not an HTTP chat service. A trusted caller
  must record consent for the same conversation and supply
  `ToolContext(consent_id=...)`; lead capture otherwise returns
  `consent_required`.
- Consent records without a conversation association are treated as legacy and
  cannot authorize new leads.
- Viewing-request and handoff contact storage requires separate trusted
  `contact_storage_authorized=True` context. There is no separate consent-record
  purpose/audit row for those contact-storage authorizations yet.
- Trace PII redaction is best-effort regex-based; it does not detect every phone
  format, names, addresses, or other personal information.
- Conversation history retains full user/assistant message content for
  continuity, so customer PII can still exist there until a retention/deletion
  policy is added.
- Viewing requests store free-text preferred times; no structured date/time
  validation exists yet.
- Viewing requests and handoffs are not linked to a lead or conversation record.
- Duplicate lead prevention is application-level; there is no unique database
  constraint for concurrent requests.
- Trace cost is stored as `NULL` because no reliable pricing table is configured.
- The Week 3 tool-selection live evaluation is currently blocked by provider
  HTTP 504; no actual model tool-selection accuracy is available yet.
- The controlled live `search_properties` integration attempt is blocked by
  provider HTTP 503 before any model response or tool call.

## Project documentation

- [Database data dictionary](docs/data-dictionary.md)
- [Project plan](docs/project-plan.md)
- [Search evaluation cases](eval/cases/search.jsonl)
- [NLU development cases](eval/cases/dev.jsonl)
- [NLU held-out cases](eval/cases/held_out.jsonl)
- [Tool-selection cases](eval/cases/tool_selection.jsonl)
- [Tool-selection live report](eval/reports/tool-selection-live.md)
