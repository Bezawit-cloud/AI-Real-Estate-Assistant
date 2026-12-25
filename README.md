# AI Real Estate Assistant

An AI-powered natural-language property search assistant for Addis Ababa.
A user writes a request in English, Amharic, or mixed language; Gemini extracts
structured search requirements; Pydantic validates them; and the backend
resolves the area and queries the PostgreSQL property inventory.

The core rule is **the LLM proposes, the backend decides**. The model never
receives database access and never supplies property rows. All returned
properties come from SQL queries.

> **Current status: Week 5 action flows, context budgeting, deterministic
> relative budgets, DNC end-to-end protection, retention policy, handoff
> usability rubric, audit inspection, and deterministic evaluation cases
> implemented; live provider verification blocked.**
> The repository contains a working PostgreSQL inventory, property API,
> Gemini-backed extraction, a bounded agent loop, five permission-aware tools,
> persistent conversation history, per-turn tracing, conversation preferences,
> consent-gated lead capture, viewing requests, and structured human handoffs.
> Automated tests pass. Live Gemini verification remains blocked by provider
> HTTP 503/504 responses, so no successful live tool-calling interaction or live
> model accuracy is claimed. The 30-second handoff target has a reproducible
> structural rubric and 6/6 structural scenario results, but no timed human
> study has been run; the timed target is **not empirically verified**. A chat
> HTTP endpoint, consent UI, messaging channels, administration UI, and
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
- Per-conversation customer preferences with deterministic parsing, partial
  updates, explicit clearing, deterministic relative-budget updates, and
  clarification when no reliable budget reference exists.
- Configurable conversation context management (`LLM_CONTEXT_MAX_MESSAGES`,
  `LLM_CONTEXT_TOKEN_BUDGET`) with a recent-turn window, conservative token
  estimate, complete tool-call/result pair preservation, and deterministic
  safe fallback when the current message cannot fit.
- Full conversation history remains in PostgreSQL; trimming happens only in
  memory for the model request.
- Conversation-bound consent records for lead capture with explicit grant and
  refusal tracking, exact wording, and append-only audit rows.
- Consent-gated `save_customer_lead`, cross-conversation duplicate protection,
  lead lifecycle statuses, and `do_not_contact` enforcement across leads,
  viewing requests, handoffs, deterministic escalation, and model-generated
  tool calls.
- Consent-gated `create_viewing_request` that always creates `requested`, links
  conversation/lead/consent records, prevents same-conversation duplicates, and
  isolates different conversations.
- Trusted-backend-only viewing status transitions
  (`requested -> confirmed/declined`), never model-supplied status arguments.
- Deterministic escalation detection for explicit human requests, complaints,
  legal/financial advice questions, and unanswerable questions.
- Open, structured handoffs with saved preferences, properties discussed,
  escalation reason, consent-gated contact details, and suggested next action.
- Runtime guards preventing false viewing confirmations or claims that a human
  has already responded.
- End-to-end Week 5 workflow, DNC runtime, privacy-retention, and two-customer
  isolation tests exercising the real runtime, tools, and PostgreSQL records
  inside rolled-back transactions.
- Read-only conversation audit helper (`app/audit.py`) and SQL inspection CLI
  (`scripts/inspect_conversation.py`) that mask customer contact details.
- Explicit operational-history retention policy (`app/privacy.py`): raw
  messages are retained verbatim for continuity, structured CRM contact fields
  require current conversation consent, and audit views mask on read. No
  automatic deletion or historical rewrite is performed.
- Reproducible handoff usability rubric (`app/handoff_evaluation.py`) and
  report (`eval/reports/handoff-usability.md`): 6/6 representative scenarios
  pass the structural rubric; timed 30-second human evaluation remains
  unverified.
- 28 executable deterministic Week 5 evaluation cases
  (`eval/cases/week5.jsonl`) run against rolled-back PostgreSQL transactions.
- Best-effort PII redaction in persisted tool-call arguments and trace text.
- 541 unit tests plus PostgreSQL-backed integration tests.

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
| Trusted consent enforcement | Complete | conversation-bound consent flow, exact wording audit, refusal handling, cross-conversation tests |
| Conversation persistence | Complete | `conversations`/`conversation_messages`; integration tests |
| Turn tracing | Complete | `turn_traces`; persisted trace tests |
| Error handling | Complete | safe provider/tool/persistence outcomes; tests |
| Malformed-argument demonstration | Complete | persisted invalid-argument trace; handler spy |
| Ten-case tool-selection evaluation | Complete infrastructure; live result blocked | dataset, evaluator, 13 tests; live HTTP 504 |

**Live verification status:** blocked by external Gemini availability. The
implementation and automated tests are complete, but no successful live
tool-calling interaction or live model accuracy has been demonstrated.

## Week 5 acceptance checklist

| Requirement | Status | Evidence |
|---|---|---|
| End-to-end customer workflow | Complete | `tests/integration/test_week5_e2e_workflow.py`: preferences → updates → consent → lead → viewing request → handoff → audit |
| Conversation context management | Complete | `app/context.py`; recent-turn window, conservative token budget, tool-pair preservation, deterministic fallback; `tests/unit/test_context.py` |
| Relative budget updates | Complete | `app/preferences.py`: deterministic 5/10/20% rules from stored reference; unit, runtime, and `W5-002`/`W5-021`/`W5-022` coverage |
| DNC end-to-end protection | Complete | `tests/integration/test_week5_dnc_runtime.py`; backend/tool/runtime guards; `W5-025` to `W5-027` |
| Raw-message privacy/retention policy | Complete | `app/privacy.py`; refusal/privacy integration test; audit masking and `W5-028`; no schema migration |
| Handoff 30-second usability rubric | Structural complete; timed study unverified | `app/handoff_evaluation.py`, `eval/reports/handoff-usability.md`; 6/6 structural rubric scenarios; no timed human study |
| Two-customer isolation | Complete | `tests/integration/test_week5_customer_isolation.py`: preferences, messages, consent, leads, viewings, and handoff summaries |
| Conversation audit trail from existing records | Complete | `app/audit.py`; audit test in the E2E workflow suite; no schema change |
| Read-only inspection script | Complete | `scripts/inspect_conversation.py`; read-only transaction, masked contact data, no CRM/admin UI |
| At least 15 evaluation cases | Complete | `eval/cases/week5.jsonl` with 28 cases covering all required categories |
| Deterministic evaluation execution | Complete | `app/week5_evaluation.py`; 28/28 passed against rolled-back PostgreSQL |
| Non-destructive verification | Complete | rollback-based integration tests, unit tests, evaluation cases, compilation check, and `git diff --check` |
| Live provider workflow | Blocked | external Gemini HTTP 503/504; not claimed as verified |

### Conversation audit and inspection

`app/audit.py` builds a JSON-serializable, masked audit trail for one
conversation from the existing tables only. It includes persisted messages,
current preferences, reconstructed preference updates, consent wording/timestamp
and decisions, leads with statuses, viewing requests with statuses, and handoffs
with statuses and structured summaries. No new table or migration is used.

Customer names, phone numbers, and email addresses are masked in audit output,
and free-text phone/email patterns plus introduced names are redacted on a
best-effort basis. The audit output also includes the explicit retention-policy
metadata. Raw contact data remains in operational tables and conversation
history for workflow continuity; the audit view is intended for safe inspection
and debugging. This is read-time masking, not retroactive erasure of persisted
history.

Run the read-only inspection CLI from the repository root:

```bash
# List recent conversations with counts only
uv run python scripts/inspect_conversation.py

# Inspect one conversation in a read-only transaction
uv run python scripts/inspect_conversation.py --conversation-id <conversation-id>

# JSON output for scripts or manual review
uv run python scripts/inspect_conversation.py --conversation-id <conversation-id> --json
```

The script opens a read-only PostgreSQL transaction, issues only `SELECT`
queries through `app.audit`, masks contact data, and rolls back before exiting.
It is a developer/operator command-line tool, not a CRM or admin UI.

### Conversation context budget

`app/context.py` prepares the model-visible history while PostgreSQL retains the
complete conversation. The limits are configurable through:

- `LLM_CONTEXT_MAX_MESSAGES` (default `20`): maximum prior conversation messages
  included; the current user message and current-turn tool messages are not
  counted against this prior-history window.
- `LLM_CONTEXT_TOKEN_BUDGET` (default `12000`): total estimated input budget for
  the system prompt, tool definitions, selected prior history, and current
  turn.

The estimator intentionally uses a conservative approximation of one token per
three characters plus per-message/JSON overhead because the repository has no
provider tokenizer dependency. The estimate is not an exact Gemini token count
and must not be treated as one.

The runtime selects a contiguous suffix of complete prior conversation turns,
so older history is excluded while the newest complete turns are retained.
Complete tool-call/tool-result pairs stay together; malformed or orphan tool
messages and leading non-user history are excluded defensively. The current
user message is preserved verbatim. System instructions and trusted persisted
preferences are always rebuilt from trusted Python state rather than history,
so trimming never loses them. If the system prompt, tools, and current turn
cannot fit the configured token budget, the runtime makes no model call,
persists a deterministic safe reply, and records a
`context_budget_exceeded` trace error. No database history is deleted,
truncated, or rewritten.

Limitations: the estimator is approximate; whole-turn trimming can omit an
older large turn even if part of it is short; and very large current-turn tool
results can trigger the deterministic fallback.

### Relative budget updates

`app/preferences.py` applies deterministic rules using the stored budget as the
reference. It prefers `max_budget_etb`; if only `min_budget_etb` exists, it uses
`min_budget_etb`. Only the selected budget field changes; all other preferences
are preserved.

| Request | Deterministic change |
| --- | --- |
| “something cheaper” / “cheaper” / “lower budget” | lower reference by 10% |
| “a little cheaper” / “slightly cheaper” | lower reference by 5% |
| “much cheaper” / “significantly cheaper” | lower reference by 20% |
| “something more expensive” / “increase budget” | raise reference by 10% |
| “a little more expensive” | raise reference by 5% |
| “much more expensive” | raise reference by 20% |

Percentages are rounded to the nearest whole birr with a minimum delta of one
birr. A request with no stored reference budget, a range that would become
invalid, or a numeric delta such as “cheaper by 10k” keeps prior preferences and
returns the clarification `What is your new maximum budget in ETB?`. Explicit
amounts such as “something cheaper under 40k” continue to use the explicit
budget parser and take precedence over relative rules.

### Do-not-contact enforcement

A `do_not_contact` lead for a normalized phone or case-insensitive email is
authoritative across conversations. It blocks new leads (`create_lead` and the
lead tool), viewing requests (`create_viewing_request` and the viewing tool),
handoff contact storage, and model-supplied trusted fields. Runtime deterministic
escalation checks the conversation's latest lead status and omits contact details
from both the handoff row and structured summary when the lead is
`do_not_contact`; existing status remains terminal. End-to-end tests are in
`tests/integration/test_week5_dnc_runtime.py`, and dedicated evaluation cases are
`W5-025`–`W5-027`.

### Raw conversation retention policy

Operational conversation messages are stored verbatim in
`conversation_messages` for continuity and are separate from structured CRM
contact rows (`leads`, `viewing_requests`, and consented contact fields in
`handoffs`). Structured contact rows require current conversation-scoped
consent; refusal records remain in `consent_records`, and no structured lead or
contact row is created. The audit/inspection view masks contact data on read,
and handoff summaries omit unauthorized contact details.

The explicit policy (`app/privacy.py`) is **retain operational history verbatim
and mask on read**. No automatic deletion, rewrite, truncation, or database
cleanup is performed; historical message erasure would require a separately
approved retention workflow or schema change. This means volunteered contact
text remains in the raw operational history even after refusal, while audit,
handoff, and structured-contact boundaries prevent it from becoming a CRM
record or an unauthorized handoff summary. Best-effort redaction is not a claim
of complete historical erasure.

### Handoff usability evaluation

`app/handoff_evaluation.py` defines six rubric elements (customer requirements,
relevant preferences, properties discussed, escalation reason, consent-authorized
contact, and suggested next action) and six representative scenarios. Running:

```bash
uv run python -m app.handoff_evaluation --output eval/reports/handoff-usability.md
```

produces `eval/reports/handoff-usability.md`: all 6/6 scenarios pass the
structural rubric. This is a deterministic structural evaluation, not a timed
human-agent study; the report explicitly marks the 30-second target as **not
empirically verified** until a timed human evaluation is conducted.

### Week 5 deterministic evaluation

```bash
uv run python -m app.week5_evaluation --cases eval/cases/week5.jsonl
uv run python -m app.week5_evaluation --cases eval/cases/week5.jsonl --json
```

Each JSONL case uses the real runtime, tool handlers, and PostgreSQL helpers
with a deterministic `FakeLLMClient`; every case runs inside a transaction that
is rolled back. The 28 cases cover multi-turn preference updates, deterministic
relative budget updates/clarification, context window management and preference
preservation, two-customer isolation, consent grant/refusal, lead authorization,
duplicate leads, do-not-contact lead/viewing/handoff prevention, viewing
requests, viewing-confirmation prevention, human escalation, handoff summary
completeness, and contact-data privacy. This is deterministic workflow
evaluation, not a live-model accuracy claim.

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

Before calling the model, the runtime deterministically checks each customer
message for escalation triggers. Explicit requests for a human, complaints,
legal or financial advice questions, and unanswerable questions create a trusted
`open` handoff through backend code, persist a structured summary, and return a
safe deterministic reply. Separate output guards replace model claims that a
viewing is confirmed or that a human has responded.

### Viewing requests and human handoffs

```text
create_viewing_request (trusted ToolContext: conversation_id + consent_id)
    │  verify current granted lead_capture/contact_storage consent
    │  reject do_not_contact and unknown properties
    │  reuse same-conversation duplicate or insert status='requested'
    │  link conversation_id, matched lead_id, and exact consent_id
    ▼
ViewingRequest (status='requested')
    │
    └── trusted backend/admin update_viewing_request_status()
            requested -> confirmed | declined
```

The model cannot submit `status`, `consent_id`, `conversation_id`, or
authorization flags. If the model claims a viewing is confirmed (or submitted
without a successful tool result), the runtime replaces the reply with a safe
non-confirming message.

```text
Customer message
    │
    ├── deterministic escalation trigger detected
    │       explicit human request | complaint |
    │       legal/financial advice | unanswerable question
    │       ▼
    │   backend creates Handoff (status='open', structured summary)
    │   safe reply states a human has not responded yet
    │
    └── model-initiated handoff_to_agent
            verify consent before storing any contact details
            persist summary from trusted preferences/tool results
            return status='open'; never claim a human responded
```

Handoff summaries contain saved preferences/customer requirements, properties
discussed, reason for escalation, consent-gated contact details, and a suggested
next action.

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
| `app/agent/runtime.py` | Bounded model → tool → model loop, consent response handling, grounding checks, safe fallbacks, history loading, and trace completion. |
| `app/grounding/checker.py` | Deterministic claim verification against successful current-turn tool results. |
| `app/agent/tools.py` | `RegisteredTool`, `ToolRegistry`, permission allow-list, argument validation, safe errors, and trusted `ToolContext`. |
| `app/agent/real_estate_tools.py` | Read-only property search/detail tools and JSON-safe serializers. |
| `app/agent/action_tools.py` | Consented lead, viewing-request, and handoff tools. |
| `app/agent/registry.py` | Combined five-tool registry for the agent loop. |
| `app/db/actions.py` | Transactional lead, consent, viewing, and handoff writes; consent validation, lead duplicate/DNC checks, and trusted status transitions. |
| `app/consent.py` | Canonical consent wording, pending-request detection, and explicit yes/no response parsing. |
| `app/viewing.py` | Viewing-request safe replies and confirmation/submission claim checks. |
| `app/handoff.py` | Deterministic escalation trigger detection, handoff summary construction/validation, and human-response claim checks. |
| `app/handoff_evaluation.py` | Reproducible structural rubric and report for representative handoff-summary usability scenarios. |
| `app/context.py` | Configurable recent-turn context window, conservative token estimation, tool-pair preservation, and budget-exceeded fallback. |
| `app/privacy.py` | Explicit operational-message retention policy metadata; no automatic deletion or historical rewrite. |
| `app/db/conversations.py` | Conversation/message persistence and turn-trace helpers; complete history stays in PostgreSQL. |
| `app/db/preferences.py` | Per-conversation preference load/save helpers. |
| `app/preferences.py` | Deterministic preference parsing, merge, clearing, relative-budget rules, and clarification rules. |
| `app/audit.py` | Read-only, masked conversation audit trail builder and text renderers from existing records. |
| `app/week5_evaluation.py` | JSONL loader, deterministic evaluator, report renderer, and CLI for Week 5 workflow cases. |
| `scripts/inspect_conversation.py` | Read-only transaction CLI for inspecting conversations and workflow records with masked contact details. |
| `app/db/models/` | SQLAlchemy models for properties, areas, action records, conversations, preferences, and traces. |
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
  price, bedrooms, furnished, and status where supplied by the API or trusted
  conversation preferences.
- Consent, leads, viewing requests, handoffs, conversations, messages, and turn
  traces are persisted in PostgreSQL.
- Lead capture requires a current granted `lead_capture` consent record that
  belongs to the current conversation and is passed through trusted
  `ToolContext`, never through model arguments. The runtime records consent or
  refusal only from an explicit customer reply to a pending assistant consent
  question, storing the exact wording shown, timestamp, purpose, and
  conversation ID. Refusal supersedes earlier grants and creates no lead.
- Legacy consent records without a conversation association cannot authorize
  new leads.
- `save_customer_lead` reuses a duplicate only within the same conversation;
  matching leads from another conversation return a generic error without
  exposing their ID, status, or contact details. A `do_not_contact` lead for
  the same normalized phone or case-insensitive email blocks new lead creation.
- Lead statuses (`new`, `contacted`, `qualified`, `closed`, `do_not_contact`)
  are changed only by trusted backend/admin logic, never by Gemini tool
  arguments. `do_not_contact` is terminal and blocks future contact storage.
- Viewing-request and handoff contact storage requires a current granted
  conversation-scoped consent record (`lead_capture` or `contact_storage`
  purpose) passed through trusted `ToolContext`; the exact `consent_id` is
  stored on the row. The newest consent across accepted purposes is
  authoritative, so a later refusal supersedes earlier grants. Model-supplied
  consent, conversation, status, and authorization flags are rejected as
  invalid arguments, and legacy or cross-conversation records cannot authorize
  storage.
- Viewing requests always persist with `status = 'requested'` and link to the
  conversation, matched same-conversation lead when available, and consent
  record. Same-conversation duplicates for the same property/contact return the
  existing request; other conversations are isolated. Only trusted backend
  logic may transition `requested -> confirmed/declined`.
- Handoffs always persist with `status = 'open'`, conversation/lead/consent
  links when available, and a structured `summary` JSON object containing
  customer requirements/saved preferences, properties discussed from successful
  tool results, escalation reason, consent-gated contact details, and suggested
  next action. A `do_not_contact` lead blocks handoff contact storage. Runtime
  escalation detection creates handoffs deterministically and never claims a
  human has responded.
- Conversation messages are isolated by `conversation_id`; traces record model,
  tokens, latency, tool events, errors, grounding results/violations, and outcome.
- Customer preferences are stored per conversation in `customer_preferences`.
  Python parses explicit preference statements, updates only changed fields,
  preserves omitted fields, supports explicit clearing, and applies
  deterministic documented relative-budget rules ("something cheaper" lowers
  the stored max budget by 10%; "a little cheaper" 5%; "much cheaper" 20%;
  "something more expensive" raises it by 10%). Missing reference budgets and
  numeric deltas ask for clarification rather than guessing.
- The runtime loads preferences into trusted agent context and passes them
  through `ToolContext.preferences`; `search_properties` treats them as the
  authoritative filter set, including cleared fields. Model-supplied preference
  arguments cannot override persisted state.
- Conversation `updated_at` changes when messages are appended. Failed turns
  persist a safe fallback assistant reply so conversation history remains
  coherent.
- Runtime grounding uses only successful tool results from the current turn;
  previous conversation turns are never current-turn evidence.
- Sensitive contact arguments in persisted tool calls and traces are redacted,
  including `preferred_time_text`. Trace user/assistant text is best-effort
  redacted for phone numbers and email addresses.
- Conversation history retains message text needed for continuity. The explicit
  operational retention policy is retain-verbatim/mask-on-read; no automatic
  deletion or historical rewrite occurs. See `app/privacy.py`.
- Conversation audit and inspection use only existing records in a read-only
  transaction; customer contact fields and free-text patterns are masked in the
  audit view, and audit output includes the retention-policy metadata.
- The model-visible context is bounded in memory by `app/context.py`; complete
  persisted history remains in PostgreSQL and is never deleted or truncated by
  context trimming.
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
#   LLM_CONTEXT_MAX_MESSAGES=<optional prior-message window; default 20>
#   LLM_CONTEXT_TOKEN_BUDGET=<optional estimated total input budget; default 12000>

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

Unit tests do not make live Gemini calls. The integration suite needs the
Docker database and seeded inventory. The unit suite currently has **541
tests**, all passing.

Non-destructive integration coverage for the Week 5 workflow and action safety
can be run separately; these suites use rolled-back transactions or savepoints
and do not use destructive `DELETE` fixtures:

```bash
uv run pytest -o addopts= -q \
  tests/integration/test_viewing_and_handoff_safety.py \
  tests/integration/test_consent_and_lead_safety.py \
  tests/integration/test_schema.py \
  tests/integration/test_alembic_config.py \
  tests/integration/test_property_tools.py \
  tests/integration/test_week5_e2e_workflow.py \
  tests/integration/test_week5_customer_isolation.py \
  tests/integration/test_week5_dnc_runtime.py \
  tests/integration/test_week5_privacy_retention.py \
  tests/integration/test_week5_evaluation_cases.py
```

Some pre-existing integration suites use `DELETE` cleanup fixtures and should
only be run against a disposable/test database.

Run the deterministic Week 5 evaluation separately:

```bash
uv run python -m app.week5_evaluation --cases eval/cases/week5.jsonl
```

Run the handoff structural usability rubric report separately:

```bash
uv run python -m app.handoff_evaluation --output eval/reports/handoff-usability.md
```

Compilation check:

```bash
uv run python -m compileall -q app scripts tests
```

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
- `furnished` is extracted and applied by property search when supplied.
- Human-review labels (`DEV-024`, `HELD-010`) remain provisional.
- Gemini free-tier quotas vary by model and day; the committed evaluation used
  `gemini-3.1-flash-lite`. Newer Flash models were rate-limited or unavailable
  during evaluation.
- All properties are synthetic demonstration data. There are no live listings.
- There is no production deployment, chat HTTP endpoint, frontend, consent UI,
  or messaging integration yet.
- The agent runtime is a Python API, not an HTTP chat service. The runtime
  handles the in-conversation consent question/answer flow and records consent
  for the same conversation; trusted callers may also supply an existing
  `ToolContext(consent_id=...)`, but the latest recorded refusal still takes
  precedence. Lead capture otherwise returns `consent_required`.
- Consent records without a conversation association are treated as legacy and
  cannot authorize new leads.
- The consent request is triggered by the assistant before collecting or
  saving contact details; the canonical wording is enforced when the model asks
  for contact details without consent or after a blocked lead-capture tool
  attempt. The model is not trusted to create consent records or claim consent.
- The in-conversation consent flow records only `lead_capture` consent; a
  `contact_storage` purpose grant must be recorded by trusted backend code.
  Viewing and handoff contact storage can use either current granted purpose.
- Escalation detection uses deterministic regex patterns and may miss unusual
  phrasing; the model can still call `handoff_to_agent` when appropriate.
- Handoff summaries include properties from successful prior tool results and
  the referenced property when supplied; they do not include arbitrary listings
  the model mentioned without tool evidence.
- Trace PII redaction is best-effort regex-based; it does not detect every phone
  format, names, addresses, or other personal information.
- Conversation history retains full user/assistant message content for
  continuity under the documented retain-verbatim/mask-on-read policy. No
  automatic erasure, rewrite, or historical cleanup is implemented; removing
  volunteered contact text from raw history requires a separately approved
  retention workflow or schema change.
- Viewing requests store free-text preferred times; no structured date/time
  validation exists yet.
- Viewing requests and handoffs are linked to nullable conversation, lead, and
  consent records; existing legacy rows remain `NULL` and there is no backfill.
- Duplicate lead and viewing-request prevention is application-level; there is
  no unique database constraint for concurrent requests.
- Viewing-request status transitions (`requested -> confirmed/declined`) are
  trusted backend logic only, but there is no admin UI or HTTP endpoint yet.
- Handoffs are always created `open`; the schema allows trusted future workflow
  statuses (`taken`, `closed`), but no handling UI or status-change helper is
  implemented yet.
- Lead status changes are trusted backend/admin logic only, but there is no
  admin UI or HTTP endpoint yet and no separate status-history table; the
  current status is stored on `leads`.
- Trace cost is stored as `NULL` because no reliable pricing table is configured.
- The Week 3 tool-selection live evaluation is currently blocked by provider
  HTTP 504; no actual model tool-selection accuracy is available yet.
- The controlled live `search_properties` integration attempt is blocked by
  provider HTTP 503 before any model response or tool call.
- Week 5 evaluation cases are deterministic runtime/backend workflow tests with
  `FakeLLMClient`; they do not demonstrate live Gemini tool selection or live
  model response quality.
- The audit timeline derives preference updates from persisted user messages
  with the same deterministic parser used by the runtime because there is no
  separate preference-history table. It does not reconstruct changes made by
  direct database edits.
- Context estimation uses a conservative character heuristic (about three
  characters per token plus JSON/message overhead), not an exact provider
  tokenizer. Whole-turn trimming may omit an older large turn, and a very large
  current turn can trigger the deterministic `context_budget_exceeded` fallback.
- Audit masking is best-effort for free-text names. Raw conversation history is
  retained verbatim by policy and masked on audit read; it is not retroactively
  erased. Structured operational contact rows also require a future approved
  retention/deletion workflow.
- The handoff usability report is a structural rubric evaluation (6/6 scenarios
  pass all six elements); no timed human-agent 30-second study has been run, so
  the timed target is not empirically verified.
- There is no admin/CRM UI; the inspection script is a read-only CLI only.
- Some pre-existing integration tests use destructive `DELETE` cleanup fixtures
  and were not run during the no-destructive-operation verification.

## Project documentation

- [Database data dictionary](docs/data-dictionary.md)
- [Project plan](docs/project-plan.md)
- [Search evaluation cases](eval/cases/search.jsonl)
- [NLU development cases](eval/cases/dev.jsonl)
- [NLU held-out cases](eval/cases/held_out.jsonl)
- [Tool-selection cases](eval/cases/tool_selection.jsonl)
- [Tool-selection live report](eval/reports/tool-selection-live.md)
