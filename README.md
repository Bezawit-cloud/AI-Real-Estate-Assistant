# AI Real Estate Assistant

A single-agent, tool-calling assistant that answers property inquiries from a
structured PostgreSQL inventory, captures consented leads, records viewing
requests and hands off to a human.

This is an **8-week learning and portfolio project first**; selling it is a
secondary, unvalidated hypothesis. The project plan is preserved in this
repository at [`docs/project-plan.md`](docs/project-plan.md).

> **Status: pre-development / scaffolding only.**
> Nothing is implemented yet. This repository currently contains a plan-aligned
> folder skeleton and foundational configuration files. There is **no**
> application code, database model, migration, API endpoint, LLM client, seed
> data or test. **No part of the eight-week implementation has started.**

---

## Purpose

Build and measure a small agentic backend that:

- understands a free-text property inquiry (English, plus Amharic / mixed
  language treated as data to be tested, not promised);
- searches a PostgreSQL listing inventory with exact SQL filters;
- answers **only** from tool results (no invented prices, addresses or
  amenities);
- captures a lead only after explicit, recorded consent;
- records a viewing request that is never reported as "confirmed"; and
- hands off to a human with a short, actionable summary.

## Planned technology stack

Taken from Section 5 of the project plan. Everything below is **planned**, not
installed.

| Area | Choice | In v1? |
| --- | --- | --- |
| Language / packaging | Python 3.12+ with `uv` | Yes |
| Web framework | FastAPI | Yes |
| Database | PostgreSQL | Yes |
| ORM / migrations | SQLAlchemy 2.0 + Alembic | Yes |
| Validation | Pydantic v2 | Yes |
| Tests | pytest | Yes |
| LLM integration | One provider SDK behind a thin `LLMClient` interface | Yes |
| Chat UI | CLI first, then one HTML page served by FastAPI | Yes (basic) |
| Containers | Docker + Compose | Week 8 |
| Semantic search | pgvector | Conditional (only if it beats SQL) |
| Admin page | Jinja2, read-only, Basic auth | Optional |

Explicitly **not** used in v1: LangChain/LangGraph, a separate vector database,
Redis/queues, multi-agent frameworks, Kubernetes.

## Repository structure

This mirrors the structure given at the end of the project plan.

```
AI Real Estate Assistant/
├── app/                      # Application source code
│   ├── api/                  #   HTTP routes (properties, chat, webhooks, admin, health)
│   ├── db/                   #   SQLAlchemy models, session, and migrations/
│   ├── agent/                #   Agent loop, tools, permissions, prompts, state
│   ├── llm/                  #   Provider client, fake client, extraction
│   ├── channels/             #   Channel adapters (base, telegram, whatsapp, web)
│   ├── grounding/            #   Grounding checker
│   └── util/                 #   Money parser and area-alias helpers
├── scripts/                  # Developer / project scripts (e.g. seed, inspect_leads)
├── tests/                    # Automated tests
│   ├── unit/                 #   Fast, deterministic tests (fake LLM)
│   ├── integration/          #   Tests against a test database
│   └── fixtures/             #   Shared test fixtures
├── eval/                     # Evaluation of AI behaviour
│   ├── cases/                #   Labeled cases (*.jsonl)
│   └── reports/              #   Evaluation reports (v0, v1, v2, ...)
├── docs/                     # Project documentation
│   ├── decisions/            #   Decision notes (e.g. keep/drop RAG)
│   └── learning-notes/       #   Weekly "what I learned" notes
├── .github/workflows/        # CI (regression suite, added Week 7)
├── pyproject.toml            # Project metadata (no dependencies yet)
├── .env.example              # Placeholder environment variables
├── .gitignore                # Python + Windows/WSL ignore rules
├── .dockerignore             # Docker build-context ignore rules
└── README.md                 # This file
```

The directories are created now so the layout is ready, but **no placeholder
source files** have been added: modules such as `app/main.py`, `app/db/models.py`,
`alembic.ini`, `Dockerfile` and `docker-compose.yml` will be created in the week
that needs them. Empty directories carry a `.gitkeep` marker so the structure
survives the first `git init` + commit.

## Setup (to be performed later, when implementation begins)

These steps are a **plan**, not something done by this scaffolding. Do not run
them yet — dependencies are not defined and no lockfile should exist until they
are.

```bash
# 1. Create the virtual environment with uv
uv venv

# 2. Add dependencies as the plan's weeks need them (this creates uv.lock)
uv add fastapi "sqlalchemy>=2.0" alembic "pydantic>=2" psycopg[binary]
uv add --dev pytest

# 3. Copy the environment template and fill in real values
cp .env.example .env

# 4. From Week 1: set up PostgreSQL, then run migrations and seed
#    alembic upgrade head
#    uv run python scripts/seed.py
```

## Roadmap (summary)

| Week | Theme | Main deliverable |
| --- | --- | --- |
| 1 | Data model and backend foundation | Seeded DB, search API, tests, 15 eval cases |
| 2 | Natural-language understanding | Validated extraction + accuracy report v0 |
| 3 | Tool calling and agent loop | Five-tool agent with permissions and traces |
| 4 | Retrieval and grounded answers | Grounding checker + SQL-vs-semantic decision |
| 5 | State, leads, viewings, handoff | Multi-turn persistence, consent-aware lead flow |
| 6 | Channel integration | One real Telegram/WhatsApp round trip, labeled honestly |
| 7 | Evaluation and reliability | Report v1 vs v2, regression suite in CI |
| 8 | Deploy, document, package | Live demo, README, Upwork draft, limitations list |

Full detail (including per-week goals, test cases and gates) is in
[`docs/project-plan.md`](docs/project-plan.md).

## Plan source

The plan was recovered from the Windows Downloads folder and copied into this
repository as `docs/project-plan.md`. The copy that was originally placed in the
repository root (`AI Real Estate Assistant Plan Part 2 (Sections 7 to 18).md`) is
**corrupted** — 65,183 bytes consisting entirely of null bytes — and has been
left untouched. The recovered file contains the complete guide (both Part 1 and
Part 2, Sections 1 to 18).
