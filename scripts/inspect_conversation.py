"""Read-only SQL inspection for Week 5 conversations and action records.

Usage:
    uv run python scripts/inspect_conversation.py
    uv run python scripts/inspect_conversation.py --conversation-id <id>
    uv run python scripts/inspect_conversation.py --conversation-id <id> --json

The script opens a PostgreSQL read-only transaction, runs only SELECT queries
through ``app.audit``, masks customer contact details, and rolls the
transaction back before exiting.
"""

from __future__ import annotations

import argparse
import json
from collections.abc import Sequence

from sqlalchemy import text
from sqlalchemy.orm import Session

from app.audit import (
    build_conversation_audit,
    list_conversation_summaries,
    render_conversation_audit,
    render_conversation_list,
)
from app.db.engine import engine


def inspect_conversation(
    conversation_id: str,
    *,
    as_json: bool = False,
) -> str:
    """Inspect one conversation in a read-only transaction."""
    with Session(engine) as session:
        session.execute(text("SET TRANSACTION READ ONLY"))
        try:
            audit = build_conversation_audit(session, conversation_id)
            if as_json:
                return json.dumps(audit, indent=2, sort_keys=True, default=str)
            return render_conversation_audit(audit)
        finally:
            session.rollback()


def list_conversations(*, limit: int = 20, as_json: bool = False) -> str:
    """List recent conversation summaries in a read-only transaction."""
    with Session(engine) as session:
        session.execute(text("SET TRANSACTION READ ONLY"))
        try:
            summaries = list_conversation_summaries(session, limit=limit)
            if as_json:
                return json.dumps(summaries, indent=2, sort_keys=True, default=str)
            return render_conversation_list(summaries)
        finally:
            session.rollback()


def _parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Inspect conversations, preferences, consent records, leads, "
            "viewing requests, and handoffs without exposing raw contact data."
        )
    )
    parser.add_argument(
        "--conversation-id",
        help="Inspect one conversation; omit to list recent conversations.",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=20,
        help="Maximum conversations to list when no conversation ID is given.",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Print JSON instead of human-readable text.",
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = _parse_args(argv)
    if args.limit < 1:
        raise SystemExit("--limit must be at least 1")
    if args.conversation_id:
        print(
            inspect_conversation(
                args.conversation_id,
                as_json=args.json,
            )
        )
    else:
        print(list_conversations(limit=args.limit, as_json=args.json))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
