"""Run the executable Week 5 evaluation cases against rolled-back PostgreSQL."""

from __future__ import annotations

from sqlalchemy import func, select

from app.db.engine import engine
from app.db.models import (
    ConsentRecord,
    Conversation,
    ConversationMessage,
    CustomerPreference,
    Handoff,
    Lead,
    ViewingRequest,
)
from app.week5_evaluation import (
    CASES_PATH,
    REQUIRED_CATEGORIES,
    evaluate_cases,
    load_cases,
    render_report,
)


def _row_counts() -> dict[str, int]:
    tables = {
        "conversations": Conversation,
        "messages": ConversationMessage,
        "preferences": CustomerPreference,
        "consents": ConsentRecord,
        "leads": Lead,
        "viewings": ViewingRequest,
        "handoffs": Handoff,
    }
    with engine.connect() as connection:
        return {
            name: int(
                connection.scalar(select(func.count()).select_from(model)) or 0
            )
            for name, model in tables.items()
        }


def test_all_week5_evaluation_cases_pass_without_persisting_rows():
    cases = load_cases(CASES_PATH)
    assert len(cases) >= 15
    assert REQUIRED_CATEGORIES <= {case.category for case in cases}
    before = _row_counts()

    evaluation = evaluate_cases(cases)

    after = _row_counts()
    assert evaluation.cases_total == len(cases)
    assert evaluation.all_passed, render_report(evaluation)
    assert evaluation.failed == 0
    assert evaluation.passed == len(cases)
    assert after == before
