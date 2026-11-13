"""allow persistence error trace outcome

Revision ID: f1a2b3c4d5e6
Revises: e8d9f0a1b2c3
Create Date: 2026-11-12 05:35:00.000000

"""
from typing import Sequence, Union

from alembic import op


# revision identifiers, used by Alembic.
revision: str = "f1a2b3c4d5e6"
down_revision: Union[str, Sequence[str], None] = "e8d9f0a1b2c3"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    """Upgrade schema."""
    op.drop_constraint(
        op.f("ck_turn_traces_outcome_valid"),
        "turn_traces",
        type_="check",
    )
    op.create_check_constraint(
        op.f("ck_turn_traces_outcome_valid"),
        "turn_traces",
        "outcome IN ('running', 'completed', 'max_iterations', "
        "'provider_error', 'invalid_response', 'persistence_error')",
    )


def downgrade() -> None:
    """Downgrade schema."""
    op.drop_constraint(
        op.f("ck_turn_traces_outcome_valid"),
        "turn_traces",
        type_="check",
    )
    op.create_check_constraint(
        op.f("ck_turn_traces_outcome_valid"),
        "turn_traces",
        "outcome IN ('running', 'completed', 'max_iterations', "
        "'provider_error', 'invalid_response')",
    )
