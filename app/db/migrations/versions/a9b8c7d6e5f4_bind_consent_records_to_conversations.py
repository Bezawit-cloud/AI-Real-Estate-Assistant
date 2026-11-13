"""bind consent records to conversations

Revision ID: a9b8c7d6e5f4
Revises: f1a2b3c4d5e6
Create Date: 2026-11-12 06:00:00.000000

"""
from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa


# revision identifiers, used by Alembic.
revision: str = "a9b8c7d6e5f4"
down_revision: Union[str, Sequence[str], None] = "f1a2b3c4d5e6"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    """Upgrade schema."""
    op.add_column(
        "consent_records",
        sa.Column("conversation_id", sa.Text(), nullable=True),
    )
    op.create_check_constraint(
        op.f("ck_consent_records_conversation_id_not_blank"),
        "consent_records",
        "conversation_id IS NULL OR length(btrim(conversation_id)) > 0",
    )
    op.create_foreign_key(
        op.f("fk_consent_records_conversation_id_conversations"),
        "consent_records",
        "conversations",
        ["conversation_id"],
        ["id"],
        ondelete="RESTRICT",
    )
    op.create_index(
        "ix_consent_records_conversation_id",
        "consent_records",
        ["conversation_id"],
        unique=False,
    )


def downgrade() -> None:
    """Downgrade schema."""
    op.drop_index(
        "ix_consent_records_conversation_id",
        table_name="consent_records",
    )
    op.drop_constraint(
        op.f("fk_consent_records_conversation_id_conversations"),
        "consent_records",
        type_="foreignkey",
    )
    op.drop_constraint(
        op.f("ck_consent_records_conversation_id_not_blank"),
        "consent_records",
        type_="check",
    )
    op.drop_column("consent_records", "conversation_id")
