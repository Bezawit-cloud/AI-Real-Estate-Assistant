"""add viewing handoff context

Revision ID: c3e4f5a6b7c8
Revises: b2c3d4e5f6a7
Create Date: 2026-12-24 00:00:00.000000

"""
from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa
from sqlalchemy.dialects import postgresql


# revision identifiers, used by Alembic.
revision: str = "c3e4f5a6b7c8"
down_revision: Union[str, Sequence[str], None] = "b2c3d4e5f6a7"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    """Upgrade schema with additive context and consent links."""
    op.add_column(
        "viewing_requests",
        sa.Column("conversation_id", sa.Text(), nullable=True),
    )
    op.add_column(
        "viewing_requests",
        sa.Column("lead_id", sa.BigInteger(), nullable=True),
    )
    op.add_column(
        "viewing_requests",
        sa.Column("consent_id", sa.BigInteger(), nullable=True),
    )
    op.create_check_constraint(
        op.f("ck_viewing_requests_conversation_id_not_blank"),
        "viewing_requests",
        "conversation_id IS NULL OR length(btrim(conversation_id)) > 0",
    )
    op.create_foreign_key(
        op.f("fk_viewing_requests_conversation_id_conversations"),
        "viewing_requests",
        "conversations",
        ["conversation_id"],
        ["id"],
        ondelete="RESTRICT",
    )
    op.create_foreign_key(
        op.f("fk_viewing_requests_lead_id_leads"),
        "viewing_requests",
        "leads",
        ["lead_id"],
        ["id"],
        ondelete="RESTRICT",
    )
    op.create_foreign_key(
        op.f("fk_viewing_requests_consent_id_consent_records"),
        "viewing_requests",
        "consent_records",
        ["consent_id"],
        ["id"],
        ondelete="RESTRICT",
    )
    op.create_index(
        "ix_viewing_requests_conversation_id",
        "viewing_requests",
        ["conversation_id"],
        unique=False,
    )
    op.create_index(
        "ix_viewing_requests_lead_id",
        "viewing_requests",
        ["lead_id"],
        unique=False,
    )
    op.create_index(
        "ix_viewing_requests_consent_id",
        "viewing_requests",
        ["consent_id"],
        unique=False,
    )

    op.add_column(
        "handoffs",
        sa.Column("conversation_id", sa.Text(), nullable=True),
    )
    op.add_column(
        "handoffs",
        sa.Column("lead_id", sa.BigInteger(), nullable=True),
    )
    op.add_column(
        "handoffs",
        sa.Column("consent_id", sa.BigInteger(), nullable=True),
    )
    op.add_column(
        "handoffs",
        sa.Column(
            "summary",
            postgresql.JSONB(astext_type=sa.Text()),
            nullable=True,
        ),
    )
    op.create_check_constraint(
        op.f("ck_handoffs_conversation_id_not_blank"),
        "handoffs",
        "conversation_id IS NULL OR length(btrim(conversation_id)) > 0",
    )
    op.create_check_constraint(
        op.f("ck_handoffs_summary_object"),
        "handoffs",
        "summary IS NULL OR jsonb_typeof(summary) = 'object'",
    )
    op.create_foreign_key(
        op.f("fk_handoffs_conversation_id_conversations"),
        "handoffs",
        "conversations",
        ["conversation_id"],
        ["id"],
        ondelete="RESTRICT",
    )
    op.create_foreign_key(
        op.f("fk_handoffs_lead_id_leads"),
        "handoffs",
        "leads",
        ["lead_id"],
        ["id"],
        ondelete="RESTRICT",
    )
    op.create_foreign_key(
        op.f("fk_handoffs_consent_id_consent_records"),
        "handoffs",
        "consent_records",
        ["consent_id"],
        ["id"],
        ondelete="RESTRICT",
    )
    op.create_index(
        "ix_handoffs_conversation_id",
        "handoffs",
        ["conversation_id"],
        unique=False,
    )
    op.create_index(
        "ix_handoffs_lead_id",
        "handoffs",
        ["lead_id"],
        unique=False,
    )
    op.create_index(
        "ix_handoffs_consent_id",
        "handoffs",
        ["consent_id"],
        unique=False,
    )


def downgrade() -> None:
    """Downgrade schema by removing only the additive context fields."""
    op.drop_index("ix_handoffs_consent_id", table_name="handoffs")
    op.drop_index("ix_handoffs_lead_id", table_name="handoffs")
    op.drop_index("ix_handoffs_conversation_id", table_name="handoffs")
    op.drop_constraint(
        op.f("fk_handoffs_consent_id_consent_records"),
        "handoffs",
        type_="foreignkey",
    )
    op.drop_constraint(
        op.f("fk_handoffs_lead_id_leads"),
        "handoffs",
        type_="foreignkey",
    )
    op.drop_constraint(
        op.f("fk_handoffs_conversation_id_conversations"),
        "handoffs",
        type_="foreignkey",
    )
    op.drop_constraint(
        op.f("ck_handoffs_summary_object"),
        "handoffs",
        type_="check",
    )
    op.drop_constraint(
        op.f("ck_handoffs_conversation_id_not_blank"),
        "handoffs",
        type_="check",
    )
    op.drop_column("handoffs", "summary")
    op.drop_column("handoffs", "consent_id")
    op.drop_column("handoffs", "lead_id")
    op.drop_column("handoffs", "conversation_id")

    op.drop_index(
        "ix_viewing_requests_consent_id",
        table_name="viewing_requests",
    )
    op.drop_index("ix_viewing_requests_lead_id", table_name="viewing_requests")
    op.drop_index(
        "ix_viewing_requests_conversation_id",
        table_name="viewing_requests",
    )
    op.drop_constraint(
        op.f("fk_viewing_requests_consent_id_consent_records"),
        "viewing_requests",
        type_="foreignkey",
    )
    op.drop_constraint(
        op.f("fk_viewing_requests_lead_id_leads"),
        "viewing_requests",
        type_="foreignkey",
    )
    op.drop_constraint(
        op.f("fk_viewing_requests_conversation_id_conversations"),
        "viewing_requests",
        type_="foreignkey",
    )
    op.drop_constraint(
        op.f("ck_viewing_requests_conversation_id_not_blank"),
        "viewing_requests",
        type_="check",
    )
    op.drop_column("viewing_requests", "consent_id")
    op.drop_column("viewing_requests", "lead_id")
    op.drop_column("viewing_requests", "conversation_id")
