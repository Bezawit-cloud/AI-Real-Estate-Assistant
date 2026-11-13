"""add consent lead viewing and handoff tables

Revision ID: c4a7e9b1d2f3
Revises: f62dc6bb2b45
Create Date: 2026-11-12 05:09:40.170986

"""
from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa


# revision identifiers, used by Alembic.
revision: str = "c4a7e9b1d2f3"
down_revision: Union[str, Sequence[str], None] = "f62dc6bb2b45"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    """Upgrade schema."""
    op.create_table(
        "consent_records",
        sa.Column("id", sa.BigInteger(), sa.Identity(always=False), nullable=False),
        sa.Column("purpose", sa.Text(), nullable=False),
        sa.Column("wording_shown", sa.Text(), nullable=False),
        sa.Column("granted", sa.Boolean(), nullable=False),
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            server_default=sa.text("now()"),
            nullable=False,
        ),
        sa.CheckConstraint(
            "length(btrim(purpose)) > 0",
            name=op.f("ck_consent_records_purpose_not_blank"),
        ),
        sa.CheckConstraint(
            "length(btrim(wording_shown)) > 0",
            name=op.f("ck_consent_records_wording_not_blank"),
        ),
        sa.PrimaryKeyConstraint("id", name=op.f("pk_consent_records")),
    )

    op.create_table(
        "leads",
        sa.Column("id", sa.BigInteger(), sa.Identity(always=False), nullable=False),
        sa.Column("consent_id", sa.BigInteger(), nullable=False),
        sa.Column("name", sa.Text(), nullable=False),
        sa.Column("phone", sa.Text(), nullable=True),
        sa.Column("email", sa.Text(), nullable=True),
        sa.Column("property_id", sa.BigInteger(), nullable=True),
        sa.Column(
            "status",
            sa.Text(),
            server_default=sa.text("'new'"),
            nullable=False,
        ),
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            server_default=sa.text("now()"),
            nullable=False,
        ),
        sa.CheckConstraint(
            "length(btrim(name)) > 0",
            name=op.f("ck_leads_name_not_blank"),
        ),
        sa.CheckConstraint(
            "phone IS NULL OR length(btrim(phone)) > 0",
            name=op.f("ck_leads_phone_not_blank"),
        ),
        sa.CheckConstraint(
            "email IS NULL OR length(btrim(email)) > 0",
            name=op.f("ck_leads_email_not_blank"),
        ),
        sa.CheckConstraint(
            "phone IS NOT NULL OR email IS NOT NULL",
            name=op.f("ck_leads_contact_required"),
        ),
        sa.CheckConstraint(
            "status IN ('new', 'contacted', 'qualified', 'closed', 'do_not_contact')",
            name=op.f("ck_leads_status_valid"),
        ),
        sa.ForeignKeyConstraint(
            ["consent_id"],
            ["consent_records.id"],
            name=op.f("fk_leads_consent_id_consent_records"),
            ondelete="RESTRICT",
        ),
        sa.ForeignKeyConstraint(
            ["property_id"],
            ["properties.id"],
            name=op.f("fk_leads_property_id_properties"),
            ondelete="RESTRICT",
        ),
        sa.PrimaryKeyConstraint("id", name=op.f("pk_leads")),
    )
    op.create_index("ix_leads_consent_id", "leads", ["consent_id"], unique=False)
    op.create_index("ix_leads_property_id", "leads", ["property_id"], unique=False)
    op.create_index("ix_leads_phone", "leads", ["phone"], unique=False)
    op.create_index("ix_leads_email", "leads", ["email"], unique=False)

    op.create_table(
        "viewing_requests",
        sa.Column("id", sa.BigInteger(), sa.Identity(always=False), nullable=False),
        sa.Column("property_id", sa.BigInteger(), nullable=False),
        sa.Column("name", sa.Text(), nullable=False),
        sa.Column("phone", sa.Text(), nullable=True),
        sa.Column("email", sa.Text(), nullable=True),
        sa.Column("preferred_time_text", sa.Text(), nullable=True),
        sa.Column(
            "status",
            sa.Text(),
            server_default=sa.text("'requested'"),
            nullable=False,
        ),
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            server_default=sa.text("now()"),
            nullable=False,
        ),
        sa.CheckConstraint(
            "length(btrim(name)) > 0",
            name=op.f("ck_viewing_requests_name_not_blank"),
        ),
        sa.CheckConstraint(
            "phone IS NULL OR length(btrim(phone)) > 0",
            name=op.f("ck_viewing_requests_phone_not_blank"),
        ),
        sa.CheckConstraint(
            "email IS NULL OR length(btrim(email)) > 0",
            name=op.f("ck_viewing_requests_email_not_blank"),
        ),
        sa.CheckConstraint(
            "phone IS NOT NULL OR email IS NOT NULL",
            name=op.f("ck_viewing_requests_contact_required"),
        ),
        sa.CheckConstraint(
            "preferred_time_text IS NULL OR length(btrim(preferred_time_text)) > 0",
            name=op.f("ck_viewing_requests_preferred_time_not_blank"),
        ),
        sa.CheckConstraint(
            "status IN ('requested', 'confirmed', 'declined')",
            name=op.f("ck_viewing_requests_status_valid"),
        ),
        sa.ForeignKeyConstraint(
            ["property_id"],
            ["properties.id"],
            name=op.f("fk_viewing_requests_property_id_properties"),
            ondelete="RESTRICT",
        ),
        sa.PrimaryKeyConstraint("id", name=op.f("pk_viewing_requests")),
    )
    op.create_index(
        "ix_viewing_requests_property_id",
        "viewing_requests",
        ["property_id"],
        unique=False,
    )
    op.create_index(
        "ix_viewing_requests_status",
        "viewing_requests",
        ["status"],
        unique=False,
    )

    op.create_table(
        "handoffs",
        sa.Column("id", sa.BigInteger(), sa.Identity(always=False), nullable=False),
        sa.Column("reason", sa.Text(), nullable=False),
        sa.Column("note", sa.Text(), nullable=True),
        sa.Column("customer_name", sa.Text(), nullable=True),
        sa.Column("phone", sa.Text(), nullable=True),
        sa.Column("email", sa.Text(), nullable=True),
        sa.Column("property_id", sa.BigInteger(), nullable=True),
        sa.Column(
            "status",
            sa.Text(),
            server_default=sa.text("'open'"),
            nullable=False,
        ),
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            server_default=sa.text("now()"),
            nullable=False,
        ),
        sa.CheckConstraint(
            "length(btrim(reason)) > 0",
            name=op.f("ck_handoffs_reason_not_blank"),
        ),
        sa.CheckConstraint(
            "reason IN ('unanswerable', 'legal_or_financial_advice', "
            "'complaint', 'explicit_human_request', 'other')",
            name=op.f("ck_handoffs_reason_valid"),
        ),
        sa.CheckConstraint(
            "note IS NULL OR length(btrim(note)) > 0",
            name=op.f("ck_handoffs_note_not_blank"),
        ),
        sa.CheckConstraint(
            "customer_name IS NULL OR length(btrim(customer_name)) > 0",
            name=op.f("ck_handoffs_customer_name_not_blank"),
        ),
        sa.CheckConstraint(
            "phone IS NULL OR length(btrim(phone)) > 0",
            name=op.f("ck_handoffs_phone_not_blank"),
        ),
        sa.CheckConstraint(
            "email IS NULL OR length(btrim(email)) > 0",
            name=op.f("ck_handoffs_email_not_blank"),
        ),
        sa.CheckConstraint(
            "status IN ('open', 'taken', 'closed')",
            name=op.f("ck_handoffs_status_valid"),
        ),
        sa.ForeignKeyConstraint(
            ["property_id"],
            ["properties.id"],
            name=op.f("fk_handoffs_property_id_properties"),
            ondelete="RESTRICT",
        ),
        sa.PrimaryKeyConstraint("id", name=op.f("pk_handoffs")),
    )
    op.create_index(
        "ix_handoffs_property_id",
        "handoffs",
        ["property_id"],
        unique=False,
    )
    op.create_index("ix_handoffs_status", "handoffs", ["status"], unique=False)


def downgrade() -> None:
    """Downgrade schema."""
    op.drop_index("ix_handoffs_status", table_name="handoffs")
    op.drop_index("ix_handoffs_property_id", table_name="handoffs")
    op.drop_table("handoffs")

    op.drop_index("ix_viewing_requests_status", table_name="viewing_requests")
    op.drop_index("ix_viewing_requests_property_id", table_name="viewing_requests")
    op.drop_table("viewing_requests")

    op.drop_index("ix_leads_email", table_name="leads")
    op.drop_index("ix_leads_phone", table_name="leads")
    op.drop_index("ix_leads_property_id", table_name="leads")
    op.drop_index("ix_leads_consent_id", table_name="leads")
    op.drop_table("leads")

    op.drop_table("consent_records")
