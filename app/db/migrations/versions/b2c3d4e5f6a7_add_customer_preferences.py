"""add customer preferences

Revision ID: b2c3d4e5f6a7
Revises: a9b8c7d6e5f4
Create Date: 2026-12-24 00:00:00.000000

"""
from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa


# revision identifiers, used by Alembic.
revision: str = "b2c3d4e5f6a7"
down_revision: Union[str, Sequence[str], None] = "a9b8c7d6e5f4"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    """Upgrade schema."""
    op.create_table(
        "customer_preferences",
        sa.Column("conversation_id", sa.Text(), nullable=False),
        sa.Column("area", sa.Text(), nullable=True),
        sa.Column("min_budget_etb", sa.BigInteger(), nullable=True),
        sa.Column("max_budget_etb", sa.BigInteger(), nullable=True),
        sa.Column("bedrooms", sa.SmallInteger(), nullable=True),
        sa.Column("property_type", sa.Text(), nullable=True),
        sa.Column("listing_type", sa.Text(), nullable=True),
        sa.Column("furnished", sa.Boolean(), nullable=True),
        sa.Column(
            "updated_at",
            sa.DateTime(timezone=True),
            server_default=sa.text("now()"),
            nullable=False,
        ),
        sa.CheckConstraint(
            "area IS NULL OR length(btrim(area)) > 0",
            name=op.f("ck_customer_preferences_area_not_blank"),
        ),
        sa.CheckConstraint(
            "min_budget_etb IS NULL OR min_budget_etb > 0",
            name=op.f("ck_customer_preferences_min_budget_positive"),
        ),
        sa.CheckConstraint(
            "max_budget_etb IS NULL OR max_budget_etb > 0",
            name=op.f("ck_customer_preferences_max_budget_positive"),
        ),
        sa.CheckConstraint(
            "bedrooms IS NULL OR bedrooms BETWEEN 0 AND 10",
            name=op.f("ck_customer_preferences_bedrooms_range"),
        ),
        sa.CheckConstraint(
            "property_type IS NULL OR property_type IN "
            "('apartment', 'house', 'land', 'commercial')",
            name=op.f("ck_customer_preferences_property_type_valid"),
        ),
        sa.CheckConstraint(
            "listing_type IS NULL OR listing_type IN ('sale', 'rent')",
            name=op.f("ck_customer_preferences_listing_type_valid"),
        ),
        sa.CheckConstraint(
            "min_budget_etb IS NULL OR max_budget_etb IS NULL "
            "OR min_budget_etb <= max_budget_etb",
            name=op.f("ck_customer_preferences_budget_order"),
        ),
        sa.ForeignKeyConstraint(
            ["conversation_id"],
            ["conversations.id"],
            name=op.f(
                "fk_customer_preferences_conversation_id_conversations"
            ),
            ondelete="CASCADE",
        ),
        sa.PrimaryKeyConstraint(
            "conversation_id",
            name=op.f("pk_customer_preferences"),
        ),
    )


def downgrade() -> None:
    """Downgrade schema."""
    op.drop_table("customer_preferences")
