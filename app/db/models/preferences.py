from __future__ import annotations

from datetime import datetime
from typing import Optional

from sqlalchemy import (
    BigInteger,
    Boolean,
    CheckConstraint,
    DateTime,
    ForeignKey,
    SmallInteger,
    Text,
    func,
)
from sqlalchemy.orm import Mapped, mapped_column

from app.db.models.base import Base


class CustomerPreference(Base):
    """One persisted search-preference row per conversation."""

    __tablename__ = "customer_preferences"

    conversation_id: Mapped[str] = mapped_column(
        Text,
        ForeignKey("conversations.id", ondelete="CASCADE"),
        primary_key=True,
    )
    area: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    min_budget_etb: Mapped[Optional[int]] = mapped_column(
        BigInteger,
        nullable=True,
    )
    max_budget_etb: Mapped[Optional[int]] = mapped_column(
        BigInteger,
        nullable=True,
    )
    bedrooms: Mapped[Optional[int]] = mapped_column(SmallInteger, nullable=True)
    property_type: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    listing_type: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    furnished: Mapped[Optional[bool]] = mapped_column(Boolean, nullable=True)
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        nullable=False,
        server_default=func.now(),
        onupdate=func.now(),
    )

    __table_args__ = (
        CheckConstraint(
            "area IS NULL OR length(btrim(area)) > 0",
            name="area_not_blank",
        ),
        CheckConstraint(
            "min_budget_etb IS NULL OR min_budget_etb > 0",
            name="min_budget_positive",
        ),
        CheckConstraint(
            "max_budget_etb IS NULL OR max_budget_etb > 0",
            name="max_budget_positive",
        ),
        CheckConstraint(
            "bedrooms IS NULL OR bedrooms BETWEEN 0 AND 10",
            name="bedrooms_range",
        ),
        CheckConstraint(
            "property_type IS NULL OR property_type IN "
            "('apartment', 'house', 'land', 'commercial')",
            name="property_type_valid",
        ),
        CheckConstraint(
            "listing_type IS NULL OR listing_type IN ('sale', 'rent')",
            name="listing_type_valid",
        ),
        CheckConstraint(
            "min_budget_etb IS NULL OR max_budget_etb IS NULL "
            "OR min_budget_etb <= max_budget_etb",
            name="budget_order",
        ),
    )
