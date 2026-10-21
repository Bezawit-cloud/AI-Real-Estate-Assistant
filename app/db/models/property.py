from __future__ import annotations

from datetime import datetime
from decimal import Decimal
from typing import TYPE_CHECKING, Optional

from sqlalchemy import (
    BigInteger,
    Boolean,
    CheckConstraint,
    DateTime,
    ForeignKey,
    Identity,
    Index,
    Numeric,
    SmallInteger,
    Text,
    func,
    text,
)
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.orm import Mapped, mapped_column, relationship

from app.db.models.base import Base

if TYPE_CHECKING:
    from app.db.models.area import Area


class Property(Base):
    __tablename__ = "properties"

    id: Mapped[int] = mapped_column(BigInteger, Identity(), primary_key=True)
    title: Mapped[str] = mapped_column(Text, nullable=False)
    listing_type: Mapped[str] = mapped_column(Text, nullable=False)
    property_type: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    area_id: Mapped[int] = mapped_column(
        BigInteger,
        ForeignKey("areas.id", ondelete="RESTRICT"),
        nullable=False,
    )
    address_text: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    price_etb: Mapped[int] = mapped_column(BigInteger, nullable=False)
    price_period: Mapped[str] = mapped_column(Text, nullable=False)
    bedrooms: Mapped[Optional[int]] = mapped_column(SmallInteger, nullable=True)
    bathrooms: Mapped[Optional[int]] = mapped_column(SmallInteger, nullable=True)
    size_sqm: Mapped[Optional[Decimal]] = mapped_column(Numeric(10, 2), nullable=True)
    furnished: Mapped[Optional[bool]] = mapped_column(Boolean, nullable=True)
    # none_as_null=True stores Python None as SQL NULL rather than JSON null,
    # so the amenities CHECK can distinguish "unknown" from "none" ([]).
    amenities: Mapped[Optional[list[str]]] = mapped_column(
        JSONB(none_as_null=True),
        nullable=True,
    )
    description: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    status: Mapped[str] = mapped_column(
        Text,
        nullable=False,
        server_default=text("'available'"),
    )
    # No default: every row must state whether it is synthetic.
    is_synthetic: Mapped[bool] = mapped_column(Boolean, nullable=False)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        nullable=False,
        server_default=func.now(),
    )
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        nullable=False,
        server_default=func.now(),
        onupdate=func.now(),
    )

    area: Mapped["Area"] = relationship(back_populates="properties")

    __table_args__ = (
        CheckConstraint("length(btrim(title)) > 0", name="title_not_blank"),
        CheckConstraint("listing_type IN ('sale', 'rent')", name="listing_type_valid"),
        CheckConstraint(
            "property_type IS NULL OR property_type IN "
            "('apartment', 'house', 'land', 'commercial')",
            name="property_type_valid",
        ),
        CheckConstraint(
            "status IN ('available', 'reserved', 'sold', 'rented')",
            name="status_valid",
        ),
        CheckConstraint("price_etb > 0", name="price_positive"),
        CheckConstraint(
            "bedrooms IS NULL OR bedrooms BETWEEN 0 AND 10",
            name="bedrooms_range",
        ),
        CheckConstraint(
            "bathrooms IS NULL OR bathrooms BETWEEN 0 AND 20",
            name="bathrooms_range",
        ),
        CheckConstraint(
            "size_sqm IS NULL OR size_sqm > 0",
            name="size_positive",
        ),
        CheckConstraint(
            "amenities IS NULL OR jsonb_typeof(amenities) = 'array'",
            name="amenities_array",
        ),
        CheckConstraint(
            "(listing_type = 'sale' AND price_period = 'total') OR "
            "(listing_type = 'rent' AND price_period IN ('month', 'year'))",
            name="price_period_matches_listing_type",
        ),
        CheckConstraint(
            "(listing_type = 'sale' AND status IN ('available', 'reserved', 'sold')) OR "
            "(listing_type = 'rent' AND status IN ('available', 'reserved', 'rented'))",
            name="status_matches_listing_type",
        ),
        CheckConstraint(
            "property_type IS DISTINCT FROM 'land' OR "
            "(bedrooms IS NULL AND bathrooms IS NULL)",
            name="land_has_no_rooms",
        ),
        Index(
            "ix_properties_area_listing_status_price",
            "area_id",
            "listing_type",
            "status",
            "price_etb",
        ),
        Index("ix_properties_bedrooms", "bedrooms"),
    )
