from __future__ import annotations

from typing import TYPE_CHECKING, Optional

from sqlalchemy import (
    BigInteger,
    CheckConstraint,
    ForeignKey,
    Identity,
    Index,
    Text,
    func,
)
from sqlalchemy.orm import Mapped, mapped_column, relationship

from app.db.models.base import Base

if TYPE_CHECKING:
    from app.db.models.property import Property


class Area(Base):
    __tablename__ = "areas"

    id: Mapped[int] = mapped_column(BigInteger, Identity(), primary_key=True)
    name: Mapped[str] = mapped_column(Text, nullable=False)
    parent_area_id: Mapped[Optional[int]] = mapped_column(
        BigInteger,
        ForeignKey("areas.id", ondelete="RESTRICT"),
        nullable=True,
    )

    parent: Mapped[Optional["Area"]] = relationship(
        back_populates="children",
        remote_side="Area.id",
    )
    children: Mapped[list["Area"]] = relationship(
        back_populates="parent",
        passive_deletes=True,
    )
    aliases: Mapped[list["AreaAlias"]] = relationship(
        back_populates="area",
        cascade="all, delete-orphan",
        passive_deletes=True,
    )
    properties: Mapped[list["Property"]] = relationship(
        back_populates="area",
        passive_deletes=True,
    )

    __table_args__ = (
        CheckConstraint("length(btrim(name)) > 0", name="name_not_blank"),
        CheckConstraint(
            "parent_area_id IS NULL OR parent_area_id <> id",
            name="parent_not_self",
        ),
        Index("ix_areas_parent_area_id", "parent_area_id"),
    )


class AreaAlias(Base):
    __tablename__ = "area_aliases"

    id: Mapped[int] = mapped_column(BigInteger, Identity(), primary_key=True)
    alias: Mapped[str] = mapped_column(Text, nullable=False, unique=True)
    area_id: Mapped[int] = mapped_column(
        BigInteger,
        ForeignKey("areas.id", ondelete="CASCADE"),
        nullable=False,
    )

    area: Mapped["Area"] = relationship(back_populates="aliases")

    __table_args__ = (
        CheckConstraint(
            "length(btrim(alias)) > 0 AND alias = lower(btrim(alias))",
            name="alias_normalized",
        ),
        Index("ix_area_aliases_area_id", "area_id"),
    )


# A functional unique index prevents both "Bole" and "bole".
Index("uq_areas_name_lower", func.lower(Area.name), unique=True)
