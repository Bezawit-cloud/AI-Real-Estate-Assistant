"""Reusable database queries for area resolution and property search."""

from __future__ import annotations

from dataclasses import dataclass

from sqlalchemy import func, or_, select
from sqlalchemy.orm import Session, joinedload

from app.db.models import Area, AreaAlias, Property


@dataclass(frozen=True)
class AreaResolution:
    """The raw area text plus the database row it resolved to, if any."""

    raw: str
    area_id: int | None
    canonical_name: str | None
    matched_alias: str | None

    @property
    def resolved(self) -> bool:
        return self.area_id is not None


@dataclass(frozen=True)
class PropertySearchFilters:
    """Validated search criteria passed to the database query."""

    listing_type: str | None = None
    property_type: str | None = None
    area: str | None = None
    min_price: int | None = None
    max_price: int | None = None
    bedrooms: int | None = None
    status: str | None = None
    limit: int = 20
    offset: int = 0


@dataclass(frozen=True)
class PropertySearchResult:
    """Rows from PostgreSQL plus the area resolution used for the query."""

    properties: tuple[Property, ...]
    resolved_area: AreaResolution | None


def resolve_area(session: Session, area: str) -> AreaResolution:
    """Match a trimmed, case-insensitive canonical name or alias exactly.

    The raw input is never replaced. There is deliberately no fuzzy matching,
    translation, or child-area expansion.
    """
    normalized = area.strip().lower()
    row = session.execute(
        select(Area.id, Area.name, AreaAlias.alias)
        .outerjoin(AreaAlias, AreaAlias.area_id == Area.id)
        .where(
            or_(
                func.lower(func.btrim(Area.name)) == normalized,
                AreaAlias.alias == normalized,
            )
        )
        .limit(1)
    ).first()

    if row is None:
        return AreaResolution(
            raw=area,
            area_id=None,
            canonical_name=None,
            matched_alias=None,
        )

    canonical_name = row.name
    matched_alias = (
        None
        if canonical_name.strip().lower() == normalized
        else normalized
    )
    return AreaResolution(
        raw=area,
        area_id=row.id,
        canonical_name=canonical_name,
        matched_alias=matched_alias,
    )


def resolve_area_id(session: Session, area: str) -> int | None:
    """Return only the resolved area id for callers that do not need details."""
    return resolve_area(session, area).area_id


def search_properties(
    session: Session,
    filters: PropertySearchFilters,
) -> PropertySearchResult:
    """Apply validated filters and return database rows in stable id order."""
    if (
        filters.min_price is not None
        and filters.max_price is not None
        and filters.min_price > filters.max_price
    ):
        raise ValueError("min_price must be less than or equal to max_price")

    statement = select(Property).options(joinedload(Property.area))

    if filters.listing_type is not None:
        statement = statement.where(Property.listing_type == filters.listing_type)
    if filters.property_type is not None:
        statement = statement.where(Property.property_type == filters.property_type)
    if filters.min_price is not None:
        statement = statement.where(Property.price_etb >= filters.min_price)
    if filters.max_price is not None:
        statement = statement.where(Property.price_etb <= filters.max_price)
    if filters.bedrooms is not None:
        statement = statement.where(Property.bedrooms == filters.bedrooms)
    if filters.status is not None:
        statement = statement.where(Property.status == filters.status)

    resolved_area = None
    if filters.area is not None:
        resolved_area = resolve_area(session, filters.area)
        if resolved_area.area_id is None:
            # Returning all rows would silently drop an area filter the user
            # asked for, so an unknown area means no matches.
            return PropertySearchResult(
                properties=(),
                resolved_area=resolved_area,
            )
        statement = statement.where(Property.area_id == resolved_area.area_id)

    statement = (
        statement.order_by(Property.id)
        .offset(filters.offset)
        .limit(filters.limit)
    )
    return PropertySearchResult(
        properties=tuple(session.scalars(statement).all()),
        resolved_area=resolved_area,
    )


def get_property_by_id(session: Session, property_id: int) -> Property | None:
    """Return one property with its area loaded, or ``None`` if missing."""
    return session.scalar(
        select(Property)
        .options(joinedload(Property.area))
        .where(Property.id == property_id)
    )
