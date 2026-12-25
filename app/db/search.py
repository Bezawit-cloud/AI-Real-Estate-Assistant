"""Reusable database queries for area resolution and property search."""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from typing import Any, Mapping

from sqlalchemy import func, or_, select
from sqlalchemy.orm import Session, joinedload

from app.db.models import Area, AreaAlias, Property
from app.retrieval.contracts import (
    INSUFFICIENT_EVIDENCE,
    MATCH,
    NO_MATCH,
    MatchStatus,
)

_FILTER_FIELDS = (
    "listing_type",
    "property_type",
    "area",
    "min_price",
    "max_price",
    "bedrooms",
    "furnished",
    "status",
)

_FILTER_LABELS = {
    "listing_type": "listing_type",
    "property_type": "property_type",
    "area": "area",
    "min_price": "min_price",
    "max_price": "max_price",
    "bedrooms": "bedrooms",
    "furnished": "furnished",
    "status": "status",
}

_MESSAGES = {
    "no_structured_criteria": (
        "No structured search criteria were supplied; the available listing "
        "data cannot verify an unstructured or descriptive requirement."
    ),
    "unresolved_area": "No listings match because the requested area was not found.",
    "strict_filters_no_match": "No listings match all requested criteria.",
    "empty_inventory": "No listings are currently available.",
}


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
    furnished: bool | None = None
    status: str | None = None
    limit: int = 20
    offset: int = 0

    def applied_filters(self) -> dict[str, Any]:
        """Return only the mandatory structured constraints that were supplied."""
        values = {
            field_name: getattr(self, field_name)
            for field_name in _FILTER_FIELDS
        }
        return {
            key: value for key, value in values.items() if value is not None
        }

    @property
    def has_criteria(self) -> bool:
        return bool(self.applied_filters())


@dataclass(frozen=True)
class PropertyAlternative:
    """A clearly non-matching suggestion that relaxes exactly one constraint."""

    property: Property
    relaxed_filter: str
    unmet_requirements: tuple[str, ...]
    explanation: str

    @property
    def is_match(self) -> bool:
        return False


@dataclass(frozen=True)
class PropertySearchResult:
    """Database rows plus explicit outcome and constraint metadata."""

    properties: tuple[Property, ...]
    resolved_area: AreaResolution | None
    match_status: MatchStatus = MATCH
    no_match_reason: str | None = None
    message: str | None = None
    applied_filters: Mapping[str, Any] = field(default_factory=dict)
    alternatives: tuple[PropertyAlternative, ...] = ()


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


def _validate_filters(filters: PropertySearchFilters) -> None:
    if (
        filters.min_price is not None
        and filters.max_price is not None
        and filters.min_price > filters.max_price
    ):
        raise ValueError("min_price must be less than or equal to max_price")


def _query_properties(
    session: Session,
    filters: PropertySearchFilters,
) -> tuple[tuple[Property, ...], AreaResolution | None, bool]:
    """Run the exact SQL filters.

    Returns ``(rows, resolved_area, area_unresolved)``.
    """
    _validate_filters(filters)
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
    if filters.furnished is not None:
        statement = statement.where(Property.furnished == filters.furnished)
    if filters.status is not None:
        statement = statement.where(Property.status == filters.status)

    resolved_area = None
    if filters.area is not None:
        resolved_area = resolve_area(session, filters.area)
        if resolved_area.area_id is None:
            return (), resolved_area, True
        statement = statement.where(Property.area_id == resolved_area.area_id)

    statement = (
        statement.order_by(Property.id)
        .offset(filters.offset)
        .limit(filters.limit)
    )
    return tuple(session.scalars(statement).all()), resolved_area, False


def search_properties(
    session: Session,
    filters: PropertySearchFilters,
    *,
    require_criteria: bool = False,
    include_alternatives: bool = False,
) -> PropertySearchResult:
    """Apply validated filters and return rows with an explicit outcome.

    ``browse`` callers such as ``GET /properties`` keep the existing behavior
    of listing rows when no filters are supplied. Agent/tool callers pass
    ``require_criteria=True`` so an unfiltered query cannot masquerade as a
    matching search. Alternatives are never included in ``properties``.
    """
    applied_filters = filters.applied_filters()

    if require_criteria and not applied_filters:
        return PropertySearchResult(
            properties=(),
            resolved_area=None,
            match_status=INSUFFICIENT_EVIDENCE,
            no_match_reason="no_structured_criteria",
            message=_MESSAGES["no_structured_criteria"],
            applied_filters=applied_filters,
        )

    rows, resolved_area, area_unresolved = _query_properties(session, filters)

    if area_unresolved:
        alternatives = (
            _build_alternatives(
                session,
                filters,
                excluded_ids=set(),
            )
            if include_alternatives
            else ()
        )
        return PropertySearchResult(
            properties=(),
            resolved_area=resolved_area,
            match_status=NO_MATCH,
            no_match_reason="unresolved_area",
            message=_MESSAGES["unresolved_area"],
            applied_filters=applied_filters,
            alternatives=alternatives,
        )

    if rows:
        return PropertySearchResult(
            properties=rows,
            resolved_area=resolved_area,
            match_status=MATCH,
            applied_filters=applied_filters,
        )

    if not applied_filters:
        return PropertySearchResult(
            properties=(),
            resolved_area=resolved_area,
            match_status=NO_MATCH,
            no_match_reason="empty_inventory",
            message=_MESSAGES["empty_inventory"],
            applied_filters=applied_filters,
        )

    alternatives = (
        _build_alternatives(
            session,
            filters,
            excluded_ids={row.id for row in rows},
        )
        if include_alternatives
        else ()
    )
    return PropertySearchResult(
        properties=(),
        resolved_area=resolved_area,
        match_status=NO_MATCH,
        no_match_reason="strict_filters_no_match",
        message=_MESSAGES["strict_filters_no_match"],
        applied_filters=applied_filters,
        alternatives=alternatives,
    )


def _build_alternatives(
    session: Session,
    filters: PropertySearchFilters,
    *,
    excluded_ids: set[int],
    max_alternatives: int = 5,
) -> tuple[PropertyAlternative, ...]:
    """Relax one structured filter at a time and label each suggestion."""
    applied = filters.applied_filters()
    if not applied:
        return ()

    seen = set(excluded_ids)
    candidates: list[tuple[str, list[Property]]] = []
    for field_name in _FILTER_FIELDS:
        if field_name not in applied:
            continue
        relaxed = replace(filters, **{field_name: None}, offset=0)
        rows, _resolved, _unresolved = _query_properties(session, relaxed)
        candidates.append((field_name, list(rows)))

    alternatives: list[PropertyAlternative] = []

    def add(field_name: str, row: Property) -> None:
        if row.id in seen:
            return
        seen.add(row.id)
        alternatives.append(
            PropertyAlternative(
                property=row,
                relaxed_filter=field_name,
                unmet_requirements=(_FILTER_LABELS[field_name],),
                explanation=_explain_alternative(
                    row,
                    field_name,
                    applied[field_name],
                    filters,
                ),
            )
        )

    # Round-robin across relaxed filters so every relaxed constraint has a
    # chance to surface before one broad relaxation fills the alternatives
    # quota. Near matches keep their most specific suggestion visible.
    cursor: dict[str, int] = {field_name: 0 for field_name, _ in candidates}
    while len(alternatives) < max_alternatives:
        progressed = False
        for field_name, rows in candidates:
            if len(alternatives) >= max_alternatives:
                break
            index = cursor[field_name]
            while index < len(rows) and rows[index].id in seen:
                index += 1
            if index >= len(rows):
                cursor[field_name] = index
                continue
            add(field_name, rows[index])
            cursor[field_name] = index + 1
            progressed = True
        if not progressed:
            break
    return tuple(alternatives)


def _explain_alternative(
    row: Property,
    field_name: str,
    value: Any,
    filters: PropertySearchFilters,
) -> str:
    prefix = "Alternative — does not satisfy"
    if field_name == "max_price":
        return (
            f"{prefix} max_price: listing price is {row.price_etb} ETB, "
            f"above the requested maximum of {value} ETB."
        )
    if field_name == "min_price":
        return (
            f"{prefix} min_price: listing price is {row.price_etb} ETB, "
            f"below the requested minimum of {value} ETB."
        )
    if field_name == "area":
        area_name = row.area.name if row.area is not None else "an unknown area"
        return (
            f"{prefix} area: listing is in {area_name}, not the requested "
            f"area {value!r}."
        )
    if field_name == "listing_type":
        return (
            f"{prefix} listing_type: listing is for {row.listing_type}, "
            f"not {value}."
        )
    if field_name == "property_type":
        return (
            f"{prefix} property_type: listing type is "
            f"{row.property_type or 'unknown'}, not {value}."
        )
    if field_name == "bedrooms":
        return (
            f"{prefix} bedrooms: listing has {row.bedrooms} bedrooms, "
            f"not {value}."
        )
    if field_name == "furnished":
        if row.furnished is True:
            actual = "furnished"
        elif row.furnished is False:
            actual = "unfurnished"
        else:
            actual = "unknown"
        return (
            f"{prefix} furnished: listing is {actual}, "
            f"not {value}."
        )
    if field_name == "status":
        return (
            f"{prefix} status: listing status is {row.status}, not {value}."
        )
    return f"{prefix} {field_name}."


def get_property_by_id(session: Session, property_id: int) -> Property | None:
    """Return one property with its area loaded, or ``None`` if missing."""
    return session.scalar(
        select(Property)
        .options(joinedload(Property.area))
        .where(Property.id == property_id)
    )
