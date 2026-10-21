"""Property listing endpoints."""

from typing import Annotated, Literal

from fastapi import APIRouter, Depends, HTTPException, Path, Query
from pydantic import BaseModel, ConfigDict
from sqlalchemy import func, or_, select
from sqlalchemy.orm import Session, joinedload

from app.db.models import Area, AreaAlias, Property
from app.db.session import get_db

router = APIRouter(prefix="/properties", tags=["properties"])

SessionDep = Annotated[Session, Depends(get_db)]

ListingType = Literal["sale", "rent"]
PropertyType = Literal["apartment", "house", "land", "commercial"]
PropertyStatus = Literal["available", "reserved", "sold", "rented"]


class AreaResponse(BaseModel):
    id: int
    name: str

    model_config = ConfigDict(from_attributes=True)


class PropertyResponse(BaseModel):
    id: int
    title: str
    listing_type: ListingType
    property_type: PropertyType | None
    area: AreaResponse
    address_text: str | None
    price_etb: int
    price_period: Literal["total", "month", "year"]
    bedrooms: int | None
    bathrooms: int | None
    size_sqm: float | None
    furnished: bool | None
    amenities: list[str] | None
    description: str | None
    status: PropertyStatus
    is_synthetic: bool

    model_config = ConfigDict(from_attributes=True)


def _resolve_area_id(session: Session, area: str) -> int | None:
    """Match a trimmed, case-insensitive name or alias exactly.

    There is deliberately no child-area expansion and no fuzzy matching.
    """
    normalized = area.strip().lower()
    return session.scalar(
        select(Area.id)
        .outerjoin(AreaAlias, AreaAlias.area_id == Area.id)
        .where(
            or_(
                func.lower(func.btrim(Area.name)) == normalized,
                AreaAlias.alias == normalized,
            )
        )
        .limit(1)
    )


@router.get("", response_model=list[PropertyResponse])
def list_properties(
    session: SessionDep,
    listing_type: Annotated[ListingType | None, Query()] = None,
    property_type: Annotated[PropertyType | None, Query()] = None,
    area: Annotated[str | None, Query(min_length=1, max_length=200)] = None,
    min_price: Annotated[int | None, Query(ge=0)] = None,
    max_price: Annotated[int | None, Query(ge=0)] = None,
    bedrooms: Annotated[int | None, Query(ge=0, le=10)] = None,
    status: Annotated[PropertyStatus | None, Query()] = None,
    limit: Annotated[int, Query(ge=1, le=100)] = 20,
    offset: Annotated[int, Query(ge=0)] = 0,
) -> list[Property]:
    if min_price is not None and max_price is not None and min_price > max_price:
        raise HTTPException(
            status_code=422,
            detail="min_price must be less than or equal to max_price",
        )

    statement = select(Property).options(joinedload(Property.area))

    if listing_type is not None:
        statement = statement.where(Property.listing_type == listing_type)
    if property_type is not None:
        statement = statement.where(Property.property_type == property_type)
    if min_price is not None:
        statement = statement.where(Property.price_etb >= min_price)
    if max_price is not None:
        statement = statement.where(Property.price_etb <= max_price)
    if bedrooms is not None:
        statement = statement.where(Property.bedrooms == bedrooms)
    if status is not None:
        statement = statement.where(Property.status == status)

    if area is not None:
        area_id = _resolve_area_id(session, area)
        if area_id is None:
            # Returning everything would silently drop an area filter the
            # caller asked for, so an unknown area means no matches.
            return []
        statement = statement.where(Property.area_id == area_id)

    statement = statement.order_by(Property.id).offset(offset).limit(limit)
    return list(session.scalars(statement).all())


@router.get("/{property_id}", response_model=PropertyResponse)
def get_property(
    property_id: Annotated[int, Path(gt=0)],
    session: SessionDep,
) -> Property:
    property_row = session.scalar(
        select(Property)
        .options(joinedload(Property.area))
        .where(Property.id == property_id)
    )
    if property_row is None:
        raise HTTPException(status_code=404, detail="Property not found")
    return property_row
