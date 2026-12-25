"""Property listing endpoints."""

from typing import Annotated, Literal

from fastapi import APIRouter, Depends, HTTPException, Path, Query
from pydantic import BaseModel, ConfigDict
from sqlalchemy.orm import Session

from app.db.models import Property
from app.db.search import (
    PropertySearchFilters,
    get_property_by_id,
    search_properties,
)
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


@router.get("", response_model=list[PropertyResponse])
def list_properties(
    session: SessionDep,
    listing_type: Annotated[ListingType | None, Query()] = None,
    property_type: Annotated[PropertyType | None, Query()] = None,
    area: Annotated[str | None, Query(min_length=1, max_length=200)] = None,
    min_price: Annotated[int | None, Query(ge=0)] = None,
    max_price: Annotated[int | None, Query(ge=0)] = None,
    bedrooms: Annotated[int | None, Query(ge=0, le=10)] = None,
    furnished: Annotated[bool | None, Query()] = None,
    status: Annotated[PropertyStatus | None, Query()] = None,
    limit: Annotated[int, Query(ge=1, le=100)] = 20,
    offset: Annotated[int, Query(ge=0)] = 0,
) -> list[Property]:
    if min_price is not None and max_price is not None and min_price > max_price:
        raise HTTPException(
            status_code=422,
            detail="min_price must be less than or equal to max_price",
        )

    result = search_properties(
        session,
        PropertySearchFilters(
            listing_type=listing_type,
            property_type=property_type,
            area=area,
            min_price=min_price,
            max_price=max_price,
            bedrooms=bedrooms,
            furnished=furnished,
            status=status,
            limit=limit,
            offset=offset,
        ),
        require_criteria=False,
    )
    return list(result.properties)


@router.get("/{property_id}", response_model=PropertyResponse)
def get_property(
    property_id: Annotated[int, Path(gt=0)],
    session: SessionDep,
) -> Property:
    property_row = get_property_by_id(session, property_id)
    if property_row is None:
        raise HTTPException(status_code=404, detail="Property not found")
    return property_row
