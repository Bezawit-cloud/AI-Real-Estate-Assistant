"""Pydantic contracts for structured property-requirement extraction."""

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

ListingType = Literal["sale", "rent"]
PropertyType = Literal["apartment", "house", "land", "commercial"]


class Requirements(BaseModel):
    """Validated search criteria; missing values stay unknown as ``None``."""

    model_config = ConfigDict(extra="forbid")

    area: str | None = None
    min_budget_etb: int | None = Field(default=None, gt=0, strict=True)
    max_budget_etb: int | None = Field(default=None, gt=0, strict=True)
    property_type: PropertyType | None = None
    bedrooms: int | None = Field(default=None, ge=0, le=10)
    listing_type: ListingType | None = None
    furnished: bool | None = None

    @model_validator(mode="after")
    def _budget_range_is_ordered(self) -> "Requirements":
        if (
            self.min_budget_etb is not None
            and self.max_budget_etb is not None
            and self.min_budget_etb > self.max_budget_etb
        ):
            raise ValueError(
                "min_budget_etb must be less than or equal to max_budget_etb"
            )
        return self


class Clarification(BaseModel):
    """A single question to ask when required information is missing."""

    model_config = ConfigDict(extra="forbid")

    question: str = Field(min_length=1)


ExtractionResult = Requirements | Clarification
