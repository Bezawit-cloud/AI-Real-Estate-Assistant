"""Extraction to database-backed area resolution and property search."""

from __future__ import annotations

from dataclasses import dataclass

from sqlalchemy.orm import Session

from app.db.models import Property
from app.db.search import (
    AreaResolution,
    PropertySearchFilters,
    search_properties,
)
from app.llm.client import LLMClient
from app.llm.extraction import extract_requirements
from app.llm.requirements import Clarification, Requirements
from app.retrieval.contracts import MatchStatus


@dataclass(frozen=True)
class MessageSearchResult:
    """One extracted result plus rows returned by PostgreSQL, if any."""

    requirements: Requirements | Clarification
    resolved_area: AreaResolution | None
    properties: tuple[Property, ...]
    match_status: MatchStatus | None = None
    no_match_reason: str | None = None
    message: str | None = None

    @property
    def clarification(self) -> Clarification | None:
        if isinstance(self.requirements, Clarification):
            return self.requirements
        return None


def search_from_message(
    message: str,
    *,
    client: LLMClient,
    session: Session | None,
    limit: int = 20,
) -> MessageSearchResult:
    """Extract requirements, resolve the raw area, then query PostgreSQL.

    A clarification never touches the database. The raw extracted area is
    retained on ``requirements.area``; resolution only adds canonical details.
    """
    if not 1 <= limit <= 100:
        raise ValueError("limit must be between 1 and 100")

    extracted = extract_requirements(message, client=client)
    if isinstance(extracted, Clarification):
        return MessageSearchResult(
            requirements=extracted,
            resolved_area=None,
            properties=(),
        )

    if session is None:
        raise ValueError("a database session is required for property search")

    result = search_properties(
        session,
        PropertySearchFilters(
            listing_type=extracted.listing_type,
            property_type=extracted.property_type,
            area=extracted.area,
            min_price=extracted.min_budget_etb,
            max_price=extracted.max_budget_etb,
            bedrooms=extracted.bedrooms,
            furnished=extracted.furnished,
            limit=limit,
        ),
        require_criteria=True,
    )
    return MessageSearchResult(
        requirements=extracted,
        resolved_area=result.resolved_area,
        properties=result.properties,
        match_status=result.match_status,
        no_match_reason=result.no_match_reason,
        message=result.message,
    )
