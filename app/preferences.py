"""Deterministic customer-preference parsing and merge rules.

The model may help with conversation, but persisted search preferences are
updated and enforced by Python. This module has no database or LLM dependency
so the rules can be unit-tested directly.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from decimal import Decimal, InvalidOperation
from typing import Any, Literal

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    ValidationError,
    field_validator,
    model_validator,
)

from app.llm.requirements import ListingType, PropertyType

PREFERENCE_FIELDS = (
    "area",
    "min_budget_etb",
    "max_budget_etb",
    "bedrooms",
    "property_type",
    "listing_type",
    "furnished",
)

RELATIVE_BUDGET_CLARIFICATION = "What is your new maximum budget in ETB?"
BUDGET_CONFLICT_CLARIFICATION = "Which budget range should I use?"
PREFERENCE_AMBIGUITY_CLARIFICATION = "Could you confirm which option you prefer?"

_FIELD_CLARIFICATIONS = {
    "area": "Which area would you prefer?",
    "min_budget_etb": "Which budget range would you prefer?",
    "max_budget_etb": "Which budget range would you prefer?",
    "bedrooms": "How many bedrooms would you prefer?",
    "bathrooms": "How many bathrooms would you prefer?",
    "property_type": "Which property type would you prefer?",
    "listing_type": "Are you looking to rent or buy?",
    "furnished": "Would you prefer furnished or unfurnished?",
}

# Deterministic relative-budget rules. The stored max budget is preferred as
# the reference; a stored min budget is used only when no max is present.
RELATIVE_BUDGET_PERCENTAGES = {
    "little": 5,
    "standard": 10,
    "much": 20,
}

_UNSET = object()


class PreferenceValues(BaseModel):
    """Validated persisted preferences for one conversation."""

    model_config = ConfigDict(extra="forbid")

    area: str | None = Field(default=None, min_length=1, max_length=200)
    min_budget_etb: int | None = Field(default=None, gt=0, strict=True)
    max_budget_etb: int | None = Field(default=None, gt=0, strict=True)
    property_type: PropertyType | None = None
    bedrooms: int | None = Field(default=None, ge=0, le=10)
    listing_type: ListingType | None = None
    furnished: bool | None = None

    @field_validator("area")
    @classmethod
    def _strip_area(cls, value: str | None) -> str | None:
        if value is None:
            return None
        cleaned = " ".join(value.split())
        if not cleaned:
            raise ValueError("area must not be blank")
        return cleaned

    @model_validator(mode="after")
    def _budget_range_is_ordered(self) -> "PreferenceValues":
        if (
            self.min_budget_etb is not None
            and self.max_budget_etb is not None
            and self.min_budget_etb > self.max_budget_etb
        ):
            raise ValueError(
                "min_budget_etb must be less than or equal to max_budget_etb"
            )
        return self

    def as_dict(self) -> dict[str, Any]:
        return {
            field_name: getattr(self, field_name)
            for field_name in PREFERENCE_FIELDS
        }

    @property
    def is_empty(self) -> bool:
        return all(
            getattr(self, field_name) is None
            for field_name in PREFERENCE_FIELDS
        )


@dataclass(frozen=True)
class RelativeBudgetRequest:
    """A deterministic qualitative adjustment to an existing budget."""

    direction: Literal["lower", "higher"]
    percent: int


@dataclass(frozen=True)
class PreferencePatch:
    """Only the fields mentioned in one customer message."""

    changes: dict[str, Any] = field(default_factory=dict)
    clarification: str | None = None
    relative_budget: RelativeBudgetRequest | None = None
    # Mentions qualified as temporary are kept separate so they never become
    # long-term persisted preferences.
    temporary_changes: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class PreferenceMergeResult:
    """Merged preferences plus the fields that actually changed."""

    values: PreferenceValues
    changed_fields: tuple[str, ...]
    clarification: str | None = None
    temporary_changes: dict[str, Any] = field(default_factory=dict)


# ---------------------------------------------------------------------------
# Deterministic parsing helpers
# ---------------------------------------------------------------------------

_AREA_CLEAR_PATTERNS = (
    re.compile(
        r"\b(?:any|no)\s+(?:area|location|place|neighbou?rhood)"
        r"(?:\s+preference)?\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"\b(?:area|location|place|neighbou?rhood)\s+"
        r"(?:doesn't|does not|don't|do not)\s+matter\b",
        re.IGNORECASE,
    ),
    re.compile(r"\b(?:anywhere|any\s+place|any\s+location)\b", re.IGNORECASE),
    re.compile(
        r"\b(?:clear|remove|forget|reset|drop|delete)\s+(?:the\s+|my\s+)?"
        r"(?:area|location|place)(?:\s+preference)?\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"\bno\s+longer\s+(?:care|mind|need|want)\s+"
        r"(?:about\s+|a\s+|an\s+|the\s+)?"
        r"(?:area|location|place)(?:\s+preference)?\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"\bno\s+preference\s+(?:on|for)\s+(?:the\s+)?"
        r"(?:area|location|place)\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"\b(?:area|location|place)\s*(?:is|:|=)\s*(?:any|none|clear)\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"\b(?:change|switch|set|move)\s+(?:the\s+)?(?:area|location)\s+"
        r"to\s+(?:any|none|clear)\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"\b(?:don't|do not|doesn't|does not)\s+(?:care|mind)\s+"
        r"(?:about\s+)?(?:the\s+)?(?:area|location|place)\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"\b(?:flexible|open)\s+(?:about|on|for|with)\s+(?:the\s+)?"
        r"(?:area|location|place)\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"\b(?:area|location|place)\s+(?:is\s+)?"
        r"(?:not\s+important|flexible|optional)\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"\b(?:don't|do not|doesn't|does not)\s+have\s+"
        r"(?:a\s+|an\s+)?(?:preferred\s+|specific\s+)?"
        r"(?:area|location|place)(?:\s+preference)?\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"\b(?:not\s+(?:particular|picky|fussed)\s+about)\s+"
        r"(?:the\s+)?(?:area|location|place)\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"\b(?:area|location|place)\s+(?:can|may)\s+be\s+"
        r"(?:anything|any)\b",
        re.IGNORECASE,
    ),
    re.compile(r"\b(?:doesn't|does\s+not)\s+matter\s+where\b", re.IGNORECASE),
)

_AREA_REPLACEMENT_PATTERNS = (
    # "Change the area from Bole to Yeka."
    re.compile(
        r"\b(?:change|switch|move|shift)\s+(?:the\s+|my\s+)?"
        r"(?:area|location)\s+from\s+[^,.;!?]+\s+to\s+"
        r"(?P<area>[^,.;!?]+)",
        re.IGNORECASE,
    ),
    # "I don't want to live in Bole anymore, I want Yeka."
    re.compile(
        r"\b(?:i\s+)?(?:don't|do\s+not|no\s+longer)\s+"
        r"(?:want|need|wish)?\s*(?:to\s+)?"
        r"(?:live|stay|be|rent|buy)?\s*(?:in|at|around|near)?\s*"
        r"[^,.;!?]+[,;]\s*(?:i\s+)?(?:want|need|prefer|would\s+like|"
        r"choose|rather\s+have)\s+"
        r"(?:to\s+(?:live|stay|move|rent|buy)\s+)?"
        r"(?:in|at|around|near)?\s*(?P<area>[^,.;!?]+)",
        re.IGNORECASE,
    ),
    # "I changed my mind, I want Yeka instead."
    re.compile(
        r"\b(?:i\s+)?(?:changed\s+my\s+mind|on\s+second\s+thought|"
        r"actually|correction)\b.{0,40}\b(?:want|need|prefer|would\s+like|"
        r"choose)\s+(?:to\s+(?:live|stay|move|rent|buy)\s+)?"
        r"(?:in|at|around|near)?\s*(?P<area>[^,.;!?]+?)"
        r"(?=\s+instead\b|[.;!?]|$)",
        re.IGNORECASE,
    ),
    # "I want Yeka instead."
    re.compile(
        r"\b(?:i\s+)?(?:want|need|prefer|would\s+like)\s+"
        r"(?:to\s+(?:live|stay|move|rent|buy)\s+)?"
        r"(?:in|at|around|near)?\s*(?P<area>[^,.;!?]+?)\s+instead\b",
        re.IGNORECASE,
    ),
)

_AREA_PATTERNS = (
    re.compile(
        r"\b(?:change|switch|move|set|update)\s+(?:the\s+)?"
        r"(?:area|location)\s+to\s+(?P<area>[^,.;!?]+)",
        re.IGNORECASE,
    ),
    re.compile(
        r"\b(?:make|set|change)\s+(?:the\s+)?(?:area|location)\s+"
        r"(?:to\s+|as\s+)?(?P<area>[^,.;!?]+)",
        re.IGNORECASE,
    ),
    re.compile(
        r"\b(?:change|switch|move|relocate)\s+to\s+(?P<area>[^,.;!?]+)",
        re.IGNORECASE,
    ),
    re.compile(
        r"\b(?:area|location)\s*(?:is|:|=)\s*(?P<area>[^,.;!?]+)",
        re.IGNORECASE,
    ),
    re.compile(
        r"\b(?:let'?s\s+)?make\s+it\s+(?P<area>[^,.;!?]+)",
        re.IGNORECASE,
    ),
    re.compile(
        r"\b(?:i'?d|i\s+would|i)\s+prefer\s+(?:the\s+)?"
        r"(?P<area>[^,.;!?]+)",
        re.IGNORECASE,
    ),
    re.compile(
        r"\b(?:i\s+meant|i\s+said|correction)\s*[:,]?\s*"
        r"(?P<area>[^,.;!?]+)",
        re.IGNORECASE,
    ),
    re.compile(
        r"\b(?:actually|correction|no\s*,?\s*wait)\s*,?\s*"
        r"(?P<area>[^,.;!?]+?)\s*,?\s*(?:not|instead\s+of)\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"\bwhat\s+about\s+(?P<area>[^,.;!?]+)",
        re.IGNORECASE,
    ),
    re.compile(
        r"\b(?:in|at|around|near|arounfd|arounf|aroun|aroud|arond|aounf|"
        r"arund|round)\s+(?P<area>[^,.;!?]+)",
        re.IGNORECASE,
    ),
)

_AREA_STOP_WORDS = re.compile(
    r"\b(?:under|below|above|over|with|without|for|and|or|max|maximum|min|"
    r"minimum|budget|up\s+to|less\s+than|more\s+than|between|that|which|where|"
    r"please|thanks|thank\s+you|near|around|in|at|to|from|of|on|by|per|month|"
    r"year|etb|birr|ብር|bedroom|bedrooms|bed|beds|apartment|apartments|house|"
    r"houses|home|homes|land|commercial|rent|rental|renting|rented|sale|buy|"
    r"buying|purchase|purchasing|furnished|unfurnished|furnishing|studio|"
    r"property|properties|listing|listings|flat|flats|villa|office|shop|plot|"
    r"area|place|location|something|anything|nothing|cheap|cheaper|cheapest|"
    r"expensive|affordable|lower|higher|least|most|need|needs|want|wants|"
    r"looking|searching|seeking|interested|prefer|preferred|the|a|an|this|"
    r"these|those|it|its|market|process|terms|general|particular|moment|"
    r"future|road|roads|street|streets|station|corner|quiet|busy|hurry|rush|"
    r"fact|case|point|time|night|day|week|month|weekend|today|tomorrow|soon|"
    r"addition|total|all|both|either|neither|now|actually|instead|also|"
    r"anymore|currently|previously|rather|parking|balcony|elevator|gym|"
    r"garden|security|generator|furniture|kitchen|pool|wifi|internet|"
    r"i|we|they|he|she|you|meant|said|actually|maybe|perhaps|probably|"
    r"still|only|"
    r"one|two|three|four|five|six|seven|eight|nine|ten)\b",
    re.IGNORECASE,
)

_AREA_NEGATION_CLEAR_PATTERNS = (
    re.compile(
        r"\b(?:i\s+)?(?:don't|do\s+not|no\s+longer)\s+"
        r"(?:want|need|wish)?\s*(?:to\s+)?"
        r"(?:live|stay|be)\s+in\b.{0,80}\b(?:anymore|any\s+more)\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"\b(?:i\s+)?(?:don't|do\s+not)\s+want\s+"
        r"(?:the\s+)?(?:area|location)\b.{0,40}\b(?:anymore|any\s+more)\b",
        re.IGNORECASE,
    ),
)

_PROPERTY_TYPE_PATTERNS = {
    "apartment": re.compile(
        r"\b(?:apartment|apartments|flat|flats|condo|condominium)\b|አፓርታማ",
        re.IGNORECASE,
    ),
    "house": re.compile(
        r"\b(?:house|houses|home|homes|hoem|hoems|hom|homs|hme|villa|"
        r"villas|bungalow)\b|ቤት",
        re.IGNORECASE,
    ),
    "land": re.compile(r"\b(?:land|plots?)\b|መሬት", re.IGNORECASE),
    "commercial": re.compile(
        r"\b(?:commercial|office|offices|shop|shops|store|stores|retail)\b|"
        r"ሱቅ|ቢሮ",
        re.IGNORECASE,
    ),
}

_PROPERTY_TYPE_WORDS = {
    "apartment": "apartment",
    "apartments": "apartment",
    "flat": "apartment",
    "flats": "apartment",
    "condo": "apartment",
    "condominium": "apartment",
    "house": "house",
    "houses": "house",
    "home": "house",
    "homes": "house",
    "hoem": "house",
    "hoems": "house",
    "hom": "house",
    "homs": "house",
    "hme": "house",
    "villa": "house",
    "villas": "house",
    "bungalow": "house",
    "land": "land",
    "plot": "land",
    "plots": "land",
    "commercial": "commercial",
    "office": "commercial",
    "offices": "commercial",
    "shop": "commercial",
    "shops": "commercial",
    "store": "commercial",
    "stores": "commercial",
    "retail": "commercial",
}
_PROPERTY_TYPE_NEGATION_PATTERNS = (
    re.compile(
        r"\b(?:not|isn't|is\s+not|don't\s+want|do\s+not\s+want|"
        r"no\s+longer\s+want|no\s+longer\s+need|don't\s+need|"
        r"do\s+not\s+need|not\s+looking\s+for|stop\s+looking\s+for)\s+"
        r"(?:a\s+|an\s+|the\s+)?"
        r"(?P<type>apartment|apartments|flat|flats|condo|condominium|"
        r"house|houses|home|homes|villa|villas|bungalow|land|plot|plots|"
        r"commercial|office|offices|shop|shops|store|stores|retail)\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"\binstead\s+of\s+(?:a\s+|an\s+|the\s+)?"
        r"(?P<type>apartment|apartments|flat|flats|condo|condominium|"
        r"house|houses|home|homes|villa|villas|bungalow|land|plot|plots|"
        r"commercial|office|offices|shop|shops|store|stores|retail)\b",
        re.IGNORECASE,
    ),
)

_PROPERTY_TYPE_CLEAR_PATTERNS = (
    re.compile(
        r"\b(?:any|no)\s+(?:property\s+type|type\s+of\s+property|"
        r"property\s+preference)\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"\bproperty\s+type\s+(?:doesn't|does not|don't|do not)\s+matter\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"\b(?:clear|remove|forget|reset|drop|delete)\s+"
        r"(?:the\s+|my\s+)?property\s+type(?:\s+preference)?\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"\bno\s+longer\s+(?:care|mind|need|want)\s+"
        r"(?:about\s+|a\s+|an\s+|the\s+)?property\s+type\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"\b(?:don't|do not|doesn't|does not)\s+(?:care|mind)\s+"
        r"(?:about\s+)?(?:the\s+)?property\s+type\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"\bproperty\s+type\s+(?:is\s+)?not\s+important\b",
        re.IGNORECASE,
    ),
)

_LISTING_TYPE_CLEAR_PATTERNS = (
    re.compile(r"\b(?:any|no)\s+listing\s+type\b", re.IGNORECASE),
    re.compile(
        r"\blisting\s+type\s+(?:doesn't|does not|don't|do not)\s+matter\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"\b(?:clear|remove|forget|reset|drop|delete)\s+"
        r"(?:the\s+|my\s+)?listing\s+type(?:\s+preference)?\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"\bno\s+longer\s+(?:care|mind|need|want)\s+"
        r"(?:about\s+|a\s+|an\s+|the\s+)?listing\s+type\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"\b(?:don't|do\s+not|doesn't|does\s+not)\s+care\s+(?:if\s+)?"
        r"(?:it(?:'s|\s+is)\s+)?(?:for\s+)?(?:rent|rental|sale|buying)\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"\b(?:buy\s+or\s+rent|rent\s+or\s+buy)\s+doesn't\s+matter\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"\b(?:either\s+)?(?:buy|buying|rent|renting|sale)\s+or\s+"
        r"(?:buy|buying|rent|renting|sale)\s+(?:is\s+)?"
        r"(?:fine|ok(?:ay)?|doesn't\s+matter)\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"\b(?:don't|do not|doesn't|does not)\s+(?:care|mind)\s+"
        r"(?:about\s+|if\s+)?(?:i\s+)?(?:the\s+)?"
        r"(?:listing\s+type|buying|renting|purchasing)\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"\blisting\s+type\s+(?:is\s+)?not\s+important\b",
        re.IGNORECASE,
    ),
)

_BEDROOM_CLEAR_PATTERNS = (
    re.compile(r"\b(?:any|no)\s+(?:number\s+of\s+)?bedrooms?\b", re.IGNORECASE),
    re.compile(
        r"\bbedrooms?\s+(?:doesn't|does not|don't|do not)\s+matter\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"\b(?:clear|remove|forget|reset|drop|delete)\s+"
        r"(?:the\s+|my\s+|any\s+)?(?:\d+\s+)?bedrooms?"
        r"(?:\s+(?:preference|requirement|filter))?\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"\bno\s+longer\s+(?:care|mind|need|want)\s+"
        r"(?:about\s+|a\s+|an\s+|the\s+)?(?:specific\s+)?"
        r"(?:\d+\s+)?bedrooms?\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"\b(?:don't|do\s+not|no\s+longer)\s+(?:need|want|care\s+about|mind)\s+"
        r"(?:\d+\s+)?bedrooms?\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"\bbedrooms?\s+(?:is|are)?\s*no\s+longer\s+"
        r"(?:needed|important|required)\b",
        re.IGNORECASE,
    ),
    re.compile(r"\bno\s+bedroom\s+preference\b", re.IGNORECASE),
    re.compile(
        r"\b(?:don't|do not|doesn't|does not)\s+(?:care|mind)\s+"
        r"(?:about\s+)?(?:the\s+)?(?:number\s+of\s+)?bedrooms?\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"\bbedrooms?\s+(?:is\s+)?not\s+important\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"\b(?:flexible|open)\s+(?:about|on)\s+(?:the\s+)?bedrooms?\b",
        re.IGNORECASE,
    ),
)

_BEDROOM_RANGE_PATTERN = re.compile(
    r"\b\d+\s*(?:-|–|to)\s*\d+\s*(?:bed\s*rooms?|beds?|br|bdr)\b",
    re.IGNORECASE,
)
_BEDROOM_ALTERNATIVES_PATTERN = re.compile(
    r"\b\d+\s*(?:or|/)\s*\d+\s*(?:bed\s*rooms?|beds?|br|bdr)\b",
    re.IGNORECASE,
)
_BEDROOM_PATTERN = re.compile(
    r"\b(\d+)\s*(?:-|\s)?\s*(?:bed\s*rooms?|beds?|br|bdr)\b",
    re.IGNORECASE,
)
_BEDROOM_NEGATION_PATTERN = re.compile(
    r"\b(?:not|instead\s+of|no\s+longer|don't\s+want|do\s+not\s+want|"
    r"don't\s+need|do\s+not\s+need)\s+\d+\s*"
    r"(?:bed\s*rooms?|beds?|br|bdr)\b",
    re.IGNORECASE,
)
_STUDIO_PATTERN = re.compile(r"\bstudio\b", re.IGNORECASE)

_FURNISHED_CLEAR_PATTERNS = (
    re.compile(
        r"\b(?:any|no)\s+furnish(?:ing|ed)?(?:\s+preference)?\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"\bfurnish(?:ing|ed)?\s+(?:doesn't|does not|don't|do not)\s+matter\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"\bfurniture\s+(?:doesn't|does not|don't|do not)\s+matter\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"\b(?:clear|remove|forget|reset|drop|delete)\s+"
        r"(?:the\s+|my\s+)?furnish(?:ing|ed)?(?:\s+preference)?\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"\bno\s+longer\s+(?:care|mind|need|want)\s+"
        r"(?:about\s+|a\s+|an\s+|the\s+)?furnish(?:ing|ed)?\b",
        re.IGNORECASE,
    ),
    re.compile(r"\bunfurnished\s+or\s+furnished\b", re.IGNORECASE),
    re.compile(r"\bfurnished\s+or\s+unfurnished\b", re.IGNORECASE),
    re.compile(
        r"\b(?:don't|do not|doesn't|does not)\s+(?:care|mind)\s+"
        r"(?:about\s+|if\s+|whether\s+)?(?:it\s+is\s+|it'?s\s+)?"
        r"furnish(?:ing|ed)?\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"\bfurnish(?:ing|ed)?\s+(?:is\s+)?not\s+important\b",
        re.IGNORECASE,
    ),
)

_FURNISHED_FALSE_PATTERNS = (
    re.compile(r"\bunfurnished\b", re.IGNORECASE),
    re.compile(r"\bnot\s+furnished\b", re.IGNORECASE),
    re.compile(r"\bwithout\s+furniture\b", re.IGNORECASE),
    re.compile(r"\bno\s+furniture\b", re.IGNORECASE),
    re.compile(r"\bfurnished\s*[:=]\s*(?:no|false)\b", re.IGNORECASE),
    re.compile(
        r"\b(?:don't|do not|doesn't|does not)\s+(?:need|want)\s+"
        r"(?:it\s+)?(?:to\s+be\s+)?furnished\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"\bfurnished\s+(?:is\s+)?not\s+(?:needed|required)\b",
        re.IGNORECASE,
    ),
)

_FURNISHED_TRUE_PATTERNS = (
    re.compile(r"\bfurnished\b", re.IGNORECASE),
    re.compile(r"\bwith\s+furniture\b", re.IGNORECASE),
    re.compile(r"\bfurnished\s*[:=]\s*(?:yes|true)\b", re.IGNORECASE),
)

_BUDGET_CLEAR_BOTH_PATTERNS = (
    re.compile(
        r"\b(?:clear|remove|forget|reset|drop|delete)\s+"
        r"(?:the\s+|my\s+)?(?:budget|price)(?:\s+(?:range|limit|preference))?\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"\bno\s+longer\s+(?:care|mind|need|want)\s+"
        r"(?:about\s+|a\s+|an\s+|the\s+)?(?:budget|price)"
        r"(?:\s+limit)?\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"\b(?:budget|price)\s+(?:doesn't|does not|don't|do not)\s+matter\b",
        re.IGNORECASE,
    ),
    re.compile(r"\b(?:any|no)\s+(?:budget|price)(?:\s+limit)?\b", re.IGNORECASE),
    re.compile(
        r"\b(?:budget|price)\s+(?:is\s+)?not\s+important\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"\b(?:don't|do not)\s+have\s+(?:a\s+)?(?:budget|price)\s+limit\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"\b(?:don't|do not|doesn't|does not)\s+(?:care|mind)\s+"
        r"(?:about\s+)?(?:the\s+)?(?:budget|price)\b",
        re.IGNORECASE,
    ),
)

_BUDGET_CLEAR_MAX_PATTERNS = (
    re.compile(
        r"\b(?:clear|remove|forget|reset)\s+(?:the\s+|my\s+)?"
        r"(?:max|maximum)\s+(?:budget|price)\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"\b(?:max|maximum)\s+(?:budget|price)\s*(?:is\s*)?"
        r"(?:any|none|clear|no\s+limit)\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"\bno\s+(?:max|maximum)\s+(?:budget|price|limit)\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"\b(?:don't|do not|doesn't|does not)\s+(?:care|mind)\s+"
        r"(?:about\s+)?(?:the\s+)?(?:max|maximum)\s+(?:budget|price)\b",
        re.IGNORECASE,
    ),
)

_BUDGET_CLEAR_MIN_PATTERNS = (
    re.compile(
        r"\b(?:clear|remove|forget|reset)\s+(?:the\s+|my\s+)?"
        r"(?:min|minimum)\s+(?:budget|price)\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"\b(?:min|minimum)\s+(?:budget|price)\s*(?:is\s*)?"
        r"(?:any|none|clear|no\s+limit)\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"\b(?:don't|do not|doesn't|does not)\s+(?:care|mind)\s+"
        r"(?:about\s+)?(?:the\s+)?(?:min|minimum)\s+(?:budget|price)\b",
        re.IGNORECASE,
    ),
)

_RELATIVE_BUDGET_PATTERN = re.compile(
    r"\b(?:cheaper|less\s+expensive|more\s+expensive|more\s+affordable|"
    r"lower\s+(?:price|budget|cost|rent)|higher\s+(?:price|budget|cost|rent)|"
    r"increase\s+(?:the\s+|my\s+)?budget|"
    r"decrease\s+(?:the\s+|my\s+)?budget|"
    r"reduce\s+(?:the\s+|my\s+)?budget|go\s+lower|lower\s+it|"
    r"(?:pay|spend|cost)\s+less)\b",
    re.IGNORECASE,
)

_LITTLE_CHEAPER_PATTERN = re.compile(
    r"\b(?:a\s+(?:little|bit)|slightly)\s+"
    r"(?:cheaper|less\s+expensive|more\s+affordable)\b",
    re.IGNORECASE,
)
_MUCH_CHEAPER_PATTERN = re.compile(
    r"\b(?:much|way|far|significantly|substantially)\s+"
    r"(?:cheaper|less\s+expensive|more\s+affordable)\b",
    re.IGNORECASE,
)
_LITTLE_MORE_EXPENSIVE_PATTERN = re.compile(
    r"\b(?:a\s+(?:little|bit)|slightly)\s+more\s+expensive\b",
    re.IGNORECASE,
)
_MUCH_MORE_EXPENSIVE_PATTERN = re.compile(
    r"\b(?:much|way|far|significantly|substantially)\s+more\s+expensive\b",
    re.IGNORECASE,
)
_CHEAPER_PATTERN = re.compile(
    r"\b(?:something\s+)?(?:cheaper|less\s+expensive|more\s+affordable)\b|"
    r"\b(?:lower|reduce|decrease)\s+(?:the\s+|my\s+)?"
    r"(?:budget|price|cost|rent)\b",
    re.IGNORECASE,
)
_MORE_EXPENSIVE_PATTERN = re.compile(
    r"\b(?:something\s+)?more\s+expensive\b|"
    r"\b(?:higher|increase|raise)\s+(?:the\s+|my\s+)?"
    r"(?:budget|price|cost|rent)\b",
    re.IGNORECASE,
)

_AMOUNT_NOT_ATTRIBUTE = (
    r"(?![\s-]*(?:bed\s*rooms?|beds?|br\b|bdr\b|bath(?:room)?s?|"
    r"sqm|square\s+met(?:er|re)s?|years?|months?|days?))"
)
_AMOUNT_TOKEN = (
    r"(?<![\w])\d[\d,]*(?:\.\d+)?\s*"
    r"(?:thousand|million|k|m)?\s*(?:etb|birr|ብር)?(?![\w])"
    + _AMOUNT_NOT_ATTRIBUTE
)
_AMOUNT_TOKEN_RE = re.compile(
    r"^(?P<number>\d[\d,]*(?:\.\d+)?)\s*"
    r"(?P<unit>thousand|million|k|m)?\s*"
    r"(?P<currency>etb|birr|ብር)?$",
    re.IGNORECASE,
)

_RANGE_PATTERNS = (
    re.compile(
        rf"\bbetween\s+({_AMOUNT_TOKEN})\s+and\s+({_AMOUNT_TOKEN})",
        re.IGNORECASE,
    ),
    re.compile(
        rf"\bfrom\s+({_AMOUNT_TOKEN})\s+to\s+({_AMOUNT_TOKEN})",
        re.IGNORECASE,
    ),
    re.compile(
        rf"({_AMOUNT_TOKEN})\s*(?:-|–|to)\s*({_AMOUNT_TOKEN})",
        re.IGNORECASE,
    ),
)

_MIN_BUDGET_PATTERNS = (
    re.compile(
        rf"\b(?:min(?:imum)?|at\s+least|starting\s+at|above|over|"
        rf"more\s+than|higher\s+than|more\s+expensive\s+than)\s*"
        rf"(?:budget|price|cost|rent)?\s*(?:to|of|is|:|=)?\s*"
        rf"({_AMOUNT_TOKEN})",
        re.IGNORECASE,
    ),
    re.compile(rf"\bfrom\s+({_AMOUNT_TOKEN})", re.IGNORECASE),
    re.compile(
        rf"({_AMOUNT_TOKEN})\s*(?:or\s+more|minimum|min)\b",
        re.IGNORECASE,
    ),
)

_MAX_BUDGET_PATTERNS = (
    re.compile(
        rf"\b(?:max(?:imum)?|at\s+most|up\s+to|under|below|"
        rf"less\s+than|no\s+more\s+than|within|around|about|"
        rf"approximately|cheaper\s+than|lower\s+than|"
        rf"less\s+expensive\s+than)\s*"
        rf"(?:budget|price|cost|rent)?\s*(?:to|of|is|:|=)?\s*"
        rf"({_AMOUNT_TOKEN})",
        re.IGNORECASE,
    ),
    re.compile(
        rf"(?<!min )(?<!minimum )(?<!max )(?<!maximum )"
        rf"\bbudget\s*(?:to|of|is|:|=)?\s*({_AMOUNT_TOKEN})",
        re.IGNORECASE,
    ),
)


_AMBIGUITY_HEDGE_PATTERN = re.compile(
    r"\b(?:maybe|perhaps|possibly|probably|likely|might|tentative|"
    r"i\s+guess|kind\s+of|sort\s+of|hard\s+to\s+say)\b|"
    r"\b(?:not\s+sure|unsure|uncertain|not\s+certain)\s+"
    r"(?:if|whether|which|what|about\s+whether|about\s+which)\b",
    re.IGNORECASE,
)
_AMBIGUITY_EITHER_PATTERN = re.compile(
    r"\beither\b.{0,80}\bor\b",
    re.IGNORECASE,
)
_AREA_ALTERNATIVES_PATTERN = re.compile(
    r"\b(?:in|at|around|near|prefer|area\s+is|location\s+is)\s+"
    r"(?P<first>[A-Za-z][\w'’-]*(?:\s+[A-Za-z][\w'’-]*){0,2})\s+or\s+"
    r"(?:(?:in|at|around|near)\s+)?"
    r"(?P<second>[A-Za-z][\w'’-]*(?:\s+[A-Za-z][\w'’-]*){0,2})",
    re.IGNORECASE,
)
_LISTING_ALTERNATIVES_PATTERN = re.compile(
    r"\b(?:rent|renting|rental)\s+or\s+(?:buy|buying|purchase|sale)\b|"
    r"\b(?:buy|buying|purchase|sale)\s+or\s+(?:rent|renting|rental)\b",
    re.IGNORECASE,
)
_TEMPORAL_CUE_PATTERN = re.compile(
    r"\b(?:temporarily|temporary|for\s+now|for\s+the\s+time\s+being|"
    r"just\s+for\s+(?:now|today|tonight|"
    r"this\s+(?:week|weekend|month|year|trip)|"
    r"the\s+(?:weekend|week|month)|"
    r"a\s+(?:few\s+days|week|month))|"
    r"short[- ]term|this\s+(?:weekend|week|month)\s+only|"
    r"right\s+now\s+only|"
    r"for\s+the\s+(?:weekend|week|month)\s+only)\b",
    re.IGNORECASE,
)


def _parse_amount_match(
    match: re.Match[str],
    *,
    default_unit: str | None = None,
) -> int | None:
    try:
        number = Decimal(match.group("number").replace(",", ""))
    except InvalidOperation:
        return None

    unit = (match.group("unit") or default_unit or "").lower()
    multiplier = {
        "": Decimal(1),
        "k": Decimal(1_000),
        "thousand": Decimal(1_000),
        "m": Decimal(1_000_000),
        "million": Decimal(1_000_000),
    }[unit]
    value = number * multiplier
    if value <= 0 or value != value.to_integral_value():
        return None
    return int(value)


def _parse_amount_token(token: str) -> int | None:
    match = _AMOUNT_TOKEN_RE.fullmatch(token.strip())
    if match is None:
        return None
    return _parse_amount_match(match)


def _parse_amount_pair(
    first_token: str,
    second_token: str,
) -> tuple[int, int] | None:
    first_match = _AMOUNT_TOKEN_RE.fullmatch(first_token.strip())
    second_match = _AMOUNT_TOKEN_RE.fullmatch(second_token.strip())
    if first_match is None or second_match is None:
        return None
    first_unit = first_match.group("unit")
    second_unit = second_match.group("unit")
    if first_unit is None and second_unit is not None:
        first_unit = second_unit
    elif second_unit is None and first_unit is not None:
        second_unit = first_unit
    first = _parse_amount_match(first_match, default_unit=first_unit)
    second = _parse_amount_match(second_match, default_unit=second_unit)
    if first is None or second is None:
        return None
    return first, second


def _is_qualified_amount(token: str) -> bool:
    return bool(
        re.search(
            r"(?:thousand|million|k|m|etb|birr|ብር)\s*$",
            token.strip(),
            re.IGNORECASE,
        )
    )


def _find_amounts(text: str) -> list[tuple[int, bool]]:
    amounts: list[tuple[int, bool]] = []
    for match in re.finditer(_AMOUNT_TOKEN, text, re.IGNORECASE):
        token = match.group(0)
        value = _parse_amount_token(token)
        if value is None:
            continue
        amounts.append((value, _is_qualified_amount(token)))
    return amounts


def _clean_area_candidate(candidate: str) -> str | None:
    cleaned = " ".join(candidate.split())
    cleaned = cleaned.strip(",.;:!?")
    cleaned = re.sub(r"^the\s+", "", cleaned, flags=re.IGNORECASE)
    cleaned = re.sub(r"\s+area$", "", cleaned, flags=re.IGNORECASE)
    cleaned = re.split(r"\s+[-–]\s+|\s+\d", cleaned, maxsplit=1)[0]
    stop = _AREA_STOP_WORDS.search(cleaned)
    if stop is not None:
        cleaned = cleaned[: stop.start()].strip(" \t\r\n,.;:!?-")
    if not cleaned:
        return None
    lowered = cleaned.lower()
    if lowered in {"a", "an", "the", "some", "any", "none", "clear"}:
        return None
    if re.match(r"^(?:a|an)\s+", lowered):
        return None
    if re.match(r"^\d", cleaned):
        return None
    if lowered in {
        "apartment",
        "house",
        "home",
        "land",
        "commercial",
        "rent",
        "rental",
        "sale",
        "buy",
    }:
        return None
    if len(cleaned) > 200:
        return None
    # Keep acronyms such as "CMC" intact while normalizing lowercase area
    # names (for example "bole" -> "Bole") from fast or typo-heavy messages.
    cleaned = " ".join(
        word[:1].upper() + word[1:] if word else word
        for word in cleaned.split(" ")
    )
    return cleaned


def _extract_area(text: str) -> Any:
    for pattern in _AREA_REPLACEMENT_PATTERNS:
        for match in pattern.finditer(text):
            candidate = _clean_area_candidate(match.group("area"))
            if candidate is not None:
                return candidate
    if any(pattern.search(text) for pattern in _AREA_CLEAR_PATTERNS):
        return None
    if any(
        pattern.search(text) for pattern in _AREA_NEGATION_CLEAR_PATTERNS
    ):
        return None
    for pattern in _AREA_PATTERNS:
        for match in pattern.finditer(text):
            candidate = _clean_area_candidate(match.group("area"))
            if candidate is not None:
                return candidate
    return _UNSET


def _listing_negations(text: str) -> tuple[bool, bool, bool]:
    rent_negated = bool(
        re.search(
            r"\b(?:don't|do\s+not|doesn't|does\s+not|not|no\s+longer)\s+"
            r"(?:want|need|wish)?\s*(?:to\s+)?(?:rent|renting|rental)\b"
            r"|\binstead\s+of\s+(?:rent|renting|rental)\b",
            text,
            re.IGNORECASE,
        )
    )
    sale_negated = bool(
        re.search(
            r"\b(?:don't|do\s+not|doesn't|does\s+not|not|no\s+longer)\s+"
            r"(?:want|need|wish)?\s*(?:to\s+)?"
            r"(?:buy|buying|purchase|purchasing)\b"
            r"|\binstead\s+of\s+(?:buy|buying|purchase|purchasing|sale)\b",
            text,
            re.IGNORECASE,
        )
    )
    return rent_negated, sale_negated, (rent_negated or sale_negated)


def _extract_listing_type(text: str) -> Any:
    if any(pattern.search(text) for pattern in _LISTING_TYPE_CLEAR_PATTERNS):
        return None
    lowered = text.lower()
    sale = bool(
        re.search(
            r"\b(?:buy|buying|purchase|purchasing|for\s+sale|sale)\b",
            lowered,
        )
        or "መግዛት" in text
        or "ለመግዛት" in text
    )
    rent = bool(
        re.search(
            r"\b(?:rent|renting|rental|rnet|reent|rend|rnt|lease|leasing|"
            r"for\s+rent)\b",
            lowered,
        )
        or "መከራየት" in text
        or "ለመከራየት" in text
        or "ኪራይ" in text
    )
    rent_negated, sale_negated, any_negation = _listing_negations(text)
    if rent_negated:
        rent = False
    if sale_negated:
        sale = False
    if sale and not rent:
        return "sale"
    if rent and not sale:
        return "rent"
    if any_negation and not rent and not sale:
        return None
    return _UNSET


def _property_type_negations(text: str) -> set[str]:
    negated: set[str] = set()
    for pattern in _PROPERTY_TYPE_NEGATION_PATTERNS:
        for match in pattern.finditer(text):
            canonical = _PROPERTY_TYPE_WORDS.get(match.group("type").lower())
            if canonical is not None:
                negated.add(canonical)
    return negated


def _extract_property_type(text: str) -> Any:
    if any(pattern.search(text) for pattern in _PROPERTY_TYPE_CLEAR_PATTERNS):
        return None
    matches = [
        property_type
        for property_type, pattern in _PROPERTY_TYPE_PATTERNS.items()
        if pattern.search(text)
    ]
    negated = _property_type_negations(text)
    if negated:
        positive_matches = [
            match for match in matches if match not in negated
        ]
        if len(positive_matches) == 1:
            return positive_matches[0]
        if not positive_matches and (
            re.search(r"\b(?:no\s+longer|anymore|any\s+more)\b", text, re.I)
            or re.search(
                r"\b(?:don't|do\s+not)\s+(?:want|need)\b",
                text,
                re.I,
            )
        ):
            return None
        return _UNSET
    if len(matches) == 1:
        return matches[0]
    return _UNSET


def _extract_bedrooms(text: str) -> Any:
    if any(pattern.search(text) for pattern in _BEDROOM_CLEAR_PATTERNS):
        return None
    if _BEDROOM_RANGE_PATTERN.search(text) or _BEDROOM_ALTERNATIVES_PATTERN.search(
        text
    ):
        return _UNSET
    matches = list(_BEDROOM_PATTERN.finditer(text))
    if matches:
        negated_spans = [
            match.span()
            for match in _BEDROOM_NEGATION_PATTERN.finditer(text)
        ]
        positive_values: list[int] = []
        for match in matches:
            negated = any(
                start <= match.start() and match.end() <= end
                for start, end in negated_spans
            )
            if negated:
                continue
            value = int(match.group(1))
            if 0 <= value <= 10:
                positive_values.append(value)
        if len(set(positive_values)) == 1:
            return positive_values[0]
        if positive_values:
            return _UNSET
        if negated_spans and re.search(
            r"\b(?:not|no\s+longer|anymore|any\s+more|don't|do\s+not)\b",
            text,
            re.IGNORECASE,
        ):
            return None
        return _UNSET
    if _STUDIO_PATTERN.search(text):
        return 0
    return _UNSET


def _extract_furnished(text: str) -> Any:
    if any(pattern.search(text) for pattern in _FURNISHED_CLEAR_PATTERNS):
        return None
    if any(pattern.search(text) for pattern in _FURNISHED_FALSE_PATTERNS):
        return False
    if any(pattern.search(text) for pattern in _FURNISHED_TRUE_PATTERNS):
        return True
    return _UNSET


def _extract_relative_budget_request(
    text: str,
) -> RelativeBudgetRequest | None:
    """Map supported qualitative relative phrases to deterministic percentages."""
    if _MUCH_MORE_EXPENSIVE_PATTERN.search(text):
        return RelativeBudgetRequest("higher", RELATIVE_BUDGET_PERCENTAGES["much"])
    if _LITTLE_MORE_EXPENSIVE_PATTERN.search(text):
        return RelativeBudgetRequest(
            "higher",
            RELATIVE_BUDGET_PERCENTAGES["little"],
        )
    if _MUCH_CHEAPER_PATTERN.search(text):
        return RelativeBudgetRequest("lower", RELATIVE_BUDGET_PERCENTAGES["much"])
    if _LITTLE_CHEAPER_PATTERN.search(text):
        return RelativeBudgetRequest(
            "lower",
            RELATIVE_BUDGET_PERCENTAGES["little"],
        )
    if _MORE_EXPENSIVE_PATTERN.search(text):
        return RelativeBudgetRequest(
            "higher",
            RELATIVE_BUDGET_PERCENTAGES["standard"],
        )
    if _CHEAPER_PATTERN.search(text):
        return RelativeBudgetRequest(
            "lower",
            RELATIVE_BUDGET_PERCENTAGES["standard"],
        )
    return None


def _extract_budget_changes(
    text: str,
) -> tuple[dict[str, Any], str | None, RelativeBudgetRequest | None]:
    changes: dict[str, Any] = {}
    if any(pattern.search(text) for pattern in _BUDGET_CLEAR_BOTH_PATTERNS):
        changes["min_budget_etb"] = None
        changes["max_budget_etb"] = None
    if any(pattern.search(text) for pattern in _BUDGET_CLEAR_MAX_PATTERNS):
        changes["max_budget_etb"] = None
    if any(pattern.search(text) for pattern in _BUDGET_CLEAR_MIN_PATTERNS):
        changes["min_budget_etb"] = None

    budget_keyword = bool(
        re.search(r"\b(?:budget|price|cost|rent|afford|spend)\b", text, re.I)
    )
    explicit = False

    for pattern in _RANGE_PATTERNS:
        match = pattern.search(text)
        if match is None:
            continue
        first_token, second_token = match.group(1), match.group(2)
        pair = _parse_amount_pair(first_token, second_token)
        if pair is None:
            continue
        if not (
            _is_qualified_amount(first_token)
            or _is_qualified_amount(second_token)
            or budget_keyword
        ):
            continue
        changes["min_budget_etb"], changes["max_budget_etb"] = pair
        explicit = True
        break

    if not explicit:
        for pattern in _MIN_BUDGET_PATTERNS:
            match = pattern.search(text)
            if match is None:
                continue
            value = _parse_amount_token(match.group(1))
            if value is not None:
                changes["min_budget_etb"] = value
                explicit = True
                break

        for pattern in _MAX_BUDGET_PATTERNS:
            match = pattern.search(text)
            if match is None:
                continue
            value = _parse_amount_token(match.group(1))
            if value is not None:
                changes["max_budget_etb"] = value
                explicit = True
                break

    relative_requested = bool(_RELATIVE_BUDGET_PATTERN.search(text))

    if not explicit and not relative_requested:
        qualified = [
            value for value, is_qualified in _find_amounts(text) if is_qualified
        ]
        if qualified:
            changes["max_budget_etb"] = qualified[0]
            explicit = True

    clarification: str | None = None
    relative_budget: RelativeBudgetRequest | None = None
    if relative_requested and not explicit:
        # Numeric deltas such as "cheaper by 10k" are not converted to a
        # guessed percentage; they still request an explicit budget.
        if _find_amounts(text):
            clarification = RELATIVE_BUDGET_CLARIFICATION
        else:
            relative_budget = _extract_relative_budget_request(text)
            if relative_budget is None:
                clarification = RELATIVE_BUDGET_CLARIFICATION

    if explicit:
        min_value = changes.get("min_budget_etb")
        max_value = changes.get("max_budget_etb")
        if (
            min_value is not None
            and max_value is not None
            and min_value > max_value
        ):
            clarification = BUDGET_CONFLICT_CLARIFICATION
            changes.pop("min_budget_etb", None)
            changes.pop("max_budget_etb", None)

    return changes, clarification, relative_budget


def is_temporary_message(message: str) -> bool:
    """Return whether a message qualifies preferences as temporary."""
    return bool(_TEMPORAL_CUE_PATTERN.search(message))


def _clarification_for_fields(fields: list[str]) -> str:
    unique = list(dict.fromkeys(fields))
    if len(unique) == 1:
        return _FIELD_CLARIFICATIONS.get(
            unique[0],
            PREFERENCE_AMBIGUITY_CLARIFICATION,
        )
    return PREFERENCE_AMBIGUITY_CLARIFICATION


def _apply_ambiguity_rules(
    message: str,
    changes: dict[str, Any],
    clarification: str | None,
    relative_budget: RelativeBudgetRequest | None,
) -> tuple[
    dict[str, Any],
    str | None,
    RelativeBudgetRequest | None,
    str | None,
]:
    ambiguous_fields: list[str] = []
    hedge = bool(
        _AMBIGUITY_HEDGE_PATTERN.search(message)
        or _AMBIGUITY_EITHER_PATTERN.search(message)
    )
    if hedge and (changes or relative_budget is not None):
        ambiguous_fields.extend(changes or {"max_budget_etb"})
        changes = {}
        clarification = None
        relative_budget = None

    if _BEDROOM_RANGE_PATTERN.search(message) or _BEDROOM_ALTERNATIVES_PATTERN.search(
        message
    ):
        changes.pop("bedrooms", None)
        ambiguous_fields.append("bedrooms")

    if any(
        _clean_area_candidate(match.group("first")) is not None
        and _clean_area_candidate(match.group("second")) is not None
        for match in _AREA_ALTERNATIVES_PATTERN.finditer(message)
    ):
        changes.pop("area", None)
        ambiguous_fields.append("area")

    property_matches = [
        property_type
        for property_type, pattern in _PROPERTY_TYPE_PATTERNS.items()
        if pattern.search(message)
    ]
    if len(property_matches) > 1 and re.search(r"\bor\b", message, re.I):
        changes.pop("property_type", None)
        ambiguous_fields.append("property_type")

    if _LISTING_ALTERNATIVES_PATTERN.search(message) and not any(
        pattern.search(message) for pattern in _LISTING_TYPE_CLEAR_PATTERNS
    ):
        changes.pop("listing_type", None)
        ambiguous_fields.append("listing_type")

    if ambiguous_fields:
        clarification = _clarification_for_fields(ambiguous_fields)
    return changes, clarification, relative_budget, (
        _clarification_for_fields(ambiguous_fields) if ambiguous_fields else None
    )


def parse_preference_update(message: str) -> PreferencePatch:
    """Parse only the preference fields explicitly mentioned in a message."""
    changes: dict[str, Any] = {}

    area = _extract_area(message)
    if area is not _UNSET:
        changes["area"] = area

    listing_type = _extract_listing_type(message)
    if listing_type is not _UNSET:
        changes["listing_type"] = listing_type

    property_type = _extract_property_type(message)
    if property_type is not _UNSET:
        changes["property_type"] = property_type

    bedrooms = _extract_bedrooms(message)
    if bedrooms is not _UNSET:
        changes["bedrooms"] = bedrooms

    furnished = _extract_furnished(message)
    if furnished is not _UNSET:
        changes["furnished"] = furnished

    budget_changes, clarification, relative_budget = _extract_budget_changes(
        message
    )
    changes.update(budget_changes)

    (
        changes,
        clarification,
        relative_budget,
        ambiguity_clarification,
    ) = _apply_ambiguity_rules(
        message,
        changes,
        clarification,
        relative_budget,
    )
    if ambiguity_clarification is not None:
        clarification = ambiguity_clarification

    if _TEMPORAL_CUE_PATTERN.search(message):
        return PreferencePatch(
            changes={},
            clarification=clarification,
            relative_budget=None,
            temporary_changes=changes,
        )
    return PreferencePatch(
        changes=changes,
        clarification=clarification,
        relative_budget=relative_budget,
    )


def _relative_delta(reference: int, percent: int) -> int:
    """Round a percentage of an ETB budget to the nearest whole birr."""
    return max(1, (reference * percent + 50) // 100)


def _apply_relative_budget(
    current: PreferenceValues,
    request: RelativeBudgetRequest,
) -> tuple[str, int] | None:
    """Apply one deterministic relative change to the stored reference budget."""
    if current.max_budget_etb is not None:
        field_name = "max_budget_etb"
        reference = current.max_budget_etb
    elif current.min_budget_etb is not None:
        field_name = "min_budget_etb"
        reference = current.min_budget_etb
    else:
        return None

    delta = _relative_delta(reference, request.percent)
    if request.direction == "lower":
        new_value = reference - delta
        if new_value <= 0:
            return None
    else:
        new_value = reference + delta

    if field_name == "max_budget_etb":
        if (
            current.min_budget_etb is not None
            and new_value < current.min_budget_etb
        ):
            return None
    elif current.max_budget_etb is not None and new_value > current.max_budget_etb:
        return None
    if new_value == reference:
        return None
    return field_name, new_value


def merge_preferences(
    current: PreferenceValues,
    patch: PreferencePatch,
) -> PreferenceMergeResult:
    """Apply only mentioned fields, preserving omitted fields.

    A budget update that would invert the existing range is not persisted;
    the caller receives a clarification question instead.
    """
    proposed = current.as_dict()
    clarification = patch.clarification
    budget_fields = {"min_budget_etb", "max_budget_etb"}

    for field_name, value in patch.changes.items():
        if field_name in budget_fields:
            continue
        proposed[field_name] = value

    new_min = (
        patch.changes["min_budget_etb"]
        if "min_budget_etb" in patch.changes
        else current.min_budget_etb
    )
    new_max = (
        patch.changes["max_budget_etb"]
        if "max_budget_etb" in patch.changes
        else current.max_budget_etb
    )
    if new_min is not None and new_max is not None and new_min > new_max:
        if clarification is None:
            clarification = BUDGET_CONFLICT_CLARIFICATION
    else:
        if "min_budget_etb" in patch.changes:
            proposed["min_budget_etb"] = new_min
        if "max_budget_etb" in patch.changes:
            proposed["max_budget_etb"] = new_max

    if (
        patch.relative_budget is not None
        and "min_budget_etb" not in patch.changes
        and "max_budget_etb" not in patch.changes
    ):
        relative = _apply_relative_budget(current, patch.relative_budget)
        if relative is None:
            if clarification is None:
                clarification = RELATIVE_BUDGET_CLARIFICATION
        else:
            field_name, new_value = relative
            proposed[field_name] = new_value

    try:
        values = PreferenceValues(**proposed)
    except ValidationError:
        values = current
        if clarification is None:
            clarification = BUDGET_CONFLICT_CLARIFICATION

    changed_fields = tuple(
        field_name
        for field_name in PREFERENCE_FIELDS
        if getattr(values, field_name) != getattr(current, field_name)
    )
    return PreferenceMergeResult(
        values=values,
        changed_fields=changed_fields,
        clarification=clarification,
        temporary_changes=dict(patch.temporary_changes),
    )


def format_preferences_for_prompt(preferences: PreferenceValues) -> str:
    """Render trusted preference state for the agent system prompt."""
    lines = [
        f"- {field_name}: {getattr(preferences, field_name)}"
        for field_name in PREFERENCE_FIELDS
        if getattr(preferences, field_name) is not None
    ]
    if not lines:
        return "No saved customer preferences for this conversation."
    return "\n".join(lines)
