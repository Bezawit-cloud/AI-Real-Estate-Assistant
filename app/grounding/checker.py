"""Deterministic grounding checker for property claims.

``check_grounding(reply, tool_results)`` compares factual claims in an
assistant reply against the tool results returned during the current turn.
It deliberately does not consult conversation history, the database, or a
second LLM.  The only evidence is the supplied ``tool_results`` (the same
shape stored in ``turn_traces.tool_results``).
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from decimal import Decimal, InvalidOperation
from typing import Any, Iterable, Literal

ClaimStatus = Literal["supported", "contradicted", "unsupported"]


@dataclass(frozen=True)
class ClaimResult:
    """One property claim checked against current-turn evidence."""

    claim: str
    field: str
    status: ClaimStatus
    property_id: int | None = None
    claimed_value: Any = None
    evidence: Any = None
    reason: str = ""


@dataclass(frozen=True)
class GroundingResult:
    """All claims found in a reply, grouped by grounding status."""

    claims: tuple[ClaimResult, ...]

    @property
    def supported(self) -> tuple[ClaimResult, ...]:
        return tuple(c for c in self.claims if c.status == "supported")

    @property
    def contradicted(self) -> tuple[ClaimResult, ...]:
        return tuple(c for c in self.claims if c.status == "contradicted")

    @property
    def unsupported(self) -> tuple[ClaimResult, ...]:
        return tuple(c for c in self.claims if c.status == "unsupported")

    @property
    def violations(self) -> tuple[ClaimResult, ...]:
        """Contradicted and unsupported/unverifiable claims."""
        return tuple(c for c in self.claims if c.status != "supported")

    @property
    def is_grounded(self) -> bool:
        return not self.violations


@dataclass
class _Evidence:
    properties: dict[int, dict[str, Any]]
    area_aliases: dict[int, set[str]]


_IGNORED_BROAD_AREAS = {"addis ababa", "addis", "ethiopia"}

_AMENITY_ALIASES: dict[str, tuple[str, ...]] = {
    "access road": ("access road", "road access"),
    "backup generator": ("backup generator", "backup power", "generator"),
    "balcony": ("balcony", "balconies"),
    "city view": ("city view", "city-view", "city views"),
    "corner plot": ("corner plot",),
    "electricity nearby": ("electricity nearby",),
    "elevator": ("elevator", "elevators", "lift"),
    "fenced": ("fenced", "fence"),
    "garden": (
        "garden",
        "gardens",
        "large garden",
        "shared garden",
        "private garden",
        "small garden",
    ),
    "gym": ("gym", "gyms", "fitness center", "fitness centre", "fitness room"),
    "loading area": ("loading area",),
    "multiple rooms": ("multiple rooms",),
    "parking": (
        "parking",
        "parking space",
        "parking spaces",
        "car park",
        "covered parking",
        "parking lot",
        "garage",
        "driveway",
    ),
    "security": ("security",),
    "shared courtyard": ("shared courtyard", "courtyard"),
    "solar water heater": ("solar water heater", "solar heater"),
    "staff room": ("staff room", "staff quarters"),
    "storage": ("storage", "storage room"),
    "street frontage": ("street frontage", "street-front"),
    "water line": ("water line",),
    "water tank": ("water tank", "water tanks", "shared water tank"),
    # Common amenities not in the synthetic inventory; used to catch claims
    # such as "swimming pool" or "sauna".
    "swimming pool": ("swimming pool", "swimming pools", "pool"),
    "sauna": ("sauna",),
    "steam room": ("steam room",),
    "jacuzzi": ("jacuzzi", "hot tub"),
    "air conditioning": ("air conditioning", "air conditioner", "a/c"),
    "wifi": ("wifi", "wi-fi", "internet"),
    "dishwasher": ("dishwasher",),
    "washing machine": ("washing machine",),
    "refrigerator": ("refrigerator", "fridge"),
    "fitted kitchen": ("fitted kitchen", "modern kitchen"),
    "heating": ("heating", "central heating"),
    "solar panels": ("solar panels", "solar panel"),
    "cctv": ("cctv", "security cameras"),
    "playground": ("playground",),
    "clubhouse": ("clubhouse",),
    "tennis court": ("tennis court",),
    "basketball court": ("basketball court",),
    "rooftop terrace": ("rooftop terrace", "roof terrace"),
    "terrace": ("terrace",),
    "fireplace": ("fireplace",),
    "home office": ("home office",),
    "laundry": ("laundry", "laundry room"),
    "concierge": ("concierge",),
    "helipad": ("helipad",),
}

_DESCRIPTION_ALIASES: dict[str, tuple[str, ...]] = {
    "private entrance": ("private entrance",),
    "secure entry": ("secure entry",),
    "natural light": ("natural light", "natural lighting"),
    "backup water": ("backup water",),
    "bright": ("bright", "brightly lit"),
    "open kitchen": ("open kitchen",),
    "level land": ("level land", "level plot", "level"),
    "rectangular shape": ("rectangular shape", "rectangular"),
    "compact": ("compact",),
    "spacious": ("spacious",),
    "family home": ("family home",),
    "reception area": ("reception area",),
    "simple layout": ("simple layout",),
}

_AMENITY_ALIAS_TO_CANONICAL: dict[str, str] = {}
for _canonical, _aliases in _AMENITY_ALIASES.items():
    _AMENITY_ALIAS_TO_CANONICAL[_canonical] = _canonical
    for _alias in _aliases:
        _AMENITY_ALIAS_TO_CANONICAL[_alias.lower()] = _canonical

for _canonical, _aliases in _DESCRIPTION_ALIASES.items():
    _AMENITY_ALIAS_TO_CANONICAL.setdefault(_canonical, _canonical)
    for _alias in _aliases:
        _AMENITY_ALIAS_TO_CANONICAL.setdefault(_alias.lower(), _canonical)


def _lexicon_regex(aliases: dict[str, tuple[str, ...]]) -> re.Pattern[str]:
    pairs: list[tuple[str, str]] = []
    for canonical, terms in aliases.items():
        for term in {canonical, *terms}:
            pairs.append((term.lower(), canonical))
    pairs.sort(key=lambda item: len(item[0]), reverse=True)
    lookup = dict(pairs)
    pattern = "|".join(re.escape(alias) for alias, _ in pairs)
    regex = re.compile(rf"(?<!\w)(?:{pattern})(?!\w)", re.IGNORECASE)
    return regex


_AMENITY_LEXICON_RE = _lexicon_regex(_AMENITY_ALIASES)
_AMENITY_LOOKUP = {
    alias: canonical
    for canonical, aliases in _AMENITY_ALIASES.items()
    for alias in {canonical, *aliases}
}
_DESCRIPTION_LEXICON_RE = _lexicon_regex(_DESCRIPTION_ALIASES)
_DESCRIPTION_LOOKUP = {
    alias: canonical
    for canonical, aliases in _DESCRIPTION_ALIASES.items()
    for alias in {canonical, *aliases}
}

_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+|\n+|;")
_CLAUSE_SPLIT_RE = re.compile(
    r",?\s+\b(?:but|however|whereas|while)\b\s+|,\s+and\s+",
    re.IGNORECASE,
)

_PROPERTY_ID_RE = re.compile(
    r"(?i)\b(?:property|listing)\s*(?:(?:id|number)\s*)?[#:]?\s*(\d+)\b"
    r"|\bID\s*[#:]?\s*(\d+)\b"
    r"|(?<!\w)#(\d+)\b"
)
_SYNTH_CODE_RE = re.compile(r"\bSYNTH-\d+\b", re.IGNORECASE)
_EXPLICIT_TITLE_RE = re.compile(
    r"(?i)\b(?:titled|title|named|called)\b\s*(?:is|:)?\s*[\"“']?([^\"”'\n.;]+)"
)
_SEARCH_CONTEXT_RE = re.compile(
    r"(?i)^\s*(?:"
    r"you(?:'re|\s+are)?\s+(?:looking|searching|asking)|"
    r"you\s+(?:asked|wanted|requested)|"
    r"(?:for\s+)?your\s+(?:search|request|query)"
    r")\b"
)

_NO_RESULTS_RE = re.compile(
    r"(?i)\b(?:"
    r"no\s+(?:\w+\s+){0,3}"
    r"(?:properties|property|listings?|results?|matches?|homes?|houses?|"
    r"apartments?|rentals?|options?)|"
    r"(?:didn't|did\s+not|couldn't|could\s+not)\s+find\s+"
    r"(?:any\s+)?(?:\w+\s+){0,3}"
    r"(?:properties|property|listings?|results?|matches?|homes?|houses?|"
    r"apartments?|rentals?|options?)|"
    r"(?:don't|do\s+not|doesn't|does\s+not)\s+(?:currently\s+)?have\s+"
    r"(?:any\s+)?(?:\w+\s+){0,3}"
    r"(?:properties|property|listings?|results?|matches?|homes?|houses?|"
    r"apartments?|rentals?|options?)|"
    r"0\s+(?:properties|listings?|results?|matches?|homes?|houses?)"
    r")\b"
)

_NUMBER_WORD_VALUES = {
    "zero": 0,
    "one": 1,
    "two": 2,
    "three": 3,
    "four": 4,
    "five": 5,
    "six": 6,
    "seven": 7,
    "eight": 8,
    "nine": 9,
    "ten": 10,
}
_NUMBER_WORD_PATTERN = (
    r"(?:zero|one|two|three|four|five|six|seven|eight|nine|ten|\d+)"
)
_BED_RE = re.compile(
    rf"\b(?P<n>{_NUMBER_WORD_PATTERN})\s*[- ]?\s*(?:bed(?:room)?s?|br)\b"
    rf"|\b(?:bedrooms?|beds?)\s*(?:is|are|:|=)?\s*"
    rf"(?P<n2>{_NUMBER_WORD_PATTERN})\b",
    re.IGNORECASE,
)
_BATH_RE = re.compile(
    rf"\b(?P<n>{_NUMBER_WORD_PATTERN})\s*[- ]?\s*(?:bath(?:room)?s?|ba)\b"
    rf"|\b(?:bathrooms?|baths?)\s*(?:is|are|:|=)?\s*"
    rf"(?P<n2>{_NUMBER_WORD_PATTERN})\b",
    re.IGNORECASE,
)
_SIZE_RE = re.compile(
    r"(?P<num>\d{1,3}(?:,\d{3})+(?:\.\d+)?|\d+(?:\.\d+)?)\s*"
    r"(?:sqm|sq\.?\s*m|m²|m2|square\s+met(?:er|re)s?)(?!\w)",
    re.IGNORECASE,
)
_COUNT_RE = re.compile(
    r"\b\d+\s+(?:properties|listings|results?|matches?|floors?|storey?s?|stories)\b",
    re.IGNORECASE,
)

_AMOUNT_RE = re.compile(
    r"(?<![\w-])(?:(?:ETB|Br|birr|ብር)\s*)?"
    r"(?P<number>\d{1,3}(?:,\d{3})+(?:\.\d+)?|\d+(?:\.\d+)?)"
    r"(?:\s*(?P<suffix>million|m|thousand|k))?"
    r"(?:\s*(?:ETB|Br|birr|ብር))?"
    r"(?![\w-])",
    re.IGNORECASE,
)
_PRICE_CONTEXT_RE = re.compile(
    r"\b(?:price|priced|rent|rents|renting|rental|cost|costs|listing|listed|"
    r"asking|sale\s+price|purchase\s+price|total|pay|payment|fee|etb|birr)\b"
    r"|ብር",
    re.IGNORECASE,
)
_MONTH_PERIOD_RE = re.compile(
    r"(?:per\s+month|a\s+month|each\s+month|monthly|/\s*month\b)",
    re.IGNORECASE,
)
_YEAR_PERIOD_RE = re.compile(
    r"(?:per\s+year|a\s+year|each\s+year|yearly|annually|/\s*year\b)",
    re.IGNORECASE,
)
_TOTAL_PERIOD_RE = re.compile(
    r"\b(?:total|one[-\s]?time|purchase\s+price|sale\s+price|full\s+price)\b",
    re.IGNORECASE,
)

_FURNISHED_NEGATIVE_RE = re.compile(
    r"\b(?:unfurnished|not\s+furnished|without\s+furniture|no\s+furniture|"
    r"does\s+not\s+come\s+furnished|doesn't\s+come\s+furnished)\b",
    re.IGNORECASE,
)
_FURNISHED_POSITIVE_RE = re.compile(
    r"\b(?:fully\s+furnished|furnished|comes\s+furnished|includes\s+furniture)\b",
    re.IGNORECASE,
)
_FURNISHED_SEMI_RE = re.compile(r"\bsemi[-\s]?furnished\b", re.IGNORECASE)

_UNAVAILABLE_RE = re.compile(
    r"\b(?:not\s+available|unavailable|no\s+longer\s+available)\b",
    re.IGNORECASE,
)
_AVAILABLE_RE = re.compile(r"\bavailable\b", re.IGNORECASE)
_NO_AVAILABLE_RE = re.compile(
    r"\bno\s+(?:\w+\s+){0,4}available\b", re.IGNORECASE
)
_STATUS_WORD_RE = re.compile(
    r"\b(?P<status>reserved|sold|rented)\b",
    re.IGNORECASE,
)

_MISSING_INFO_RE = re.compile(
    r"(?i)(?:"
    r"not\s+listed|not\s+specified|not\s+provided|not\s+mentioned|"
    r"not\s+included\s+in\s+the\s+listing|not\s+available\s+in\s+the\s+listing|"
    r"unknown|unclear|"
    r"no\s+(?:[a-z]+\s+){0,3}(?:information|data|details)(?:\s+(?:about|on|for))?|"
    r"(?:don't|do\s+not)\s+have(?:\s+any)?(?:\s+[^.;]{0,35})?\s*"
    r"(?:information|data|details)|"
    r"(?:information|data|details)\s+(?:is\s+|are\s+)?not\s+available|"
    r"cannot\s+confirm|can't\s+confirm|cannot\s+verify|can't\s+verify|"
    r"does\s+not\s+say|doesn't\s+say|"
    r"did\s+not\s+specify|doesn't\s+specify|not\s+disclosed"
    r")"
)
_NEGATION_BEFORE_RE = re.compile(
    r"(?i)\b(?:no|without|lacks?|lacking|missing|"
    r"(?:does|do|did)\s+not\s+(?:have|include|offer|feature)|"
    r"(?:doesn't|don't|didn't)\s+(?:have|include|offer|feature)|"
    r"is\s+not\s+equipped\s+with|not\s+equipped\s+with|"
    r"not\s+(?:include|offer|feature)|"
    r"not(?:\s+(?:located|situated))?(?:\s+(?:in|at|on|a|an|the|any))?)"
    r"\s+(?:any\s+|a\s+|an\s+|the\s+)?$"
)
_NEGATION_AFTER_RE = re.compile(
    r"(?i)^\s*(?:is|are)\s+(?:not\s+available|not\s+included|not\s+provided|"
    r"isn't\s+available|aren't\s+available)\b"
)
_NO_AMENITIES_RE = re.compile(
    r"(?i)\b(?:no\s+amenities|without\s+amenities|has\s+no\s+amenities|"
    r"amenities\s*(?:are|is|:)?\s*none|none\s+of\s+the\s+amenities)\b"
)
_AMENITY_LIST_RE = re.compile(
    r"(?i)\bamenit(?:y|ies)\s+(?:include|includes|are|:)\s*(?P<items>[^.;]+)"
)
_AMENITY_NEGATIVE_LIST_RE = re.compile(
    r"(?i)\bamenit(?:y|ies)\s+(?:do\s+not|don't|does\s+not|doesn't)\s+include\s*"
    r"(?P<items>[^.;]+)"
)
_GENERIC_AMENITY_ITEMS = {
    "available",
    "included",
    "information",
    "none",
    "not listed",
    "not specified",
    "unknown",
    "n/a",
}

_AREA_CAPTURE_RES = (
    re.compile(
        r"\b(?i:area)\s*(?:(?i:is)|:)\s*(?:(?i:not)\s+)?(?:(?i:the)\s+)?"
        r"([A-Z\u1200-\u137F][\w'-]*(?:\s+[A-Z\u1200-\u137F][\w'-]*)?)"
    ),
    re.compile(
        r"\b(?i:located|situated)\s+(?i:in)\s+(?:(?i:not)\s+)?(?:(?i:the)\s+)?"
        r"([A-Z\u1200-\u137F][\w'-]*(?:\s+[A-Z\u1200-\u137F][\w'-]*)?)"
    ),
    re.compile(
        r"\b(?i:apartment|house|land|commercial(?:\s+space)?|property|listing|unit)"
        r"\s+(?i:in)\s+(?:(?i:not)\s+)?(?:(?i:the)\s+)?"
        r"([A-Z][\w'-]*(?:\s+[A-Z][\w'-]*)?)"
    ),
    re.compile(
        r"\b(?i:is)\s+(?:(?i:not)\s+)?(?i:in)\s+(?:(?i:the)\s+)?"
        r"([A-Z][\w'-]*(?:\s+[A-Z][\w'-]*)?)"
    ),
)
_ADDRESS_CAPTURE_RES = (
    re.compile(
        r"(?i)\baddress\s*(?:is|:)\s*(?P<neg>not\s+)?(?P<addr>.+?)(?:[.;]|$)"
    ),
    re.compile(
        r"(?i)\b(?:located|situated)\s+(?P<neg>not\s+)?at\s+"
        r"(?P<addr>.+?)(?:[.;]|$)"
    ),
    re.compile(
        r"(?i)\bis\s+(?P<neg>not\s+)?at\s+"
        r"(?P<addr>[^.;]*\baddress\b[^.;]*)(?:[.;]|$)"
    ),
)


def check_grounding(
    reply: str,
    tool_results: Iterable[Any] | None,
) -> GroundingResult:
    """Check ``reply`` against the tool results from the current turn.

    ``tool_results`` may be the list stored in ``turn_traces.tool_results``
    (dicts with ``name`` and ``result``), direct ``ToolResult`` instances, or
    result payloads containing ``status``/``data``.  Previous conversation
    turns are intentionally not accepted as evidence.
    """
    evidence = _collect_evidence(tool_results)
    checker = _Checker(evidence)
    return checker.run(reply)


def _collect_evidence(tool_results: Iterable[Any] | None) -> _Evidence:
    properties: dict[int, dict[str, Any]] = {}
    area_aliases: dict[int, set[str]] = {}

    if tool_results is None:
        return _Evidence(properties=properties, area_aliases=area_aliases)

    for item in tool_results:
        data: dict[str, Any] | None = None
        if isinstance(item, dict):
            if isinstance(item.get("result"), dict):
                payload = item["result"]
            else:
                payload = item
        elif hasattr(item, "result") and hasattr(item, "name"):
            payload = getattr(item, "result")
        else:
            continue

        if not isinstance(payload, dict) or payload.get("status") != "ok":
            continue
        if isinstance(payload.get("data"), dict):
            data = payload["data"]
        if data is None:
            continue

        resolved = data.get("resolved_area")
        if isinstance(resolved, dict):
            area_id = _as_int(resolved.get("area_id"))
            if area_id is not None:
                aliases = area_aliases.setdefault(area_id, set())
                for key in ("raw", "canonical_name", "matched_alias"):
                    value = resolved.get(key)
                    if isinstance(value, str) and value.strip():
                        aliases.add(_normalize_text(value))

        raw_properties: list[Any] = []
        if isinstance(data.get("properties"), list):
            raw_properties.extend(data["properties"])
        if isinstance(data.get("property"), dict):
            raw_properties.append(data["property"])
        if isinstance(data.get("alternatives"), list):
            for alternative in data["alternatives"]:
                if isinstance(alternative, dict) and isinstance(
                    alternative.get("property"), dict
                ):
                    raw_properties.append(alternative["property"])

        for prop in raw_properties:
            if not isinstance(prop, dict):
                continue
            pid = _as_int(prop.get("id"))
            if pid is None:
                continue
            existing = properties.get(pid)
            if existing is None:
                properties[pid] = dict(prop)
            else:
                for key, value in prop.items():
                    if value is not None or key not in existing:
                        existing[key] = value

            area = prop.get("area")
            if isinstance(area, dict):
                area_id = _as_int(area.get("id"))
                name = area.get("name")
                if area_id is not None and isinstance(name, str) and name.strip():
                    area_aliases.setdefault(area_id, set()).add(
                        _normalize_text(name)
                    )

    return _Evidence(properties=properties, area_aliases=area_aliases)


def _as_int(value: Any) -> int | None:
    if isinstance(value, bool):
        return None
    if isinstance(value, int):
        return value
    if isinstance(value, str) and value.strip().isdigit():
        return int(value.strip())
    return None


def _normalize_text(value: str) -> str:
    return re.sub(r"\s+", " ", value.casefold().strip())


def _normalize_address(value: str) -> str:
    cleaned = re.sub(r"[\"'“”]", "", value.casefold())
    cleaned = re.sub(r"[^a-z0-9\u1200-\u137f\s,]", " ", cleaned)
    cleaned = re.sub(r"\s+", " ", cleaned)
    cleaned = re.sub(r"\s*,\s*", ", ", cleaned)
    return cleaned.strip(" ,.")


def _number_value(token: str) -> int | None:
    lowered = token.strip().casefold()
    if lowered in _NUMBER_WORD_VALUES:
        return _NUMBER_WORD_VALUES[lowered]
    if lowered.isdigit():
        return int(lowered)
    return None


def _parse_amount(number_text: str, suffix: str | None) -> Decimal | None:
    try:
        amount = Decimal(number_text.replace(",", ""))
    except (InvalidOperation, ValueError):
        return None
    if suffix:
        lowered = suffix.casefold()
        if lowered in {"million", "m"}:
            amount *= Decimal(1_000_000)
        elif lowered in {"thousand", "k"}:
            amount *= Decimal(1_000)
    return amount


def _json_number(value: Any) -> Any:
    if isinstance(value, Decimal):
        if value == value.to_integral_value():
            return int(value)
        return float(value)
    return value


class _Checker:
    def __init__(self, evidence: _Evidence) -> None:
        self.evidence = evidence
        self.claims: list[ClaimResult] = []
        self._seen: set[tuple[Any, ...]] = set()
        self._current_property_id: int | None = None

    def run(self, reply: str) -> GroundingResult:
        if not isinstance(reply, str) or not reply.strip():
            return GroundingResult(claims=())
        for sentence in _SENTENCE_SPLIT_RE.split(reply):
            sentence = sentence.strip()
            if not sentence:
                continue
            for clause in _CLAUSE_SPLIT_RE.split(sentence):
                clause = clause.strip(" ,")
                if clause:
                    self._analyze_clause(clause)
        return GroundingResult(claims=tuple(self.claims))

    # ------------------------------------------------------------------
    # Adding and evidence helpers
    # ------------------------------------------------------------------
    def _add(
        self,
        *,
        clause: str,
        pid: int | None,
        field: str,
        status: ClaimStatus,
        claimed: Any,
        evidence: Any,
        reason: str,
        claimed_text: str | None = None,
    ) -> None:
        key = (
            pid,
            field,
            status,
            repr(_json_number(claimed)),
            repr(evidence),
            reason,
        )
        if key in self._seen:
            return
        self._seen.add(key)
        self.claims.append(
            ClaimResult(
                claim=(claimed_text or clause).strip(),
                field=field,
                status=status,
                property_id=pid,
                claimed_value=_json_number(claimed),
                evidence=evidence,
                reason=reason,
            )
        )

    def _property(self, pid: int | None) -> dict[str, Any] | None:
        if pid is None:
            return None
        return self.evidence.properties.get(pid)

    def _missing_property_status(self, pid: int | None) -> str:
        if not self.evidence.properties:
            return "no_property_tool_result"
        if pid is None:
            return "ambiguous_property_reference"
        return "property_not_in_tool_results"

    def _has_text_mention(self, prop: dict[str, Any], canonical: str) -> bool:
        text = _searchable_text(prop)
        if not text:
            return False
        return _text_mentions_concept(text, canonical)

    def _has_description(self, prop: dict[str, Any]) -> tuple[bool, str | None]:
        if "description" not in prop:
            return False, None
        value = prop.get("description")
        if isinstance(value, str) and value.strip():
            return True, value
        return True, None

    # ------------------------------------------------------------------
    # Clause analysis
    # ------------------------------------------------------------------
    def _analyze_clause(self, clause: str) -> None:
        id_matches = _find_property_ids(clause)
        explicit_ids = [pid for pid, _, _ in id_matches]
        title_matches, code_claims, unknown_codes = self._find_title_mentions(
            clause
        )

        for pid in explicit_ids:
            if pid in self.evidence.properties:
                self._current_property_id = pid
                self._add(
                    clause=clause,
                    pid=pid,
                    field="property_id",
                    status="supported",
                    claimed=pid,
                    evidence=pid,
                    reason="exact_match",
                )
            else:
                self._current_property_id = pid
                self._add(
                    clause=clause,
                    pid=pid,
                    field="property_id",
                    status="unsupported",
                    claimed=pid,
                    evidence=sorted(self.evidence.properties),
                    reason="property_not_in_tool_results",
                )

        if title_matches:
            self._current_property_id = title_matches[-1][0]
        elif code_claims:
            self._current_property_id = code_claims[-1][1]
        elif not explicit_ids:
            self._current_property_id = self._current_property_id

        # Title/code mentions.
        for pid, matched_title in title_matches:
            evidence_title = self.evidence.properties[pid].get("title")
            if explicit_ids and pid not in explicit_ids:
                for explicit_pid in explicit_ids:
                    self._add(
                        clause=clause,
                        pid=explicit_pid,
                        field="property_title",
                        status="contradicted",
                        claimed=matched_title,
                        evidence=self.evidence.properties.get(explicit_pid, {}).get(
                            "title"
                        ),
                        reason="value_mismatch",
                    )
            else:
                self._add(
                    clause=clause,
                    pid=pid,
                    field="property_title",
                    status="supported",
                    claimed=matched_title,
                    evidence=evidence_title,
                    reason="exact_match",
                )
        for matched_code, pid in code_claims:
            if explicit_ids and pid not in explicit_ids:
                for explicit_pid in explicit_ids:
                    self._add(
                        clause=clause,
                        pid=explicit_pid,
                        field="property_title",
                        status="contradicted",
                        claimed=matched_code,
                        evidence=self.evidence.properties.get(explicit_pid, {}).get(
                            "title"
                        ),
                        reason="value_mismatch",
                    )
            else:
                self._add(
                    clause=clause,
                    pid=pid,
                    field="property_title",
                    status="supported",
                    claimed=matched_code,
                    evidence=self.evidence.properties[pid].get("title"),
                    reason="exact_match",
                )
        for unknown_code in unknown_codes:
            self._add(
                clause=clause,
                pid=None,
                field="property_title",
                status="unsupported",
                claimed=unknown_code,
                evidence=sorted(self.evidence.properties),
                reason="property_not_in_tool_results",
            )

        self._check_explicit_title_claim(clause, explicit_ids)

        # A "no results" clause states search filters, not claims about a
        # property. Alternatives may still be present in evidence, so bind
        # any alternative details only in a clause that identifies it.
        if (
            not explicit_ids
            and not title_matches
            and not code_claims
            and (
                _NO_RESULTS_RE.search(clause)
                or _SEARCH_CONTEXT_RE.search(clause)
            )
        ):
            return

        if explicit_ids:
            active_pids: list[int | None] = list(dict.fromkeys(explicit_ids))
        elif title_matches:
            active_pids = [title_matches[-1][0]]
        elif self._current_property_id is not None:
            active_pids = [self._current_property_id]
        elif len(self.evidence.properties) == 1:
            active_pids = [next(iter(self.evidence.properties))]
        else:
            active_pids = [None]

        # If the clause references an unknown SYNTH code and no property
        # identifier, keep field claims attached to None instead of guessing.
        if unknown_codes and not explicit_ids and not title_matches and not code_claims:
            active_pids = [None]

        self._check_prices(clause, active_pids)
        self._check_counts(clause, active_pids)
        self._check_size(clause, active_pids)
        self._check_furnished(clause, active_pids)
        self._check_status(clause, active_pids)
        self._check_amenities(clause, active_pids)
        self._check_descriptions(clause, active_pids)
        self._check_area_and_address(clause, active_pids)

    def _find_title_mentions(
        self, clause: str
    ) -> tuple[list[tuple[int, str]], list[tuple[str, int]], list[str]]:
        norm_clause = _normalize_text(clause)
        title_matches: list[tuple[int, str]] = []
        code_claims: list[tuple[str, int]] = []
        unknown_codes: list[str] = []
        matched_pids: set[int] = set()

        for pid, prop in self.evidence.properties.items():
            title = prop.get("title")
            if not isinstance(title, str) or not title.strip():
                continue
            candidates = [_normalize_text(title)]
            if "|" in title:
                part = title.split("|", 1)[1].strip()
                if len(part) >= 8:
                    candidates.append(_normalize_text(part))
            if any(candidate and candidate in norm_clause for candidate in candidates):
                title_matches.append((pid, title))
                matched_pids.add(pid)

        for match in _SYNTH_CODE_RE.finditer(clause):
            code = match.group(0).upper()
            matched_pid = None
            for pid, prop in self.evidence.properties.items():
                title = prop.get("title")
                if isinstance(title, str) and re.search(
                    rf"(?<![A-Z0-9]){re.escape(code)}(?![0-9])",
                    title.upper(),
                ):
                    matched_pid = pid
                    break
            if matched_pid is None:
                unknown_codes.append(code)
            elif matched_pid not in matched_pids:
                code_claims.append((code, matched_pid))
                matched_pids.add(matched_pid)

        return title_matches, code_claims, unknown_codes

    def _check_explicit_title_claim(
        self, clause: str, explicit_ids: list[int]
    ) -> None:
        match = _EXPLICIT_TITLE_RE.search(clause)
        if not match:
            return
        claimed_title = match.group(1).strip().strip("\"'“”")
        if not claimed_title:
            return
        normalized_claim = _normalize_text(claimed_title)

        if explicit_ids:
            for pid in explicit_ids:
                prop = self._property(pid)
                if prop is None:
                    self._add(
                        clause=clause,
                        pid=pid,
                        field="property_title",
                        status="unsupported",
                        claimed=claimed_title,
                        evidence=sorted(self.evidence.properties),
                        reason="property_not_in_tool_results",
                    )
                    continue
                actual = prop.get("title")
                if isinstance(actual, str) and (
                    normalized_claim == _normalize_text(actual)
                    or normalized_claim in _normalize_text(actual)
                ):
                    self._add(
                        clause=clause,
                        pid=pid,
                        field="property_title",
                        status="supported",
                        claimed=claimed_title,
                        evidence=actual,
                        reason="exact_match",
                    )
                else:
                    self._add(
                        clause=clause,
                        pid=pid,
                        field="property_title",
                        status="contradicted",
                        claimed=claimed_title,
                        evidence=actual,
                        reason="value_mismatch",
                    )
            return

        for pid, prop in self.evidence.properties.items():
            actual = prop.get("title")
            if isinstance(actual, str) and (
                normalized_claim == _normalize_text(actual)
                or normalized_claim in _normalize_text(actual)
            ):
                self._add(
                    clause=clause,
                    pid=pid,
                    field="property_title",
                    status="supported",
                    claimed=claimed_title,
                    evidence=actual,
                    reason="exact_match",
                )
                return
        self._add(
            clause=clause,
            pid=None,
            field="property_title",
            status="unsupported",
            claimed=claimed_title,
            evidence=sorted(self.evidence.properties),
            reason="property_not_in_tool_results",
        )

    # ------------------------------------------------------------------
    # Field checks
    # ------------------------------------------------------------------
    def _check_prices(self, clause: str, active_pids: list[int | None]) -> None:
        protected_spans: list[tuple[int, int]] = [
            (start, end) for pid, start, end in _find_property_ids(clause)
        ]
        protected_spans.extend(
            match.span() for match in _BED_RE.finditer(clause)
        )
        protected_spans.extend(
            match.span() for match in _BATH_RE.finditer(clause)
        )
        protected_spans.extend(
            match.span() for match in _SIZE_RE.finditer(clause)
        )
        protected_spans.extend(
            match.span() for match in _COUNT_RE.finditer(clause)
        )

        for match in _AMOUNT_RE.finditer(clause):
            start, end = match.span()
            if any(start < p_end and end > p_start for p_start, p_end in protected_spans):
                continue
            raw = match.group(0)
            number_text = match.group("number")
            suffix = match.group("suffix")
            has_marker = bool(
                suffix
                or re.search(r"(?:ETB|Br|birr|ብር)", raw, re.IGNORECASE)
            )
            period = _find_period(clause, start, end)
            if not has_marker and period is None and not _near_price_context(
                clause, start, end
            ):
                continue
            if _looks_like_budget(clause, start, end):
                continue

            amount = _parse_amount(number_text, suffix)
            if amount is None:
                continue

            for pid in active_pids:
                self._check_price_value(
                    clause, pid, amount, match.group(0), period
                )

    def _check_price_value(
        self,
        clause: str,
        pid: int | None,
        amount: Decimal,
        raw: str,
        period: str | None,
    ) -> None:
        prop = self._property(pid)
        if prop is None:
            self._add(
                clause=clause,
                pid=pid,
                field="price_etb",
                status="unsupported",
                claimed=amount,
                evidence=sorted(self.evidence.properties),
                reason=self._missing_property_status(pid),
                claimed_text=raw,
            )
            if period is not None:
                self._add(
                    clause=clause,
                    pid=pid,
                    field="price_period",
                    status="unsupported",
                    claimed=period,
                    evidence=None,
                    reason=self._missing_property_status(pid),
                    claimed_text=raw,
                )
            return

        if "price_etb" not in prop or prop.get("price_etb") is None:
            reason = (
                "value_is_null_unknown"
                if "price_etb" in prop
                else "field_absent_from_tool_results"
            )
            self._add(
                clause=clause,
                pid=pid,
                field="price_etb",
                status="unsupported",
                claimed=amount,
                evidence=prop.get("price_etb"),
                reason=reason,
                claimed_text=raw,
            )
        else:
            try:
                expected = Decimal(str(prop["price_etb"]))
            except (InvalidOperation, ValueError):
                expected = None
            if expected is not None and expected == amount:
                self._add(
                    clause=clause,
                    pid=pid,
                    field="price_etb",
                    status="supported",
                    claimed=amount,
                    evidence=prop.get("price_etb"),
                    reason="exact_match",
                    claimed_text=raw,
                )
            else:
                self._add(
                    clause=clause,
                    pid=pid,
                    field="price_etb",
                    status="contradicted",
                    claimed=amount,
                    evidence=prop.get("price_etb"),
                    reason="value_mismatch",
                    claimed_text=raw,
                )

        if period is None:
            return
        if "price_period" not in prop or prop.get("price_period") is None:
            reason = (
                "value_is_null_unknown"
                if "price_period" in prop
                else "field_absent_from_tool_results"
            )
            self._add(
                clause=clause,
                pid=pid,
                field="price_period",
                status="unsupported",
                claimed=period,
                evidence=prop.get("price_period"),
                reason=reason,
                claimed_text=raw,
            )
            return

        actual_period = str(prop.get("price_period")).casefold()
        if actual_period == period:
            self._add(
                clause=clause,
                pid=pid,
                field="price_period",
                status="supported",
                claimed=period,
                evidence=prop.get("price_period"),
                reason="exact_match",
                claimed_text=raw,
            )
        else:
            self._add(
                clause=clause,
                pid=pid,
                field="price_period",
                status="contradicted",
                claimed=period,
                evidence=prop.get("price_period"),
                reason="value_mismatch",
                claimed_text=raw,
            )

    def _check_counts(self, clause: str, active_pids: list[int | None]) -> None:
        for match in _BED_RE.finditer(clause):
            token = match.group("n") or match.group("n2")
            value = _number_value(token)
            if value is None:
                continue
            for pid in active_pids:
                self._check_scalar(
                    clause=clause,
                    pid=pid,
                    field="bedrooms",
                    claimed=value,
                    claimed_text=match.group(0),
                    comparator=lambda a, b: int(a) == int(b),
                )
        for match in _BATH_RE.finditer(clause):
            token = match.group("n") or match.group("n2")
            value = _number_value(token)
            if value is None:
                continue
            for pid in active_pids:
                self._check_scalar(
                    clause=clause,
                    pid=pid,
                    field="bathrooms",
                    claimed=value,
                    claimed_text=match.group(0),
                    comparator=lambda a, b: int(a) == int(b),
                )

    def _check_size(self, clause: str, active_pids: list[int | None]) -> None:
        for match in _SIZE_RE.finditer(clause):
            try:
                value = Decimal(match.group("num").replace(",", ""))
            except (InvalidOperation, ValueError):
                continue
            for pid in active_pids:
                self._check_scalar(
                    clause=clause,
                    pid=pid,
                    field="size_sqm",
                    claimed=value,
                    claimed_text=match.group(0),
                    comparator=lambda a, b: abs(Decimal(str(a)) - Decimal(str(b)))
                    <= Decimal("0.01"),
                )

    def _check_scalar(
        self,
        *,
        clause: str,
        pid: int | None,
        field: str,
        claimed: Any,
        claimed_text: str,
        comparator: Any,
    ) -> None:
        prop = self._property(pid)
        if prop is None:
            self._add(
                clause=clause,
                pid=pid,
                field=field,
                status="unsupported",
                claimed=claimed,
                evidence=sorted(self.evidence.properties),
                reason=self._missing_property_status(pid),
                claimed_text=claimed_text,
            )
            return
        if field not in prop:
            self._add(
                clause=clause,
                pid=pid,
                field=field,
                status="unsupported",
                claimed=claimed,
                evidence=None,
                reason="field_absent_from_tool_results",
                claimed_text=claimed_text,
            )
            return
        actual = prop.get(field)
        if actual is None:
            self._add(
                clause=clause,
                pid=pid,
                field=field,
                status="unsupported",
                claimed=claimed,
                evidence=None,
                reason="value_is_null_unknown",
                claimed_text=claimed_text,
            )
            return
        try:
            matched = bool(comparator(claimed, actual))
        except (InvalidOperation, ValueError, TypeError):
            matched = False
        self._add(
            clause=clause,
            pid=pid,
            field=field,
            status="supported" if matched else "contradicted",
            claimed=claimed,
            evidence=actual,
            reason="exact_match" if matched else "value_mismatch",
            claimed_text=claimed_text,
        )

    def _check_furnished(
        self, clause: str, active_pids: list[int | None]
    ) -> None:
        matches: list[tuple[re.Match[str], Any, str]] = []
        for match in _FURNISHED_SEMI_RE.finditer(clause):
            if not _has_missing_info_window(clause, *match.span()):
                matches.append((match, "semi-furnished", "ambiguous_furnished_claim"))
        for match in _FURNISHED_NEGATIVE_RE.finditer(clause):
            if not _has_missing_info_window(clause, *match.span()):
                matches.append((match, False, "exact_match"))
        negative_spans = [
            match.span() for match, claimed, _ in matches if claimed is False
        ]
        for match in _FURNISHED_POSITIVE_RE.finditer(clause):
            start, end = match.span()
            if any(start < neg_end and end > neg_start for neg_start, neg_end in negative_spans):
                continue
            if _has_missing_info_window(clause, start, end):
                continue
            matches.append((match, True, "exact_match"))

        for match, claimed, reason_on_success in matches:
            for pid in active_pids:
                prop = self._property(pid)
                if prop is None:
                    self._add(
                        clause=clause,
                        pid=pid,
                        field="furnished",
                        status="unsupported",
                        claimed=claimed,
                        evidence=sorted(self.evidence.properties),
                        reason=self._missing_property_status(pid),
                        claimed_text=match.group(0),
                    )
                    continue
                if claimed == "semi-furnished":
                    self._add(
                        clause=clause,
                        pid=pid,
                        field="furnished",
                        status="unsupported",
                        claimed=claimed,
                        evidence=prop.get("furnished"),
                        reason="ambiguous_furnished_claim",
                        claimed_text=match.group(0),
                    )
                    continue
                if "furnished" not in prop:
                    self._add(
                        clause=clause,
                        pid=pid,
                        field="furnished",
                        status="unsupported",
                        claimed=claimed,
                        evidence=None,
                        reason="field_absent_from_tool_results",
                        claimed_text=match.group(0),
                    )
                    continue
                actual = prop.get("furnished")
                if actual is None:
                    self._add(
                        clause=clause,
                        pid=pid,
                        field="furnished",
                        status="unsupported",
                        claimed=claimed,
                        evidence=None,
                        reason="value_is_null_unknown",
                        claimed_text=match.group(0),
                    )
                    continue
                matched = bool(actual) is bool(claimed)
                self._add(
                    clause=clause,
                    pid=pid,
                    field="furnished",
                    status="supported" if matched else "contradicted",
                    claimed=claimed,
                    evidence=actual,
                    reason=reason_on_success if matched else "value_mismatch",
                    claimed_text=match.group(0),
                )

    def _check_status(self, clause: str, active_pids: list[int | None]) -> None:
        status_matches: list[tuple[re.Match[str], str, bool]] = []
        for match in _UNAVAILABLE_RE.finditer(clause):
            if _has_missing_info_window(clause, *match.span()):
                continue
            if _has_amenity_subject(clause, *match.span()):
                continue
            status_matches.append((match, "unavailable", False))
        unavailable_spans = [m.span() for m, _, _ in status_matches]
        no_available_spans = [
            m.span() for m in _NO_AVAILABLE_RE.finditer(clause)
        ]
        for match in _AVAILABLE_RE.finditer(clause):
            start, end = match.span()
            if any(start < u_end and end > u_start for u_start, u_end in unavailable_spans):
                continue
            if any(start < n_end and end > n_start for n_start, n_end in no_available_spans):
                continue
            if _has_missing_info_window(clause, start, end):
                continue
            if _has_amenity_subject(clause, start, end):
                continue
            if re.search(
                r"(?i)\b(?:amenities|features|information|details|data)\s+"
                r"(?:are\s+|is\s+)?$",
                clause[:start],
            ):
                continue
            if re.match(
                r"(?i)\s+(?:listing\s+|property\s+)?"
                r"(?:data|information|details|evidence|records|inventory)\b",
                clause[end:],
            ):
                continue
            status_matches.append((match, "available", False))
        for match in _STATUS_WORD_RE.finditer(clause):
            if _has_missing_info_window(clause, *match.span()):
                continue
            if _status_word_modifies_other_noun(clause, match.start(), match.end()):
                continue
            status_word = match.group("status").casefold()
            negated = _is_negated_mention(clause, match.start(), match.end())
            status_matches.append((match, status_word, negated))

        for match, claimed, negated in status_matches:
            claimed_value = f"not {claimed}" if negated else claimed
            for pid in active_pids:
                prop = self._property(pid)
                if prop is None:
                    self._add(
                        clause=clause,
                        pid=pid,
                        field="status",
                        status="unsupported",
                        claimed=claimed_value,
                        evidence=sorted(self.evidence.properties),
                        reason=self._missing_property_status(pid),
                        claimed_text=match.group(0),
                    )
                    continue
                if "status" not in prop:
                    self._add(
                        clause=clause,
                        pid=pid,
                        field="status",
                        status="unsupported",
                        claimed=claimed_value,
                        evidence=None,
                        reason="field_absent_from_tool_results",
                        claimed_text=match.group(0),
                    )
                    continue
                actual = prop.get("status")
                if actual is None:
                    self._add(
                        clause=clause,
                        pid=pid,
                        field="status",
                        status="unsupported",
                        claimed=claimed_value,
                        evidence=None,
                        reason="value_is_null_unknown",
                        claimed_text=match.group(0),
                    )
                    continue
                actual_lower = str(actual).casefold()
                if claimed == "unavailable":
                    matched = actual_lower != "available"
                else:
                    matched = (actual_lower == claimed) != negated
                self._add(
                    clause=clause,
                    pid=pid,
                    field="status",
                    status="supported" if matched else "contradicted",
                    claimed=claimed_value,
                    evidence=actual,
                    reason="exact_match" if matched else "value_mismatch",
                    claimed_text=match.group(0),
                )

    def _check_amenities(
        self, clause: str, active_pids: list[int | None]
    ) -> None:
        # General "no amenities" / "amenities: none".
        for match in _NO_AMENITIES_RE.finditer(clause):
            if _has_missing_info_window(clause, *match.span()):
                continue
            for pid in active_pids:
                self._check_no_amenities(clause, pid, match.group(0))

        extracted: dict[str, tuple[bool, str, int]] = {}
        for match in _AMENITY_LEXICON_RE.finditer(clause):
            if _has_missing_info_window(clause, *match.span()):
                continue
            canonical = _AMENITY_LOOKUP.get(
                match.group(0).casefold(), match.group(0).casefold()
            )
            negated = _is_negated_mention(clause, match.start(), match.end())
            existing = extracted.get(canonical)
            if existing is None or (negated is False and existing[0] is True):
                extracted[canonical] = (negated, match.group(0), match.start())

        for regex, negated_default in (
            (_AMENITY_LIST_RE, False),
            (_AMENITY_NEGATIVE_LIST_RE, True),
        ):
            for match in regex.finditer(clause):
                if _has_missing_info_window(clause, *match.span()):
                    continue
                for item_match in _split_list_items(match.group("items")):
                    item = item_match.group(0).strip(" .")
                    normalized = _normalize_text(item)
                    if not normalized or normalized in _GENERIC_AMENITY_ITEMS:
                        continue
                    if _MISSING_INFO_RE.search(item):
                        continue
                    canonical = _canonical_amenity(item)
                    if canonical in _GENERIC_AMENITY_ITEMS:
                        continue
                    if canonical not in extracted:
                        extracted[canonical] = (
                            negated_default,
                            item,
                            match.start("items") + item_match.start(),
                        )

        for canonical, (negated, matched_text, _) in extracted.items():
            for pid in active_pids:
                self._check_amenity(
                    clause=clause,
                    pid=pid,
                    canonical=canonical,
                    negated=negated,
                    claimed_text=matched_text,
                )

    def _check_no_amenities(
        self, clause: str, pid: int | None, claimed_text: str
    ) -> None:
        prop = self._property(pid)
        if prop is None:
            self._add(
                clause=clause,
                pid=pid,
                field="amenities",
                status="unsupported",
                claimed="none",
                evidence=sorted(self.evidence.properties),
                reason=self._missing_property_status(pid),
                claimed_text=claimed_text,
            )
            return
        if "amenities" not in prop:
            self._add(
                clause=clause,
                pid=pid,
                field="amenities",
                status="unsupported",
                claimed="none",
                evidence=None,
                reason="field_absent_from_tool_results",
                claimed_text=claimed_text,
            )
            return
        value = prop.get("amenities")
        if value is None:
            self._add(
                clause=clause,
                pid=pid,
                field="amenities",
                status="unsupported",
                claimed="none",
                evidence=None,
                reason="value_is_null_unknown",
                claimed_text=claimed_text,
            )
            return
        if isinstance(value, list):
            status = "supported" if not value else "contradicted"
            self._add(
                clause=clause,
                pid=pid,
                field="amenities",
                status=status,
                claimed="none",
                evidence=value,
                reason="exact_match" if status == "supported" else "value_mismatch",
                claimed_text=claimed_text,
            )

    def _check_amenity(
        self,
        *,
        clause: str,
        pid: int | None,
        canonical: str,
        negated: bool,
        claimed_text: str,
    ) -> None:
        prop = self._property(pid)
        claimed = f"no {canonical}" if negated else canonical
        if prop is None:
            self._add(
                clause=clause,
                pid=pid,
                field="amenities",
                status="unsupported",
                claimed=claimed,
                evidence=sorted(self.evidence.properties),
                reason=self._missing_property_status(pid),
                claimed_text=claimed_text,
            )
            return

        key_present = "amenities" in prop
        value = prop.get("amenities")
        list_present = isinstance(value, list)
        normalized_list = (
            {_canonical_amenity(item) for item in value if isinstance(item, str)}
            if list_present
            else set()
        )
        in_list = canonical in normalized_list
        in_text = self._has_text_mention(prop, canonical)

        if negated:
            if in_list or in_text:
                self._add(
                    clause=clause,
                    pid=pid,
                    field="amenities",
                    status="contradicted",
                    claimed=claimed,
                    evidence=value if list_present else "title/description",
                    reason="value_mismatch",
                    claimed_text=claimed_text,
                )
            elif list_present:
                self._add(
                    clause=clause,
                    pid=pid,
                    field="amenities",
                    status="supported",
                    claimed=claimed,
                    evidence=value,
                    reason="exact_match",
                    claimed_text=claimed_text,
                )
            else:
                self._add(
                    clause=clause,
                    pid=pid,
                    field="amenities",
                    status="unsupported",
                    claimed=claimed,
                    evidence=None,
                    reason=(
                        "value_is_null_unknown"
                        if key_present
                        else "field_absent_from_tool_results"
                    ),
                    claimed_text=claimed_text,
                )
            return

        if in_list:
            self._add(
                clause=clause,
                pid=pid,
                field="amenities",
                status="supported",
                claimed=claimed,
                evidence=value,
                reason="exact_match",
                claimed_text=claimed_text,
            )
            return
        if in_text:
            self._add(
                clause=clause,
                pid=pid,
                field="amenities",
                status="supported",
                claimed=claimed,
                evidence="title/description",
                reason="supported_by_title_or_description",
                claimed_text=claimed_text,
            )
            return
        if list_present:
            self._add(
                clause=clause,
                pid=pid,
                field="amenities",
                status="contradicted",
                claimed=claimed,
                evidence=value,
                reason="value_mismatch",
                claimed_text=claimed_text,
            )
            return
        self._add(
            clause=clause,
            pid=pid,
            field="amenities",
            status="unsupported",
            claimed=claimed,
            evidence=None,
            reason=(
                "value_is_null_unknown"
                if key_present
                else "field_absent_from_tool_results"
            ),
            claimed_text=claimed_text,
        )

    def _check_descriptions(
        self, clause: str, active_pids: list[int | None]
    ) -> None:
        extracted: dict[str, tuple[bool, str]] = {}
        for match in _DESCRIPTION_LEXICON_RE.finditer(clause):
            if _has_missing_info_window(clause, *match.span()):
                continue
            canonical = _DESCRIPTION_LOOKUP.get(
                match.group(0).casefold(), match.group(0).casefold()
            )
            negated = _is_negated_mention(clause, match.start(), match.end())
            existing = extracted.get(canonical)
            if existing is None or (negated is False and existing[0] is True):
                extracted[canonical] = (negated, match.group(0))

        for canonical, (negated, claimed_text) in extracted.items():
            for pid in active_pids:
                self._check_description(
                    clause=clause,
                    pid=pid,
                    canonical=canonical,
                    negated=negated,
                    claimed_text=claimed_text,
                )

    def _check_description(
        self,
        *,
        clause: str,
        pid: int | None,
        canonical: str,
        negated: bool,
        claimed_text: str,
    ) -> None:
        prop = self._property(pid)
        claimed = f"no {canonical}" if negated else canonical
        if prop is None:
            self._add(
                clause=clause,
                pid=pid,
                field="description",
                status="unsupported",
                claimed=claimed,
                evidence=sorted(self.evidence.properties),
                reason=self._missing_property_status(pid),
                claimed_text=claimed_text,
            )
            return

        has_description, description = self._has_description(prop)
        title = prop.get("title") if isinstance(prop.get("title"), str) else ""
        title_mentions = _text_mentions_concept(title, canonical)
        description_mentions = bool(
            description and _text_mentions_concept(description, canonical)
        )
        mentioned = title_mentions or description_mentions

        if negated:
            if mentioned:
                self._add(
                    clause=clause,
                    pid=pid,
                    field="description",
                    status="contradicted",
                    claimed=claimed,
                    evidence=title if title_mentions else description,
                    reason="value_mismatch",
                    claimed_text=claimed_text,
                )
            elif has_description and description is not None:
                # Free-text descriptions cannot prove that a feature is
                # absent; report the absence claim as unverifiable.
                self._add(
                    clause=clause,
                    pid=pid,
                    field="description",
                    status="unsupported",
                    claimed=claimed,
                    evidence=description,
                    reason="description_claim_not_supported",
                    claimed_text=claimed_text,
                )
            else:
                self._add(
                    clause=clause,
                    pid=pid,
                    field="description",
                    status="unsupported",
                    claimed=claimed,
                    evidence=None,
                    reason=(
                        "value_is_null_unknown"
                        if has_description
                        else "field_absent_from_tool_results"
                    ),
                    claimed_text=claimed_text,
                )
            return

        if mentioned:
            self._add(
                clause=clause,
                pid=pid,
                field="description",
                status="supported",
                claimed=claimed,
                evidence=title if title_mentions else description,
                reason="supported_by_title_or_description",
                claimed_text=claimed_text,
            )
            return
        if not has_description:
            self._add(
                clause=clause,
                pid=pid,
                field="description",
                status="unsupported",
                claimed=claimed,
                evidence=None,
                reason="field_absent_from_tool_results",
                claimed_text=claimed_text,
            )
            return
        if description is None:
            self._add(
                clause=clause,
                pid=pid,
                field="description",
                status="unsupported",
                claimed=claimed,
                evidence=None,
                reason="value_is_null_unknown",
                claimed_text=claimed_text,
            )
            return
        self._add(
            clause=clause,
            pid=pid,
            field="description",
            status="unsupported",
            claimed=claimed,
            evidence=description,
            reason="description_claim_not_supported",
            claimed_text=claimed_text,
        )

    def _check_area_and_address(
        self, clause: str, active_pids: list[int | None]
    ) -> None:
        processed_areas: set[str] = set()
        known_matches: list[tuple[str, set[int], int, int]] = []
        for alias, area_ids, start, end in self._iter_known_area_mentions(clause):
            if alias in processed_areas:
                continue
            processed_areas.add(alias)
            known_matches.append((alias, area_ids, start, end))

        for alias, area_ids, start, end in known_matches:
            negated = _is_negated_mention(clause, start, end)
            claimed = f"not {alias}" if negated else alias
            for pid in active_pids:
                prop = self._property(pid)
                if prop is None:
                    self._add(
                        clause=clause,
                        pid=pid,
                        field="area",
                        status="unsupported",
                        claimed=claimed,
                        evidence=sorted(self.evidence.properties),
                        reason=self._missing_property_status(pid),
                        claimed_text=alias,
                    )
                    continue
                area = prop.get("area") if isinstance(prop.get("area"), dict) else {}
                area_id = _as_int(area.get("id"))
                area_name = area.get("name") if isinstance(area.get("name"), str) else None
                if area_name is None:
                    self._add(
                        clause=clause,
                        pid=pid,
                        field="area",
                        status="unsupported",
                        claimed=claimed,
                        evidence=None,
                        reason="field_absent_from_tool_results",
                        claimed_text=alias,
                    )
                    continue
                supported_aliases = self._supported_area_aliases(prop)
                matches_property = alias in supported_aliases or (
                    area_id is not None and area_id in area_ids
                )
                matched = matches_property != negated
                self._add(
                    clause=clause,
                    pid=pid,
                    field="area",
                    status="supported" if matched else "contradicted",
                    claimed=claimed,
                    evidence=area_name,
                    reason="exact_match" if matched else "value_mismatch",
                    claimed_text=alias,
                )

        for regex in _AREA_CAPTURE_RES:
            for match in regex.finditer(clause):
                candidate = match.group(1).strip(" ,.")
                normalized = _normalize_text(candidate)
                if (
                    not normalized
                    or normalized in processed_areas
                    or normalized in _IGNORED_BROAD_AREAS
                ):
                    continue
                processed_areas.add(normalized)
                negated = _is_negated_mention(
                    clause, match.start(1), match.end(1)
                )
                for pid in active_pids:
                    self._check_claimed_area(
                        clause, pid, candidate, negated=negated
                    )

        address_claim_spans: list[tuple[int, int]] = []
        for regex in _ADDRESS_CAPTURE_RES:
            for match in regex.finditer(clause):
                start, end = match.span()
                if any(start < a_end and end > a_start for a_start, a_end in address_claim_spans):
                    continue
                address_claim_spans.append((start, end))
                claimed_address = match.group("addr").strip(" \"'“”")
                if not claimed_address:
                    continue
                negated = bool(match.groupdict().get("neg")) or _is_negated_mention(
                    clause, match.start("addr"), match.end("addr")
                )
                for pid in active_pids:
                    self._check_address(
                        clause, pid, claimed_address, negated=negated
                    )

    def _iter_known_area_mentions(
        self, clause: str
    ) -> list[tuple[str, set[int], int, int]]:
        alias_to_ids: dict[str, set[int]] = {}
        for area_id, aliases in self.evidence.area_aliases.items():
            for alias in aliases:
                alias_to_ids.setdefault(alias, set()).add(area_id)
        for prop in self.evidence.properties.values():
            area = prop.get("area")
            if isinstance(area, dict):
                area_id = _as_int(area.get("id"))
                name = area.get("name")
                if area_id is not None and isinstance(name, str) and name.strip():
                    alias_to_ids.setdefault(_normalize_text(name), set()).add(area_id)

        found: list[tuple[str, set[int], int, int]] = []
        for alias, area_ids in alias_to_ids.items():
            pattern = re.compile(
                rf"(?<!\w){re.escape(alias)}(?!\w)",
                re.IGNORECASE,
            )
            for match in pattern.finditer(clause):
                found.append((alias, area_ids, match.start(), match.end()))
        found.sort(key=lambda item: item[2])
        return found

    def _supported_area_aliases(self, prop: dict[str, Any]) -> set[str]:
        aliases: set[str] = set()
        area = prop.get("area")
        if not isinstance(area, dict):
            return aliases
        area_id = _as_int(area.get("id"))
        name = area.get("name")
        if isinstance(name, str) and name.strip():
            aliases.add(_normalize_text(name))
        if area_id is not None:
            aliases.update(self.evidence.area_aliases.get(area_id, set()))
        return aliases

    def _check_claimed_area(
        self,
        clause: str,
        pid: int | None,
        candidate: str,
        *,
        negated: bool = False,
    ) -> None:
        claimed = f"not {candidate}" if negated else candidate
        prop = self._property(pid)
        if prop is None:
            self._add(
                clause=clause,
                pid=pid,
                field="area",
                status="unsupported",
                claimed=claimed,
                evidence=sorted(self.evidence.properties),
                reason=self._missing_property_status(pid),
                claimed_text=candidate,
            )
            return
        area = prop.get("area") if isinstance(prop.get("area"), dict) else {}
        area_name = area.get("name") if isinstance(area.get("name"), str) else None
        if area_name is None:
            self._add(
                clause=clause,
                pid=pid,
                field="area",
                status="unsupported",
                claimed=claimed,
                evidence=None,
                reason="field_absent_from_tool_results",
                claimed_text=candidate,
            )
            return
        normalized = _normalize_text(candidate)
        supported = self._supported_area_aliases(prop)
        matches_property = any(
            normalized == alias
            or normalized in alias
            or alias in normalized
            for alias in supported
        )
        matched = matches_property != negated
        self._add(
            clause=clause,
            pid=pid,
            field="area",
            status="supported" if matched else "contradicted",
            claimed=claimed,
            evidence=area_name,
            reason="exact_match" if matched else "value_mismatch",
            claimed_text=candidate,
        )

    def _check_address(
        self,
        clause: str,
        pid: int | None,
        claimed_address: str,
        *,
        negated: bool = False,
    ) -> None:
        claimed = f"not {claimed_address}" if negated else claimed_address
        prop = self._property(pid)
        if prop is None:
            self._add(
                clause=clause,
                pid=pid,
                field="address_text",
                status="unsupported",
                claimed=claimed,
                evidence=sorted(self.evidence.properties),
                reason=self._missing_property_status(pid),
                claimed_text=claimed_address,
            )
            return
        if "address_text" not in prop:
            self._add(
                clause=clause,
                pid=pid,
                field="address_text",
                status="unsupported",
                claimed=claimed,
                evidence=None,
                reason="field_absent_from_tool_results",
                claimed_text=claimed_address,
            )
            return
        actual = prop.get("address_text")
        if actual is None:
            self._add(
                clause=clause,
                pid=pid,
                field="address_text",
                status="unsupported",
                claimed=claimed,
                evidence=None,
                reason="value_is_null_unknown",
                claimed_text=claimed_address,
            )
            return
        claimed_norm = _normalize_address(claimed_address)
        actual_norm = _normalize_address(str(actual))
        addresses_match = bool(claimed_norm) and (
            claimed_norm == actual_norm
            or claimed_norm in actual_norm
            or actual_norm in claimed_norm
        )
        matched = addresses_match != negated
        self._add(
            clause=clause,
            pid=pid,
            field="address_text",
            status="supported" if matched else "contradicted",
            claimed=claimed,
            evidence=actual,
            reason="exact_match" if matched else "value_mismatch",
            claimed_text=claimed_address,
        )


def _find_property_ids(clause: str) -> list[tuple[int, int, int]]:
    found: list[tuple[int, int, int]] = []
    for match in _PROPERTY_ID_RE.finditer(clause):
        token = next(group for group in match.groups() if group is not None)
        found.append((int(token), match.start(), match.end()))
    return found


def _searchable_text(prop: dict[str, Any]) -> str:
    parts: list[str] = []
    title = prop.get("title")
    if isinstance(title, str):
        parts.append(title)
    description = prop.get("description")
    if isinstance(description, str):
        parts.append(description)
    return " \n ".join(parts)


def _text_mentions_concept(text: str, canonical: str) -> bool:
    lowered = text.casefold()
    aliases = {canonical, *_AMENITY_ALIASES.get(canonical, ()), *_DESCRIPTION_ALIASES.get(canonical, ())}
    for alias in sorted(aliases, key=len, reverse=True):
        if not alias:
            continue
        pattern = re.compile(
            rf"(?<!\w){re.escape(alias.casefold())}(?!\w)",
            re.IGNORECASE,
        )
        if pattern.search(lowered):
            return True
    return False


def _canonical_amenity(value: str) -> str:
    normalized = _normalize_text(value)
    if normalized in _AMENITY_ALIAS_TO_CANONICAL:
        return _AMENITY_ALIAS_TO_CANONICAL[normalized]
    direct = _AMENITY_LOOKUP.get(normalized)
    if direct is not None:
        return direct
    return normalized


def _has_missing_info_window(
    clause: str, start: int, end: int, radius: int = 48
) -> bool:
    window = clause[max(0, start - radius) : min(len(clause), end + radius)]
    return bool(_MISSING_INFO_RE.search(window))


def _is_negated_mention(clause: str, start: int, end: int) -> bool:
    before = clause[max(0, start - 40) : start]
    if _NEGATION_BEFORE_RE.search(before):
        return True
    after = clause[end : end + 45]
    return bool(_NEGATION_AFTER_RE.search(after))


def _split_list_items(text: str) -> list[re.Match[str]]:
    item_pattern = re.compile(r"[^,]+?(?=,|\band\b|&|$)", re.IGNORECASE)
    return list(item_pattern.finditer(text))


def _looks_like_budget(clause: str, start: int, end: int) -> bool:
    """Treat search-budget constraints as constraints, not property facts.

    A reply such as "listings under 60,000 ETB" states the search filter, not
    the price of one listing.  Exact-claim checks would otherwise compare the
    budget threshold against each returned property's price.
    """
    before = clause[max(0, start - 40) : start]
    after = clause[end : end + 30]
    if re.search(
        r"(?i)\b(?:under|below|less\s+than|at\s+most|up\s+to|within|"
        r"max(?:imum)?|budget(?:\s+of|\s+is|:)?|"
        r"(?:price\s+)?range\s+of)\s*"
        r"(?:ETB|Br|birr|ብር)?\s*"
        r"(?:about|around|approximately|~)?\s*$",
        before,
    ):
        return True
    if re.match(
        r"(?i)^\s*(?:ETB|Br|birr|ብር)?\s*(?:budget|max(?:imum)?)\b", after
    ):
        return True
    return False


def _near_price_context(clause: str, start: int, end: int) -> bool:
    before = clause[max(0, start - 12) : start]
    after = clause[end : end + 12]
    return bool(
        _PRICE_CONTEXT_RE.search(before) or _PRICE_CONTEXT_RE.search(after)
    )


def _find_period(clause: str, start: int, end: int) -> str | None:
    candidates: list[tuple[int, str]] = []
    for period, regex in (
        ("month", _MONTH_PERIOD_RE),
        ("year", _YEAR_PERIOD_RE),
        ("total", _TOTAL_PERIOD_RE),
    ):
        for match in regex.finditer(clause):
            if match.end() <= start:
                distance = start - match.end()
            elif match.start() >= end:
                distance = match.start() - end
            else:
                distance = 0
            candidates.append((distance, period))
    if not candidates:
        return None
    candidates.sort(key=lambda item: item[0])
    if candidates[0][0] > 30:
        return None
    return candidates[0][1]


def _has_amenity_subject(
    clause: str, status_start: int, status_end: int | None = None
) -> bool:
    """Return whether an availability/status word refers to an amenity."""
    prefix = clause[:status_start]
    subject_match = re.search(
        r"(?:^|[.;,])\s*([^.;,]+?)\s+(?:is|are|isn't|aren't)\s*$",
        prefix,
        re.IGNORECASE,
    )
    if subject_match:
        subject = subject_match.group(1).strip().casefold()
        has_property_subject = bool(
            re.search(
                r"\b(?:property|listing|unit|apartment|house|land|home|it|this|that)\b",
                subject,
            )
        )
        has_amenity_subject = bool(_AMENITY_LEXICON_RE.search(subject))
        if has_amenity_subject and not has_property_subject:
            return True

    # Phrases such as "has parking available", "there is parking available",
    # or "parking available" describe an amenity rather than the listing's
    # availability status.
    local_prefix = re.split(r"[.;,]", prefix)[-1]
    local_prefix = re.sub(
        r"(?i)\s+(?:currently|now|also|still)\s*$", " ", local_prefix
    ).rstrip()
    if local_prefix:
        if _AMENITY_LEXICON_RE.fullmatch(local_prefix):
            return True
        for verb_pattern in (
            r"(?i)\b(?:has|have|includes?|offers?|provides?)\s+"
            r"(?:(?:a|an|the|some|no)\s+)?(?P<amenity>.+)$",
            r"(?i)\b(?:there\s+)?(?:is|are)\s+"
            r"(?:(?:a|an|the|some|no)\s+)?(?P<amenity>.+)$",
        ):
            trailing = re.search(verb_pattern, local_prefix)
            if trailing and _AMENITY_LEXICON_RE.fullmatch(
                trailing.group("amenity").strip()
            ):
                return True

    # Phrases such as "available parking" or "available amenities" use
    # "available" as an adjective for the amenity.
    if status_end is not None:
        after = clause[status_end : status_end + 40]
        after_clean = re.sub(
            r"(?i)^\s*(?:(?:currently|now|also|still)\s+)?"
            r"(?:(?:a|an|the|some)\s+)?",
            "",
            after,
        )
        if re.match(r"(?i)^(?:amenities|features)\b", after_clean):
            return True
        match = _AMENITY_LEXICON_RE.match(after_clean)
        if match is not None:
            return True
    return False


def _status_word_modifies_other_noun(
    clause: str, start: int, end: int
) -> bool:
    """Skip status words used as adjectives, e.g. "reserved parking"."""
    after = clause[end : end + 40]
    after_clean = after.lstrip(" \t-")
    if not after_clean:
        return False
    if _AMENITY_LEXICON_RE.match(after_clean):
        return True
    return bool(
        re.match(
            r"(?i)^(?:parking|space|spot|seats?|seating|rooms?|units?|"
            r"tables?|areas?)\b",
            after_clean,
        )
    )
