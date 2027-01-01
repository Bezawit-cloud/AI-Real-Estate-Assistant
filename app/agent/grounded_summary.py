"""Deterministic, grounded summaries built directly from property tool results.

The model normally writes the final reply. These helpers cover the narrow case
where it repeats a generic fallback message even though verified property tool
data is available for the current turn.
"""

from __future__ import annotations

from typing import Any


_LEGACY_FALLBACK_PREFIX = (
    "i couldn't verify one or more property details in that answer"
)
_CURRENT_FALLBACK = (
    "i want to make sure i only give you accurate listing details. "
    "could you tell me which property you mean, or should i check the "
    "listings again?"
)
_PERIOD_LABELS = {
    "month": "per month",
    "year": "per year",
    "total": "total",
}


def _normalized(text: str) -> str:
    return " ".join(text.split()).casefold().replace("’", "'")


def is_repeated_grounding_fallback(reply: str) -> bool:
    """Return whether a reply is just a generic grounding fallback."""
    normalized = _normalized(reply)
    return normalized.startswith(_LEGACY_FALLBACK_PREFIX) or (
        normalized == _CURRENT_FALLBACK
    )


def _latest_search_payload(tool_results: list[dict[str, Any]]) -> dict[str, Any] | None:
    for entry in reversed(tool_results):
        if not isinstance(entry, dict):
            continue
        if entry.get("name") not in (None, "search_properties"):
            continue
        result = entry.get("result")
        if not isinstance(result, dict):
            continue
        data = result.get("data")
        if isinstance(data, dict) and (
            isinstance(data.get("properties"), list)
            or isinstance(data.get("alternatives"), list)
        ):
            return data
        if isinstance(result.get("properties"), list) or isinstance(
            result.get("alternatives"), list
        ):
            return result
    return None


def _format_price(prop: dict[str, Any]) -> str | None:
    value = prop.get("price_etb")
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    amount = int(round(value))
    text = f"{amount:,} ETB"
    period = prop.get("price_period")
    if isinstance(period, str) and period.casefold() in _PERIOD_LABELS:
        text += f" {_PERIOD_LABELS[period.casefold()]}"
    return text


def _format_property(label: str, prop: dict[str, Any]) -> str | None:
    pid = prop.get("id")
    if isinstance(pid, bool) or not isinstance(pid, int):
        return None
    area = prop.get("area")
    area_name = area.get("name") if isinstance(area, dict) else None
    property_type = prop.get("property_type")
    bedrooms = prop.get("bedrooms")
    descriptor_parts: list[str] = []
    if isinstance(bedrooms, int) and not isinstance(bedrooms, bool):
        descriptor_parts.append(f"{bedrooms}-bedroom")
    if isinstance(property_type, str) and property_type.strip():
        descriptor_parts.append(property_type.strip())
    descriptor = " ".join(descriptor_parts) or "property"
    text = f"{label} Property {pid}: {descriptor}"
    if isinstance(area_name, str) and area_name.strip():
        text += f" in {area_name.strip()}"
    price = _format_price(prop)
    if price is not None:
        text += f" at {price}"
    status = prop.get("status")
    if isinstance(status, str) and status.strip():
        text += f" (status: {status.strip()})"
    return text + "."


def build_grounded_property_summary(
    tool_results: list[dict[str, Any]],
) -> str | None:
    """Build a plain reply strictly from the latest search tool payload."""
    payload = _latest_search_payload(tool_results)
    if payload is None:
        return None

    raw_properties = payload.get("properties")
    properties = [item for item in raw_properties if isinstance(item, dict)] if isinstance(raw_properties, list) else []
    raw_alternatives = payload.get("alternatives")
    alternatives = [item for item in raw_alternatives if isinstance(item, dict)] if isinstance(raw_alternatives, list) else []

    match_status = payload.get("match_status")
    lines: list[str] = []
    if match_status == "match" and properties:
        lines.append("Here are the matching properties:")
        for prop in properties[:5]:
            line = _format_property("Property", prop)
            if line:
                lines.append(f"- {line}")
    elif alternatives:
        lines.append(
            "I couldn't find an exact match for all your criteria. "
            "These are alternatives, not exact matches:"
        )
        for alternative in alternatives[:4]:
            prop = alternative.get("property")
            if not isinstance(prop, dict):
                continue
            line = _format_property("Alternative", prop)
            if line:
                lines.append(f"- {line}")
    elif properties:
        lines.append("Here are the properties I found:")
        for prop in properties[:5]:
            line = _format_property("Property", prop)
            if line:
                lines.append(f"- {line}")

    if len(lines) <= 1:
        return None
    return "\n".join(lines)


__all__ = [
    "build_grounded_property_summary",
    "is_repeated_grounding_fallback",
]
