"""Action tools for consented leads, viewing requests, and human handoffs."""

from __future__ import annotations

import re
from collections.abc import Callable
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator
from sqlalchemy.orm import Session

from app.agent.tools import (
    RegisteredTool,
    ToolContext,
    ToolExecutionError,
    ToolRegistry,
)
from app.db.actions import (
    LEAD_CAPTURE_PURPOSE,
    ConsentRequiredError,
    create_handoff,
    create_lead,
    create_viewing_request,
    find_duplicate_lead,
    get_consent,
)
from app.db.search import get_property_by_id

SessionFactory = Callable[[], Session]

SAVE_CUSTOMER_LEAD_TOOL = "save_customer_lead"
CREATE_VIEWING_REQUEST_TOOL = "create_viewing_request"
HANDOFF_TO_AGENT_TOOL = "handoff_to_agent"
ACTION_TOOL_NAMES = frozenset(
    {
        SAVE_CUSTOMER_LEAD_TOOL,
        CREATE_VIEWING_REQUEST_TOOL,
        HANDOFF_TO_AGENT_TOOL,
    }
)

_PHONE_PATTERN = re.compile(r"^\+?[0-9()\-\s]{5,30}$")
_EMAIL_PATTERN = re.compile(r"^[^@\s]+@[^@\s]+\.[^@\s]+$")

HandoffReason = Literal[
    "unanswerable",
    "legal_or_financial_advice",
    "complaint",
    "explicit_human_request",
    "other",
]


def _clean_name(value: str) -> str:
    cleaned = value.strip()
    if not cleaned:
        raise ValueError("name must not be blank")
    return cleaned


def _clean_phone(value: str | None) -> str | None:
    if value is None:
        return None
    cleaned = value.strip()
    if not _PHONE_PATTERN.fullmatch(cleaned):
        raise ValueError("phone must be a valid phone number")
    return cleaned


def _clean_email(value: str | None) -> str | None:
    if value is None:
        return None
    cleaned = value.strip().lower()
    if not _EMAIL_PATTERN.fullmatch(cleaned):
        raise ValueError("email must be a valid email address")
    return cleaned


class CustomerContactFields(BaseModel):
    """Required name and at least one validated contact method."""

    model_config = ConfigDict(extra="forbid")

    name: str = Field(min_length=1, max_length=200)
    phone: str | None = Field(default=None, min_length=5, max_length=30)
    email: str | None = Field(default=None, min_length=3, max_length=254)

    @field_validator("name")
    @classmethod
    def _validate_name(cls, value: str) -> str:
        return _clean_name(value)

    @field_validator("phone")
    @classmethod
    def _validate_phone(cls, value: str | None) -> str | None:
        return _clean_phone(value)

    @field_validator("email")
    @classmethod
    def _validate_email(cls, value: str | None) -> str | None:
        return _clean_email(value)

    @model_validator(mode="after")
    def _require_contact(self) -> "CustomerContactFields":
        if not self.phone and not self.email:
            raise ValueError("at least one of phone or email is required")
        return self


class SaveCustomerLeadArgs(CustomerContactFields):
    """Arguments for saving a consented customer lead."""

    property_id: int | None = Field(default=None, gt=0, strict=True)


class CreateViewingRequestArgs(CustomerContactFields):
    """Arguments for recording a viewing request."""

    property_id: int = Field(gt=0, strict=True)
    preferred_time_text: str | None = Field(default=None, max_length=200)

    @field_validator("preferred_time_text")
    @classmethod
    def _validate_preferred_time(cls, value: str | None) -> str | None:
        if value is None:
            return None
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("preferred_time_text must not be blank")
        return cleaned


class HandoffToAgentArgs(BaseModel):
    """Arguments for recording a request for human assistance."""

    model_config = ConfigDict(extra="forbid")

    reason: HandoffReason
    note: str | None = Field(default=None, max_length=1000)
    customer_name: str | None = Field(default=None, min_length=1, max_length=200)
    phone: str | None = Field(default=None, min_length=5, max_length=30)
    email: str | None = Field(default=None, min_length=3, max_length=254)
    property_id: int | None = Field(default=None, gt=0, strict=True)

    @field_validator("note")
    @classmethod
    def _validate_note(cls, value: str | None) -> str | None:
        if value is None:
            return None
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("note must not be blank")
        return cleaned

    @field_validator("customer_name")
    @classmethod
    def _validate_customer_name(cls, value: str | None) -> str | None:
        if value is None:
            return None
        return _clean_name(value)

    @field_validator("phone")
    @classmethod
    def _validate_phone(cls, value: str | None) -> str | None:
        return _clean_phone(value)

    @field_validator("email")
    @classmethod
    def _validate_email(cls, value: str | None) -> str | None:
        return _clean_email(value)


def build_action_tools(
    *,
    session_factory: SessionFactory | None = None,
) -> list[RegisteredTool]:
    """Build the three action tools using a caller-supplied session factory."""
    factory = _resolve_session_factory(session_factory)
    return [
        RegisteredTool(
            name=SAVE_CUSTOMER_LEAD_TOOL,
            description=(
                "Save a consented customer lead with a name, at least one "
                "contact method, and an optional property ID."
            ),
            arguments_model=SaveCustomerLeadArgs,
            handler=_make_lead_handler(factory),
        ),
        RegisteredTool(
            name=CREATE_VIEWING_REQUEST_TOOL,
            description=(
                "Record a customer's request to view a property. The request "
                "is always created with status requested, never confirmed."
            ),
            arguments_model=CreateViewingRequestArgs,
            handler=_make_viewing_handler(factory),
        ),
        RegisteredTool(
            name=HANDOFF_TO_AGENT_TOOL,
            description=(
                "Record a request for human assistance with a reason and "
                "optional customer, property, and note details."
            ),
            arguments_model=HandoffToAgentArgs,
            handler=_make_handoff_handler(factory),
        ),
    ]


def build_action_tool_registry(
    *,
    session_factory: SessionFactory | None = None,
) -> ToolRegistry:
    """Create a registry that permits only the three action tools."""
    registry = ToolRegistry(allowed_tools=ACTION_TOOL_NAMES)
    for tool in build_action_tools(session_factory=session_factory):
        registry.register(tool)
    return registry


def _resolve_session_factory(
    session_factory: SessionFactory | None,
) -> SessionFactory:
    if session_factory is not None:
        return session_factory

    # Imported lazily so argument-model tests do not require database config.
    from app.db.session import SessionLocal

    return SessionLocal


def _make_lead_handler(session_factory: SessionFactory):
    def handler(
        arguments: SaveCustomerLeadArgs,
        context: ToolContext,
    ) -> dict[str, Any]:
        if context.consent_id is None or context.conversation_id is None:
            raise ToolExecutionError(
                code="consent_required",
                message="Consent is required before saving a lead.",
            )

        with session_factory() as session:
            with session.begin():
                consent = get_consent(session, context.consent_id)
                if (
                    consent is None
                    or not consent.granted
                    or consent.purpose != LEAD_CAPTURE_PURPOSE
                    or consent.conversation_id != context.conversation_id
                ):
                    raise ToolExecutionError(
                        code="consent_denied",
                        message="Consent is not available for this conversation.",
                    )

                if (
                    arguments.property_id is not None
                    and get_property_by_id(session, arguments.property_id) is None
                ):
                    raise ToolExecutionError(
                        code="invalid_property",
                        message="Property not found.",
                    )

                duplicate = find_duplicate_lead(
                    session,
                    phone=arguments.phone,
                    email=arguments.email,
                    property_id=arguments.property_id,
                )
                if duplicate is not None:
                    return {
                        "lead_id": duplicate.id,
                        "status": duplicate.status,
                        "duplicate": True,
                    }

                try:
                    lead = create_lead(
                        session,
                        consent_id=context.consent_id,
                        conversation_id=context.conversation_id,
                        name=arguments.name,
                        phone=arguments.phone,
                        email=arguments.email,
                        property_id=arguments.property_id,
                    )
                except ConsentRequiredError as exc:
                    raise ToolExecutionError(
                        code="consent_denied",
                        message="Consent is not available for this conversation.",
                    ) from exc

                return {
                    "lead_id": lead.id,
                    "status": lead.status,
                    "duplicate": False,
                }

    return handler


def _make_viewing_handler(session_factory: SessionFactory):
    def handler(
        arguments: CreateViewingRequestArgs,
        context: ToolContext,
    ) -> dict[str, Any]:
        if not context.contact_storage_authorized:
            raise ToolExecutionError(
                code="contact_not_authorized",
                message="Contact details require trusted authorization.",
            )

        with session_factory() as session:
            with session.begin():
                if get_property_by_id(session, arguments.property_id) is None:
                    raise ToolExecutionError(
                        code="invalid_property",
                        message="Property not found.",
                    )

                request = create_viewing_request(
                    session,
                    property_id=arguments.property_id,
                    name=arguments.name,
                    phone=arguments.phone,
                    email=arguments.email,
                    preferred_time_text=arguments.preferred_time_text,
                )
                return {
                    "viewing_request_id": request.id,
                    "status": "requested",
                }

    return handler


def _make_handoff_handler(session_factory: SessionFactory):
    def handler(
        arguments: HandoffToAgentArgs,
        context: ToolContext,
    ) -> dict[str, Any]:
        has_contact = bool(
            arguments.customer_name or arguments.phone or arguments.email
        )
        if has_contact and not context.contact_storage_authorized:
            raise ToolExecutionError(
                code="contact_not_authorized",
                message="Contact details require trusted authorization.",
            )

        with session_factory() as session:
            with session.begin():
                if (
                    arguments.property_id is not None
                    and get_property_by_id(session, arguments.property_id) is None
                ):
                    raise ToolExecutionError(
                        code="invalid_property",
                        message="Property not found.",
                    )

                handoff = create_handoff(
                    session,
                    reason=arguments.reason,
                    note=arguments.note,
                    customer_name=arguments.customer_name,
                    phone=arguments.phone,
                    email=arguments.email,
                    property_id=arguments.property_id,
                )
                return {
                    "handoff_id": handoff.id,
                    "status": "open",
                }

    return handler
