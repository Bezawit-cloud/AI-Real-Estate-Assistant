from __future__ import annotations

from datetime import datetime
from typing import Optional

from sqlalchemy import (
    BigInteger,
    Boolean,
    CheckConstraint,
    DateTime,
    ForeignKey,
    Identity,
    Index,
    Text,
    func,
    text,
)
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.orm import Mapped, mapped_column

from app.db.models.base import Base


class ConsentRecord(Base):
    __tablename__ = "consent_records"

    id: Mapped[int] = mapped_column(BigInteger, Identity(), primary_key=True)
    conversation_id: Mapped[Optional[str]] = mapped_column(
        Text,
        ForeignKey("conversations.id", ondelete="RESTRICT"),
        nullable=True,
    )
    purpose: Mapped[str] = mapped_column(Text, nullable=False)
    wording_shown: Mapped[str] = mapped_column(Text, nullable=False)
    granted: Mapped[bool] = mapped_column(Boolean, nullable=False)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        nullable=False,
        server_default=func.now(),
    )

    __table_args__ = (
        CheckConstraint(
            "conversation_id IS NULL OR length(btrim(conversation_id)) > 0",
            name="conversation_id_not_blank",
        ),
        CheckConstraint(
            "length(btrim(purpose)) > 0",
            name="purpose_not_blank",
        ),
        CheckConstraint(
            "length(btrim(wording_shown)) > 0",
            name="wording_not_blank",
        ),
        Index("ix_consent_records_conversation_id", "conversation_id"),
    )


class Lead(Base):
    __tablename__ = "leads"

    id: Mapped[int] = mapped_column(BigInteger, Identity(), primary_key=True)
    consent_id: Mapped[int] = mapped_column(
        BigInteger,
        ForeignKey("consent_records.id", ondelete="RESTRICT"),
        nullable=False,
    )
    name: Mapped[str] = mapped_column(Text, nullable=False)
    phone: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    email: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    property_id: Mapped[Optional[int]] = mapped_column(
        BigInteger,
        ForeignKey("properties.id", ondelete="RESTRICT"),
        nullable=True,
    )
    status: Mapped[str] = mapped_column(
        Text,
        nullable=False,
        server_default=text("'new'"),
    )
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        nullable=False,
        server_default=func.now(),
    )

    __table_args__ = (
        CheckConstraint("length(btrim(name)) > 0", name="name_not_blank"),
        CheckConstraint(
            "phone IS NULL OR length(btrim(phone)) > 0",
            name="phone_not_blank",
        ),
        CheckConstraint(
            "email IS NULL OR length(btrim(email)) > 0",
            name="email_not_blank",
        ),
        CheckConstraint(
            "phone IS NOT NULL OR email IS NOT NULL",
            name="contact_required",
        ),
        CheckConstraint(
            "status IN ('new', 'contacted', 'qualified', 'closed', 'do_not_contact')",
            name="status_valid",
        ),
        Index("ix_leads_consent_id", "consent_id"),
        Index("ix_leads_property_id", "property_id"),
        Index("ix_leads_phone", "phone"),
        Index("ix_leads_email", "email"),
    )


class ViewingRequest(Base):
    __tablename__ = "viewing_requests"

    id: Mapped[int] = mapped_column(BigInteger, Identity(), primary_key=True)
    conversation_id: Mapped[Optional[str]] = mapped_column(
        Text,
        ForeignKey("conversations.id", ondelete="RESTRICT"),
        nullable=True,
    )
    lead_id: Mapped[Optional[int]] = mapped_column(
        BigInteger,
        ForeignKey("leads.id", ondelete="RESTRICT"),
        nullable=True,
    )
    consent_id: Mapped[Optional[int]] = mapped_column(
        BigInteger,
        ForeignKey("consent_records.id", ondelete="RESTRICT"),
        nullable=True,
    )
    property_id: Mapped[int] = mapped_column(
        BigInteger,
        ForeignKey("properties.id", ondelete="RESTRICT"),
        nullable=False,
    )
    name: Mapped[str] = mapped_column(Text, nullable=False)
    phone: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    email: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    preferred_time_text: Mapped[Optional[str]] = mapped_column(
        Text,
        nullable=True,
    )
    status: Mapped[str] = mapped_column(
        Text,
        nullable=False,
        server_default=text("'requested'"),
    )
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        nullable=False,
        server_default=func.now(),
    )

    __table_args__ = (
        CheckConstraint(
            "conversation_id IS NULL OR length(btrim(conversation_id)) > 0",
            name="conversation_id_not_blank",
        ),
        CheckConstraint("length(btrim(name)) > 0", name="name_not_blank"),
        CheckConstraint(
            "phone IS NULL OR length(btrim(phone)) > 0",
            name="phone_not_blank",
        ),
        CheckConstraint(
            "email IS NULL OR length(btrim(email)) > 0",
            name="email_not_blank",
        ),
        CheckConstraint(
            "phone IS NOT NULL OR email IS NOT NULL",
            name="contact_required",
        ),
        CheckConstraint(
            "preferred_time_text IS NULL OR length(btrim(preferred_time_text)) > 0",
            name="preferred_time_not_blank",
        ),
        CheckConstraint(
            "status IN ('requested', 'confirmed', 'declined')",
            name="status_valid",
        ),
        Index("ix_viewing_requests_conversation_id", "conversation_id"),
        Index("ix_viewing_requests_lead_id", "lead_id"),
        Index("ix_viewing_requests_consent_id", "consent_id"),
        Index("ix_viewing_requests_property_id", "property_id"),
        Index("ix_viewing_requests_status", "status"),
    )


class Handoff(Base):
    __tablename__ = "handoffs"

    id: Mapped[int] = mapped_column(BigInteger, Identity(), primary_key=True)
    conversation_id: Mapped[Optional[str]] = mapped_column(
        Text,
        ForeignKey("conversations.id", ondelete="RESTRICT"),
        nullable=True,
    )
    lead_id: Mapped[Optional[int]] = mapped_column(
        BigInteger,
        ForeignKey("leads.id", ondelete="RESTRICT"),
        nullable=True,
    )
    consent_id: Mapped[Optional[int]] = mapped_column(
        BigInteger,
        ForeignKey("consent_records.id", ondelete="RESTRICT"),
        nullable=True,
    )
    reason: Mapped[str] = mapped_column(Text, nullable=False)
    note: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    customer_name: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    phone: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    email: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    property_id: Mapped[Optional[int]] = mapped_column(
        BigInteger,
        ForeignKey("properties.id", ondelete="RESTRICT"),
        nullable=True,
    )
    summary: Mapped[Optional[dict]] = mapped_column(
        JSONB(none_as_null=True),
        nullable=True,
    )
    status: Mapped[str] = mapped_column(
        Text,
        nullable=False,
        server_default=text("'open'"),
    )
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        nullable=False,
        server_default=func.now(),
    )

    __table_args__ = (
        CheckConstraint(
            "conversation_id IS NULL OR length(btrim(conversation_id)) > 0",
            name="conversation_id_not_blank",
        ),
        CheckConstraint(
            "summary IS NULL OR jsonb_typeof(summary) = 'object'",
            name="summary_object",
        ),
        CheckConstraint("length(btrim(reason)) > 0", name="reason_not_blank"),
        CheckConstraint(
            "reason IN ('unanswerable', 'legal_or_financial_advice', "
            "'complaint', 'explicit_human_request', 'other')",
            name="reason_valid",
        ),
        CheckConstraint(
            "note IS NULL OR length(btrim(note)) > 0",
            name="note_not_blank",
        ),
        CheckConstraint(
            "customer_name IS NULL OR length(btrim(customer_name)) > 0",
            name="customer_name_not_blank",
        ),
        CheckConstraint(
            "phone IS NULL OR length(btrim(phone)) > 0",
            name="phone_not_blank",
        ),
        CheckConstraint(
            "email IS NULL OR length(btrim(email)) > 0",
            name="email_not_blank",
        ),
        CheckConstraint(
            "status IN ('open', 'taken', 'closed')",
            name="status_valid",
        ),
        Index("ix_handoffs_conversation_id", "conversation_id"),
        Index("ix_handoffs_lead_id", "lead_id"),
        Index("ix_handoffs_consent_id", "consent_id"),
        Index("ix_handoffs_property_id", "property_id"),
        Index("ix_handoffs_status", "status"),
    )
