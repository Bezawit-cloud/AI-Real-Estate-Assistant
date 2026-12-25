"""Importing this package registers all models on ``Base.metadata``."""

from app.db.models.actions import ConsentRecord, Handoff, Lead, ViewingRequest
from app.db.models.area import Area, AreaAlias
from app.db.models.base import Base
from app.db.models.conversation import (
    Conversation,
    ConversationMessage,
    TurnTrace,
)
from app.db.models.preferences import CustomerPreference
from app.db.models.property import Property

__all__ = [
    "Area",
    "AreaAlias",
    "Base",
    "ConsentRecord",
    "Conversation",
    "ConversationMessage",
    "CustomerPreference",
    "Handoff",
    "Lead",
    "Property",
    "TurnTrace",
    "ViewingRequest",
]
