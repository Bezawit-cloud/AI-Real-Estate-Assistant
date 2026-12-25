"""Explicit retention policy for raw operational conversation messages.

Operational history is retained in PostgreSQL for conversation continuity. It
is never used as a structured CRM contact store; structured contact records
require current conversation-scoped consent. The audit view masks contact data
on read, and this module intentionally performs no background deletion or
historical mutation.
"""

from __future__ import annotations

RAW_MESSAGE_RETENTION_POLICY = (
    "retain_operational_history_verbatim_masked_on_audit_read"
)

RAW_MESSAGE_RETENTION_DESCRIPTION = (
    "Raw user and assistant messages are retained verbatim in PostgreSQL "
    "operational history for conversation continuity. They are not erased or "
    "rewritten automatically. Structured lead, viewing, and handoff contact "
    "fields require current conversation-scoped consent. Audit and inspection "
    "views mask contact information on read. A future approved retention or "
    "deletion workflow is required to remove or rewrite historical messages."
)


def retention_policy() -> dict[str, str]:
    """Return the documented retention policy in a JSON-safe form."""
    return {
        "raw_message_retention": RAW_MESSAGE_RETENTION_POLICY,
        "description": RAW_MESSAGE_RETENTION_DESCRIPTION,
    }
