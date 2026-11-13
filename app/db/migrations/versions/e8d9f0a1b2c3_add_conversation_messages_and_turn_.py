"""add conversation messages and turn traces

Revision ID: e8d9f0a1b2c3
Revises: c4a7e9b1d2f3
Create Date: 2026-11-12 05:30:00.000000

"""
from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa
from sqlalchemy.dialects import postgresql


# revision identifiers, used by Alembic.
revision: str = "e8d9f0a1b2c3"
down_revision: Union[str, Sequence[str], None] = "c4a7e9b1d2f3"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    """Upgrade schema."""
    op.create_table(
        "conversations",
        sa.Column("id", sa.Text(), nullable=False),
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            server_default=sa.text("now()"),
            nullable=False,
        ),
        sa.Column(
            "updated_at",
            sa.DateTime(timezone=True),
            server_default=sa.text("now()"),
            nullable=False,
        ),
        sa.CheckConstraint(
            "length(btrim(id)) > 0",
            name=op.f("ck_conversations_id_not_blank"),
        ),
        sa.PrimaryKeyConstraint("id", name=op.f("pk_conversations")),
    )

    op.create_table(
        "conversation_messages",
        sa.Column("id", sa.BigInteger(), sa.Identity(always=False), nullable=False),
        sa.Column("conversation_id", sa.Text(), nullable=False),
        sa.Column("message_type", sa.Text(), nullable=False),
        sa.Column("payload", postgresql.JSONB(astext_type=sa.Text()), nullable=False),
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            server_default=sa.text("now()"),
            nullable=False,
        ),
        sa.CheckConstraint(
            "message_type IN ('user', 'assistant', 'tool_call', 'tool_result')",
            name=op.f("ck_conversation_messages_message_type_valid"),
        ),
        sa.CheckConstraint(
            "jsonb_typeof(payload) = 'object'",
            name=op.f("ck_conversation_messages_payload_object"),
        ),
        sa.ForeignKeyConstraint(
            ["conversation_id"],
            ["conversations.id"],
            name=op.f("fk_conversation_messages_conversation_id_conversations"),
            ondelete="CASCADE",
        ),
        sa.PrimaryKeyConstraint("id", name=op.f("pk_conversation_messages")),
    )
    op.create_index(
        "ix_conversation_messages_conversation_id",
        "conversation_messages",
        ["conversation_id"],
        unique=False,
    )
    op.create_index(
        "ix_conversation_messages_conversation_id_id",
        "conversation_messages",
        ["conversation_id", "id"],
        unique=False,
    )

    op.create_table(
        "turn_traces",
        sa.Column("id", sa.BigInteger(), sa.Identity(always=False), nullable=False),
        sa.Column("trace_id", sa.Text(), nullable=False),
        sa.Column("conversation_id", sa.Text(), nullable=False),
        sa.Column("user_message", sa.Text(), nullable=False),
        sa.Column("assistant_response", sa.Text(), nullable=True),
        sa.Column("model", sa.Text(), nullable=True),
        sa.Column("input_tokens", sa.Integer(), nullable=True),
        sa.Column("output_tokens", sa.Integer(), nullable=True),
        sa.Column("estimated_cost_usd", sa.Numeric(12, 6), nullable=True),
        sa.Column("latency_ms", sa.Integer(), nullable=True),
        sa.Column(
            "outcome",
            sa.Text(),
            server_default=sa.text("'running'"),
            nullable=False,
        ),
        sa.Column(
            "tool_calls",
            postgresql.JSONB(astext_type=sa.Text()),
            nullable=True,
        ),
        sa.Column(
            "tool_results",
            postgresql.JSONB(astext_type=sa.Text()),
            nullable=True,
        ),
        sa.Column(
            "errors",
            postgresql.JSONB(astext_type=sa.Text()),
            nullable=True,
        ),
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            server_default=sa.text("now()"),
            nullable=False,
        ),
        sa.CheckConstraint(
            "length(btrim(trace_id)) > 0",
            name=op.f("ck_turn_traces_trace_id_not_blank"),
        ),
        sa.CheckConstraint(
            "length(btrim(user_message)) > 0",
            name=op.f("ck_turn_traces_user_message_not_blank"),
        ),
        sa.CheckConstraint(
            "outcome IN ('running', 'completed', 'max_iterations', "
            "'provider_error', 'invalid_response')",
            name=op.f("ck_turn_traces_outcome_valid"),
        ),
        sa.CheckConstraint(
            "input_tokens IS NULL OR input_tokens >= 0",
            name=op.f("ck_turn_traces_input_tokens_nonnegative"),
        ),
        sa.CheckConstraint(
            "output_tokens IS NULL OR output_tokens >= 0",
            name=op.f("ck_turn_traces_output_tokens_nonnegative"),
        ),
        sa.CheckConstraint(
            "estimated_cost_usd IS NULL OR estimated_cost_usd >= 0",
            name=op.f("ck_turn_traces_estimated_cost_nonnegative"),
        ),
        sa.CheckConstraint(
            "latency_ms IS NULL OR latency_ms >= 0",
            name=op.f("ck_turn_traces_latency_nonnegative"),
        ),
        sa.CheckConstraint(
            "tool_calls IS NULL OR jsonb_typeof(tool_calls) = 'array'",
            name=op.f("ck_turn_traces_tool_calls_array"),
        ),
        sa.CheckConstraint(
            "tool_results IS NULL OR jsonb_typeof(tool_results) = 'array'",
            name=op.f("ck_turn_traces_tool_results_array"),
        ),
        sa.CheckConstraint(
            "errors IS NULL OR jsonb_typeof(errors) = 'array'",
            name=op.f("ck_turn_traces_errors_array"),
        ),
        sa.ForeignKeyConstraint(
            ["conversation_id"],
            ["conversations.id"],
            name=op.f("fk_turn_traces_conversation_id_conversations"),
            ondelete="CASCADE",
        ),
        sa.PrimaryKeyConstraint("id", name=op.f("pk_turn_traces")),
        sa.UniqueConstraint("trace_id", name=op.f("uq_turn_traces_trace_id")),
    )
    op.create_index(
        "ix_turn_traces_conversation_id",
        "turn_traces",
        ["conversation_id"],
        unique=False,
    )
    op.create_index(
        "ix_turn_traces_created_at",
        "turn_traces",
        ["created_at"],
        unique=False,
    )


def downgrade() -> None:
    """Downgrade schema."""
    op.drop_index("ix_turn_traces_created_at", table_name="turn_traces")
    op.drop_index("ix_turn_traces_conversation_id", table_name="turn_traces")
    op.drop_table("turn_traces")

    op.drop_index(
        "ix_conversation_messages_conversation_id_id",
        table_name="conversation_messages",
    )
    op.drop_index(
        "ix_conversation_messages_conversation_id",
        table_name="conversation_messages",
    )
    op.drop_table("conversation_messages")

    op.drop_table("conversations")
