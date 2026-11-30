"""Monitoring conversations, messages, and guard telemetry.

Revision ID: 0002_monitoring_tables
Revises: 0001_baseline
Create Date: 2026-11-30
"""

from __future__ import annotations

import sqlalchemy as sa
from alembic import op

revision = "0002_monitoring_tables"
down_revision = "0001_baseline"
branch_labels = None
depends_on = None


def upgrade() -> None:
    """Create the consent-gated monitoring and telemetry tables."""
    op.create_table(
        "chat_monitoring_conversations",
        sa.Column("id", sa.String(length=36), primary_key=True, nullable=False),
        sa.Column("source", sa.String(length=32), nullable=False),
        sa.Column("chat_model", sa.String(length=255), nullable=True),
        sa.Column("consent_version", sa.String(length=32), nullable=False),
        sa.Column("consented_at", sa.DateTime(timezone=True), nullable=False, server_default=sa.func.now()),
        sa.Column("started_at", sa.DateTime(timezone=True), nullable=False, server_default=sa.func.now()),
        sa.Column("ended_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("review_status", sa.String(length=16), nullable=False, server_default="pending"),
        sa.Column("donated_at", sa.DateTime(timezone=True), nullable=False, server_default=sa.func.now()),
    )

    op.create_table(
        "chat_monitoring_messages",
        sa.Column("id", sa.Integer(), primary_key=True, autoincrement=True, nullable=False),
        sa.Column("conversation_id", sa.String(length=36), nullable=False),
        sa.Column("turn_index", sa.Integer(), nullable=False),
        sa.Column("role", sa.String(length=16), nullable=False),
        sa.Column("text", sa.Text(), nullable=False),
        sa.Column("redaction_applied", sa.Boolean(), nullable=False, server_default=sa.false()),
        sa.Column("redaction_model", sa.String(length=255), nullable=True),
        sa.Column("redaction_strategy", sa.String(length=32), nullable=True),
        sa.Column("guard_model", sa.String(length=255), nullable=True),
        sa.Column("guard_label", sa.String(length=8), nullable=True),
        sa.Column("guard_scope_probability", sa.Float(), nullable=True),
        sa.Column("guard_jailbreak_probability", sa.Float(), nullable=True),
        sa.Column("guard_blocked", sa.Boolean(), nullable=True),
        sa.Column("guard_checked", sa.Boolean(), nullable=True),
        sa.Column("guard_reason", sa.String(length=32), nullable=True),
        sa.Column("rating", sa.String(length=8), nullable=True),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False, server_default=sa.func.now()),
        sa.ForeignKeyConstraint(
            ["conversation_id"],
            ["chat_monitoring_conversations.id"],
            name="fk_chat_monitoring_messages_conversation_id_chat_monitoring_conversations",
            ondelete="CASCADE",
        ),
        sa.UniqueConstraint(
            "conversation_id",
            "turn_index",
            "role",
            name="uq_chat_monitoring_message_turn",
        ),
    )
    op.create_index(
        "ix_chat_monitoring_messages_conversation_id",
        "chat_monitoring_messages",
        ["conversation_id"],
    )

    op.create_table(
        "guard_telemetry_daily",
        sa.Column("id", sa.Integer(), primary_key=True, autoincrement=True, nullable=False),
        sa.Column("day", sa.Date(), nullable=False),
        sa.Column("source", sa.String(length=32), nullable=False, server_default=""),
        sa.Column("guard_model", sa.String(length=255), nullable=False, server_default=""),
        sa.Column("guard_label", sa.String(length=8), nullable=False, server_default=""),
        sa.Column("guard_reason", sa.String(length=32), nullable=False, server_default=""),
        sa.Column("guard_blocked", sa.Boolean(), nullable=False, server_default=sa.false()),
        sa.Column("guard_checked", sa.Boolean(), nullable=False, server_default=sa.false()),
        sa.Column("count", sa.Integer(), nullable=False, server_default="0"),
        sa.Column("scope_probability_sum", sa.Float(), nullable=False, server_default="0"),
        sa.Column("jailbreak_probability_sum", sa.Float(), nullable=False, server_default="0"),
        sa.UniqueConstraint(
            "day",
            "source",
            "guard_model",
            "guard_label",
            "guard_reason",
            "guard_blocked",
            "guard_checked",
            name="uq_guard_telemetry_daily_dimensions",
        ),
    )
    op.create_index("ix_guard_telemetry_daily_day", "guard_telemetry_daily", ["day"])


def downgrade() -> None:
    """Drop the monitoring and telemetry tables."""
    op.drop_index("ix_guard_telemetry_daily_day", table_name="guard_telemetry_daily")
    op.drop_table("guard_telemetry_daily")
    op.drop_index("ix_chat_monitoring_messages_conversation_id", table_name="chat_monitoring_messages")
    op.drop_table("chat_monitoring_messages")
    op.drop_table("chat_monitoring_conversations")
