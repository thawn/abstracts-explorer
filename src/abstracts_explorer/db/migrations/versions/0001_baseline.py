"""Baseline schema.

Revision ID: 0001_baseline
Revises:
Create Date: 2026-11-29
"""

from __future__ import annotations

from alembic import op

revision = "0001_baseline"
down_revision = None
branch_labels = None
depends_on = None


def upgrade() -> None:
    """Baseline revision. Existing databases are stamped at this revision."""
    pass


def downgrade() -> None:
    """Return to an empty database by dropping the tracked schema."""
    from abstracts_explorer.db_models import Base

    Base.metadata.drop_all(bind=op.get_bind())
