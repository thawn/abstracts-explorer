"""
Alembic-based schema migrations.

The public API wraps Alembic so the application can bootstrap, upgrade, stamp,
and inspect the database schema without a standalone ``alembic.ini``.
"""

from abstracts_explorer.db.migrations.runner import (
    MigrationStatus,
    build_config,
    current_revision,
    downgrade_to,
    dry_run_sql,
    get_status,
    head_revision,
    pending_revisions,
    run_migrations,
    stamp_revision,
    verify_schema,
)

__all__ = [
    "MigrationStatus",
    "build_config",
    "current_revision",
    "downgrade_to",
    "dry_run_sql",
    "get_status",
    "head_revision",
    "pending_revisions",
    "run_migrations",
    "stamp_revision",
    "verify_schema",
]
