"""
``db`` command group: inspect, migrate, stamp, and downgrade the schema.
"""

import argparse
import json
import sys
from typing import Optional

from abstracts_explorer.cli._common import _confirm, _print_header
from abstracts_explorer.config import get_config
from abstracts_explorer.db import DatabaseManager, mask_database_url
from abstracts_explorer.db.errors import DatabaseError
from abstracts_explorer.db.migrations import (
    downgrade_to,
    dry_run_sql,
    get_status,
    run_migrations,
    stamp_revision,
)


def _connect() -> DatabaseManager:
    """Return a connected :class:`DatabaseManager`."""
    db = DatabaseManager()
    db.connect()
    return db


def _print_status(db: DatabaseManager) -> int:
    """Print the migration status for *db* and return an exit code."""
    assert db.engine is not None
    status = get_status(db.engine, db.database_url)
    _print_header(
        "Database Schema",
        f"Database: {mask_database_url(db.database_url)}",
        f"Versioned: {'yes' if status.versioned else 'no'}",
        f"Current: {status.current or 'none'}",
        f"Head: {status.head or 'none'}",
        f"Pending: {len(status.pending)}",
    )
    for revision in status.pending:
        print(f"  - {revision}")
    if status.up_to_date:
        print("✅ Database schema is up to date.")
        return 0
    print("⚠️  Database schema is not at the head revision.")
    return 1


def db_status_command(args: argparse.Namespace) -> int:
    """
    Show the current, head, and pending schema revisions.

    Parameters
    ----------
    args : argparse.Namespace
        Parsed arguments; supports ``json`` for machine-readable output.

    Returns
    -------
    int
        ``0`` when the database is at head, ``1`` otherwise.
    """
    with _connect() as db:
        assert db.engine is not None
        status = get_status(db.engine, db.database_url)
        if getattr(args, "json", False):
            print(
                json.dumps(
                    {
                        "current": status.current,
                        "head": status.head,
                        "pending": status.pending,
                        "versioned": status.versioned,
                        "up_to_date": status.up_to_date,
                    },
                    indent=2,
                )
            )
            return 0 if status.up_to_date else 1
        return _print_status(db)


def db_migrate_command(args: argparse.Namespace) -> int:
    """
    Apply pending migrations to the configured database.

    Parameters
    ----------
    args : argparse.Namespace
        Parsed arguments; supports ``dry_run`` to print SQL instead of writing.

    Returns
    -------
    int
        Exit code (``0`` for success).
    """
    config = get_config()
    with _connect() as db:
        assert db.engine is not None
        if getattr(args, "dry_run", False):
            print(f"-- dry run for {config.masked_database_url}")
            dry_run_sql(db.database_url)
            return 0
        try:
            run_migrations(db.engine, db.database_url, auto_migrate=True)
        except DatabaseError as exc:
            print(f"❌ Migration failed: {exc}", file=sys.stderr)
            return 1
        return _print_status(db)


def db_stamp_command(args: argparse.Namespace) -> int:
    """
    Stamp the database with a revision without running migrations.

    Parameters
    ----------
    args : argparse.Namespace
        Parsed arguments; requires ``revision``.

    Returns
    -------
    int
        Exit code (``0`` for success).
    """
    revision = getattr(args, "revision", None)
    if not revision:
        print("❌ --revision is required for 'db stamp'.", file=sys.stderr)
        return 1
    with _connect() as db:
        assert db.engine is not None
        try:
            stamp_revision(db.engine, db.database_url, revision)
        except DatabaseError as exc:
            print(f"❌ Failed to stamp database: {exc}", file=sys.stderr)
            return 1
        print(f"✅ Stamped database at revision {revision}.")
        return 0


def db_downgrade_command(args: argparse.Namespace) -> int:
    """
    Downgrade the database to a revision.

    Downgrades are potentially destructive. Restore from the OCI registry
    (``abstracts-explorer registry pull``) if data is lost.

    Parameters
    ----------
    args : argparse.Namespace
        Parsed arguments; requires ``revision`` and supports ``yes`` and
        ``dry_run``.

    Returns
    -------
    int
        Exit code (``0`` for success).
    """
    revision: Optional[str] = getattr(args, "revision", None)
    if not revision:
        print("❌ --revision is required for 'db downgrade'.", file=sys.stderr)
        return 1

    if getattr(args, "dry_run", False):
        with _connect() as db:
            assert db.engine is not None
            print(f"-- dry run for {mask_database_url(db.database_url)}")
            dry_run_sql(db.database_url, downgrade=revision)
        return 0

    if not getattr(args, "yes", False):
        prompt = (
            f"Downgrade database to revision {revision}? "
            "This may drop columns or tables and lose data. Restore from the OCI registry if needed."
        )
        if not _confirm(prompt, require_yes=True):
            print("Aborted.")
            return 1

    with _connect() as db:
        assert db.engine is not None
        try:
            downgrade_to(db.engine, db.database_url, revision)
        except DatabaseError as exc:
            print(f"❌ Downgrade failed: {exc}", file=sys.stderr)
            return 1
        print(f"✅ Downgraded database to revision {revision}.")
        _print_status(db)
        return 0
