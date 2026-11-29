"""
PostgreSQL search index definitions and maintenance helpers.

These indexes back trigram keyword searches and common composite lookups on
the ``papers`` table.  They are created automatically after a conference
download or registry pull, and can also be managed explicitly with
``scripts/migrate_pg_search_indexes.py``.

The public helpers never raise for automation callers and are no-ops on
non-PostgreSQL databases.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Dict, List, Sequence

from sqlalchemy import bindparam, text
from sqlalchemy.engine import Connection, Engine

from abstracts_explorer.db.errors import DatabaseError

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class IndexDefinition:
    """
    A single index managed by the search index helpers.

    Attributes
    ----------
    name : str
        Index name.
    target : str
        SQL target clause, e.g. ``papers USING gin (title gin_trgm_ops)``.
    """

    name: str
    target: str


INDEXES: tuple[IndexDefinition, ...] = (
    IndexDefinition("ix_papers_title_trgm", "papers USING gin (title gin_trgm_ops)"),
    IndexDefinition("ix_papers_abstract_trgm", "papers USING gin (abstract gin_trgm_ops)"),
    IndexDefinition("ix_papers_keywords_trgm", "papers USING gin (keywords gin_trgm_ops)"),
    IndexDefinition("ix_papers_authors_trgm", "papers USING gin (authors gin_trgm_ops)"),
    IndexDefinition("ix_papers_conference_year", "papers (conference, year)"),
    IndexDefinition("ix_papers_conference_year_session", "papers (conference, year, session)"),
)


def is_postgresql(engine: "Engine | None") -> bool:
    """
    Return whether *engine* is connected to PostgreSQL.

    Parameters
    ----------
    engine : Engine or None
        SQLAlchemy engine to inspect.

    Returns
    -------
    bool
        ``True`` when the engine uses the PostgreSQL dialect.
    """
    return engine is not None and engine.dialect.name == "postgresql"


def is_trigram_index(index: IndexDefinition) -> bool:
    """
    Return whether *index* depends on the ``pg_trgm`` extension.

    Parameters
    ----------
    index : IndexDefinition
        Index to inspect.

    Returns
    -------
    bool
        ``True`` for GIN trigram indexes.
    """
    return "gin_trgm_ops" in index.target


def create_statement(index: IndexDefinition, concurrently: bool = True) -> str:
    """
    Build a CREATE INDEX statement.

    Parameters
    ----------
    index : IndexDefinition
        Index to create.
    concurrently : bool, optional
        Whether to use ``CONCURRENTLY``.  Defaults to ``True``.

    Returns
    -------
    str
        SQL statement.
    """
    concurrent = "CONCURRENTLY " if concurrently else ""
    return f"CREATE INDEX {concurrent}IF NOT EXISTS {index.name} ON {index.target}"


def drop_statement(index: IndexDefinition, concurrently: bool = True) -> str:
    """
    Build a DROP INDEX statement.

    Parameters
    ----------
    index : IndexDefinition
        Index to drop.
    concurrently : bool, optional
        Whether to use ``CONCURRENTLY``.  Defaults to ``True``.

    Returns
    -------
    str
        SQL statement.
    """
    concurrent = "CONCURRENTLY " if concurrently else ""
    return f"DROP INDEX {concurrent}IF EXISTS {index.name}"


def read_index_status(connection: Connection, names: Sequence[str]) -> Dict[str, bool]:
    """
    Read the validity of managed indexes.

    Parameters
    ----------
    connection : Connection
        PostgreSQL connection.
    names : sequence of str
        Index names to check.

    Returns
    -------
    dict
        Mapping of existing index name to ``indisvalid``.
    """
    if not names:
        return {}

    statement = text("""
        SELECT c.relname, i.indisvalid
        FROM pg_index i
        JOIN pg_class c ON c.oid = i.indexrelid
        WHERE c.relname IN :names
        """).bindparams(bindparam("names", expanding=True))
    result = connection.execute(statement, {"names": list(names)})
    return {str(row[0]): bool(row[1]) for row in result}


def ensure_trgm_extension(
    connection: Connection,
    *,
    dry_run: bool,
    skip_extension: bool,
    verbose: bool,
) -> List[str]:
    """
    Ensure the ``pg_trgm`` extension is installed.

    Parameters
    ----------
    connection : Connection
        Autocommit PostgreSQL connection.
    dry_run : bool
        Only print the planned statement.
    skip_extension : bool
        Assume the extension is installed by a DBA.
    verbose : bool
        Print progress.

    Returns
    -------
    list of str
        Statements that were executed or planned.

    Raises
    ------
    DatabaseError
        If the extension cannot be created.
    """
    if skip_extension:
        if verbose:
            print("Skipping pg_trgm extension check (--skip-extension)")
        return []

    installed = connection.scalar(text("SELECT 1 FROM pg_extension WHERE extname = 'pg_trgm'"))
    if installed:
        return []

    statement = "CREATE EXTENSION IF NOT EXISTS pg_trgm"
    if dry_run:
        print(statement)
        return [statement]

    try:
        connection.exec_driver_sql(statement)
    except Exception as exc:
        raise DatabaseError(
            "Failed to create the pg_trgm extension. Install it as a database superuser "
            "with 'CREATE EXTENSION pg_trgm;', or rerun with --skip-extension after a DBA "
            "installs it."
        ) from exc

    if verbose:
        print("Created pg_trgm extension")
    return [statement]


def _trgm_installed(connection: Connection) -> bool:
    """Return whether the ``pg_trgm`` extension is already installed."""
    try:
        return bool(connection.scalar(text("SELECT 1 FROM pg_extension WHERE extname = 'pg_trgm'")))
    except Exception as exc:  # pragma: no cover - defensive
        logger.warning("Could not check for the pg_trgm extension: %s", exc)
        return False


def missing_pg_search_indexes(engine: "Engine | None") -> List[str]:
    """
    Return managed index names that are missing or invalid.

    Parameters
    ----------
    engine : Engine or None
        SQLAlchemy engine for the paper database.

    Returns
    -------
    list of str
        Names of indexes that are absent or have ``indisvalid = false``.
        Empty for non-PostgreSQL databases.  This helper never raises.
    """
    if not is_postgresql(engine):
        return []

    connection: "Connection | None" = None
    try:
        assert engine is not None
        connection = engine.connect()
        status = read_index_status(connection, [index.name for index in INDEXES])
        return [index.name for index in INDEXES if not status.get(index.name, False)]
    except Exception as exc:
        logger.warning("Could not read PostgreSQL search index status: %s", exc)
        return []
    finally:
        if connection is not None:
            connection.close()


def ensure_pg_search_indexes(
    engine: "Engine | None",
    *,
    concurrently: bool = True,
    skip_extension: bool = False,
) -> List[str]:
    """
    Create any missing or invalid managed indexes on a PostgreSQL database.

    The operation is idempotent and never raises.  On non-PostgreSQL databases
    it is a no-op.  When the ``pg_trgm`` extension cannot be created, the
    trigram indexes are skipped (with a warning) while the composite B-tree
    indexes are still created.

    Parameters
    ----------
    engine : Engine or None
        SQLAlchemy engine for the paper database.
    concurrently : bool, optional
        Use ``CREATE INDEX CONCURRENTLY``.  Defaults to ``True``.
    skip_extension : bool, optional
        Assume ``pg_trgm`` is installed instead of trying to create it.

    Returns
    -------
    list of str
        DDL statements that were executed, including ``ANALYZE papers``.
    """
    if not is_postgresql(engine):
        return []

    executed: List[str] = []
    connection: "Connection | None" = None
    try:
        assert engine is not None
        connection = engine.connect().execution_options(isolation_level="AUTOCOMMIT")

        trgm_available = skip_extension or _trgm_installed(connection)
        if not trgm_available:
            try:
                executed.extend(ensure_trgm_extension(connection, dry_run=False, skip_extension=False, verbose=False))
                trgm_available = True
            except DatabaseError as exc:
                logger.warning(
                    "Could not create the pg_trgm extension; skipping trigram indexes: %s",
                    exc,
                )

        status = read_index_status(connection, [index.name for index in INDEXES])
        for index in INDEXES:
            if is_trigram_index(index) and not trgm_available:
                continue
            if status.get(index.name, False):
                continue
            if index.name in status:
                statement = drop_statement(index, concurrently)
                connection.exec_driver_sql(statement)
                executed.append(statement)
            statement = create_statement(index, concurrently)
            connection.exec_driver_sql(statement)
            executed.append(statement)

        connection.exec_driver_sql("ANALYZE papers")
        executed.append("ANALYZE papers")
    except Exception as exc:
        logger.warning("Failed to create PostgreSQL search indexes: %s", exc)
    finally:
        if connection is not None:
            connection.close()

    return executed
