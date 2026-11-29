"""
Programmatic Alembic migration runner.

The runner builds an :class:`alembic.config.Config` in memory, resolves the
packaged migration scripts, and executes Alembic commands against an existing
SQLAlchemy engine.  A migration lock serializes concurrent runs: a PostgreSQL
advisory lock for PostgreSQL and a file lock for file-backed SQLite.
"""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Iterator, Optional

from alembic import command
from alembic.config import Config
from alembic.script import ScriptDirectory
from filelock import FileLock
from sqlalchemy import inspect
from sqlalchemy.engine import Engine, make_url
from sqlalchemy.exc import IntegrityError, OperationalError, ProgrammingError

from abstracts_explorer.db.errors import DatabaseError
from abstracts_explorer.db_models import Base

MIGRATIONS_DIR = Path(__file__).resolve().parent
ALEMBIC_VERSION_TABLE = "alembic_version"
PAPERS_TABLE = "papers"
MIGRATION_LOCK_NAME = "abstracts_explorer_migrations"


@dataclass(frozen=True)
class MigrationStatus:
    """
    Current migration state of a database.

    Attributes
    ----------
    current : str or None
        Revision recorded in the database, or ``None`` when unversioned.
    head : str or None
        Latest revision known to the packaged migration scripts.
    pending : list of str
        Revisions that would run next, oldest first.
    versioned : bool
        Whether the database has an ``alembic_version`` table.
    """

    current: Optional[str]
    head: Optional[str]
    pending: list[str]
    versioned: bool

    @property
    def up_to_date(self) -> bool:
        """Return whether the database is at the head revision."""
        return self.versioned and self.current == self.head


def build_config(database_url: str) -> Config:
    """
    Build an in-memory Alembic configuration.

    Parameters
    ----------
    database_url : str
        SQLAlchemy database URL used for offline SQL rendering and for the
        fallback engine built by ``env.py`` when no connection is supplied.

    Returns
    -------
    alembic.config.Config
        Configuration pointing at the packaged migration scripts.
    """
    config = Config()
    config.set_main_option("script_location", str(MIGRATIONS_DIR))
    config.set_main_option("sqlalchemy.url", database_url.replace("%", "%%"))
    config.attributes["connection"] = None
    return config


def _script_directory(config: Config) -> ScriptDirectory:
    """Return the migration script directory for *config*."""
    return ScriptDirectory.from_config(config)


def head_revision(database_url: str = "sqlite://") -> Optional[str]:
    """
    Return the head revision of the packaged migration scripts.

    Parameters
    ----------
    database_url : str, optional
        Unused database URL kept for API symmetry, by default ``"sqlite://"``.

    Returns
    -------
    str or None
        Head revision identifier.
    """
    return _script_directory(build_config(database_url)).get_current_head()


def _has_table(engine: Engine, name: str) -> bool:
    """Return whether *engine*'s database contains a table called *name*."""
    with engine.connect() as connection:
        return inspect(connection).has_table(name)


def current_revision(engine: Engine) -> Optional[str]:
    """
    Return the revision recorded in the database.

    Parameters
    ----------
    engine : sqlalchemy.engine.Engine
        Connected engine.

    Returns
    -------
    str or None
        Stored revision, or ``None`` when the database is unversioned.
    """
    if not _has_table(engine, ALEMBIC_VERSION_TABLE):
        return None
    with engine.connect() as connection:
        row = connection.exec_driver_sql(f"SELECT version_num FROM {ALEMBIC_VERSION_TABLE}").fetchone()
    return str(row[0]) if row is not None else None


def pending_revisions(engine: Engine, database_url: str = "sqlite://") -> list[str]:
    """
    Return the revisions that would be applied next.

    Parameters
    ----------
    engine : sqlalchemy.engine.Engine
        Connected engine.
    database_url : str, optional
        Database URL used to build the Alembic configuration.

    Returns
    -------
    list of str
        Pending revision identifiers, oldest first.
    """
    current = current_revision(engine)
    if current is None:
        return []
    scripts = _script_directory(build_config(database_url))
    return [
        revision.revision for revision in scripts.iterate_revisions("head", current) if revision.revision != current
    ]


def get_status(engine: Engine, database_url: str = "sqlite://") -> MigrationStatus:
    """
    Return the migration status for *engine*.

    Parameters
    ----------
    engine : sqlalchemy.engine.Engine
        Connected engine.
    database_url : str, optional
        Database URL used to build the Alembic configuration.

    Returns
    -------
    MigrationStatus
        Current, head, and pending revision information.
    """
    versioned = _has_table(engine, ALEMBIC_VERSION_TABLE)
    current = current_revision(engine) if versioned else None
    head = head_revision(database_url)
    pending = pending_revisions(engine, database_url) if versioned else []
    return MigrationStatus(current=current, head=head, pending=pending, versioned=versioned)


def _sqlite_path(database_url: str) -> Optional[Path]:
    """Return the SQLite database file path, or ``None`` for in-memory DBs."""
    database = make_url(database_url).database
    if not database or database == ":memory:":
        return None
    return Path(database)


@contextmanager
def _migration_lock(engine: Engine, database_url: str) -> Iterator[None]:
    """
    Serialize migration runs across processes.

    PostgreSQL uses a session-level advisory lock held on a dedicated
    connection.  File-backed SQLite uses a sibling ``.migrate.lock`` file.
    Other backends and in-memory SQLite run without an external lock.

    Parameters
    ----------
    engine : sqlalchemy.engine.Engine
        Connected engine.
    database_url : str
        Database URL used to locate the SQLite file.

    Yields
    ------
    None
        While the lock is held.
    """
    dialect = engine.dialect.name
    if dialect == "postgresql":
        with engine.connect() as lock_connection:
            lock_connection.exec_driver_sql(f"SELECT pg_advisory_lock(hashtext('{MIGRATION_LOCK_NAME}'))")
            try:
                yield
            finally:
                lock_connection.exec_driver_sql(f"SELECT pg_advisory_unlock(hashtext('{MIGRATION_LOCK_NAME}'))")
                lock_connection.commit()
        return

    path = _sqlite_path(database_url) if dialect == "sqlite" else None
    if path is None:
        yield
        return

    with FileLock(str(path) + ".migrate.lock"):
        yield


def _execute(config: Config, engine: Engine, action: Callable[[], None]) -> None:
    """
    Execute *action* with an Alembic connection bound to *engine*.

    Parameters
    ----------
    config : alembic.config.Config
        Alembic configuration.
    engine : sqlalchemy.engine.Engine
        Connected engine.
    action : callable
        Alembic command to execute.
    """
    with engine.connect() as connection:
        config.attributes["connection"] = connection
        try:
            action()
            if connection.in_transaction():
                connection.commit()
        finally:
            config.attributes["connection"] = None


def _is_duplicate_schema_error(exc: Exception) -> bool:
    """Return whether *exc* means the schema objects already exist."""
    orig = getattr(exc, "orig", None)
    sqlstate = getattr(orig, "sqlstate", None) or getattr(orig, "pgcode", None)
    if sqlstate in {"42P07", "42710"}:
        return True
    if sqlstate == "23505":
        diag = getattr(orig, "diag", None)
        constraint = getattr(diag, "constraint_name", None) if diag is not None else None
        return constraint == "pg_type_typname_nsp_index"
    return "already exists" in str(exc).lower()


def _create_initial_schema(engine: Engine) -> None:
    """Create the current schema for an empty database."""
    try:
        Base.metadata.create_all(bind=engine, checkfirst=True)
    except (OperationalError, ProgrammingError, IntegrityError) as exc:
        if not _is_duplicate_schema_error(exc):
            raise


def verify_schema(engine: Engine, database_url: str) -> None:
    """
    Verify that the database is versioned and at the head revision.

    Parameters
    ----------
    engine : sqlalchemy.engine.Engine
        Connected engine.
    database_url : str
        Database URL used to build the Alembic configuration.

    Raises
    ------
    DatabaseError
        If the schema is missing, unversioned, or out of date.
    """
    if not _has_table(engine, PAPERS_TABLE):
        raise DatabaseError("Database schema is missing. Run 'abstracts-explorer db migrate' or enable AUTO_MIGRATE.")
    status = get_status(engine, database_url)
    if not status.versioned:
        raise DatabaseError(
            "Database schema is not versioned. Run 'abstracts-explorer db migrate' or enable AUTO_MIGRATE."
        )
    if not status.up_to_date:
        raise DatabaseError(
            "Database schema is out of date "
            f"(current revision {status.current or 'none'}, required {status.head}). "
            "Run 'abstracts-explorer db migrate' or enable AUTO_MIGRATE."
        )


def run_migrations(engine: Engine, database_url: str, *, auto_migrate: bool = True) -> None:
    """
    Bring the database schema up to date.

    A fresh database is created from the current models and stamped at the
    head revision.  An existing unversioned database is stamped at the head
    revision (pre-existing databases are assumed to match the baseline).

    Parameters
    ----------
    engine : sqlalchemy.engine.Engine
        Connected engine.
    database_url : str
        Database URL used to build the Alembic configuration.
    auto_migrate : bool, optional
        When ``False``, only verify that the schema is at head and never write,
        by default ``True``.

    Raises
    ------
    DatabaseError
        If the schema cannot be migrated or verification fails.
    """
    config = build_config(database_url)
    with _migration_lock(engine, database_url):
        if not auto_migrate:
            verify_schema(engine, database_url)
            return

        if not _has_table(engine, ALEMBIC_VERSION_TABLE):
            if not _has_table(engine, PAPERS_TABLE):
                _create_initial_schema(engine)
            _execute(config, engine, lambda: command.stamp(config, "head"))

        _execute(config, engine, lambda: command.upgrade(config, "head"))


def stamp_revision(engine: Engine, database_url: str, revision: str) -> None:
    """
    Stamp the database with *revision* without running migrations.

    Parameters
    ----------
    engine : sqlalchemy.engine.Engine
        Connected engine.
    database_url : str
        Database URL used to build the Alembic configuration.
    revision : str
        Target revision identifier.
    """
    config = build_config(database_url)
    with _migration_lock(engine, database_url):
        _execute(config, engine, lambda: command.stamp(config, revision))


def downgrade_to(engine: Engine, database_url: str, revision: str) -> None:
    """
    Downgrade the database to *revision*.

    Downgrades are potentially destructive: revision ``downgrade()`` functions
    may drop columns or tables and cannot restore lost data.

    Parameters
    ----------
    engine : sqlalchemy.engine.Engine
        Connected engine.
    database_url : str
        Database URL used to build the Alembic configuration.
    revision : str
        Target revision identifier (for example ``"-1"`` or ``"base"``).
    """
    config = build_config(database_url)
    with _migration_lock(engine, database_url):
        _execute(config, engine, lambda: command.downgrade(config, revision))


def dry_run_sql(database_url: str, *, downgrade: Optional[str] = None) -> None:
    """
    Print the SQL that a migration run would execute.

    Parameters
    ----------
    database_url : str
        Database URL used to build the Alembic configuration.
    downgrade : str, optional
        Target revision when rendering a downgrade instead of an upgrade.
    """
    config = build_config(database_url)
    if downgrade is not None:
        command.downgrade(config, downgrade, sql=True)
    else:
        command.upgrade(config, "head", sql=True)
