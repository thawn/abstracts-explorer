"""Tests for Alembic-based schema migrations."""

from __future__ import annotations

import pytest

from abstracts_explorer.db import (
    DatabaseError,
    current_revision,
    downgrade_to,
    get_status,
    head_revision,
    pending_revisions,
    reset_schema_cache,
    run_migrations,
    stamp_revision,
    verify_schema,
)
from abstracts_explorer.db_models import Base
from abstracts_explorer.plugin import LightweightPaper
from sqlalchemy import inspect


@pytest.fixture
def migrated_db(db_manager):
    """Return a connected manager whose schema is at head."""
    db_manager.connect()
    reset_schema_cache()
    run_migrations(db_manager.engine, db_manager.database_url)
    yield db_manager
    db_manager.close()


class TestRunMigrations:
    def test_fresh_database_reaches_head(self, db_manager):
        db_manager.connect()

        run_migrations(db_manager.engine, db_manager.database_url)

        status = get_status(db_manager.engine, db_manager.database_url)
        assert status.versioned is True
        assert status.current == status.head
        assert status.up_to_date is True
        db_manager.close()

    def test_create_tables_bootstraps_fresh_database(self, db_manager):
        db_manager.create_tables()

        status = get_status(db_manager.engine, db_manager.database_url)
        assert status.up_to_date is True
        db_manager.close()

    def test_preexisting_unversioned_database_is_stamped_without_data_loss(self, db_manager, sample_neurips_data):
        db_manager.connect()
        Base.metadata.create_all(bind=db_manager.engine)
        db_manager._schema_ready = True
        db_manager.add_papers([LightweightPaper(**paper) for paper in sample_neurips_data])
        assert current_revision(db_manager.engine) is None

        db_manager._schema_ready = False
        run_migrations(db_manager.engine, db_manager.database_url)

        assert current_revision(db_manager.engine) == head_revision()
        assert db_manager.get_paper_count() == len(sample_neurips_data)
        db_manager.close()

    def test_run_migrations_is_idempotent(self, migrated_db):
        run_migrations(migrated_db.engine, migrated_db.database_url)
        run_migrations(migrated_db.engine, migrated_db.database_url)

        assert current_revision(migrated_db.engine) == head_revision()


class TestStatus:
    def test_fresh_database_is_unversioned(self, db_manager):
        db_manager.connect()

        status = get_status(db_manager.engine, db_manager.database_url)

        assert status.versioned is False
        assert status.current is None
        assert status.pending == []
        assert status.up_to_date is False
        db_manager.close()

    def test_pending_revisions_empty_at_head(self, migrated_db):
        assert pending_revisions(migrated_db.engine, migrated_db.database_url) == []


class TestVerifySchema:
    def test_unversioned_database_is_rejected(self, db_manager):
        db_manager.connect()
        Base.metadata.create_all(bind=db_manager.engine)

        with pytest.raises(DatabaseError, match="not versioned"):
            verify_schema(db_manager.engine, db_manager.database_url)
        db_manager.close()

    def test_missing_schema_is_rejected(self, db_manager):
        db_manager.connect()

        with pytest.raises(DatabaseError, match="missing"):
            verify_schema(db_manager.engine, db_manager.database_url)
        db_manager.close()

    def test_auto_migrate_disabled_does_not_write(self, db_manager):
        db_manager.connect()

        with pytest.raises(DatabaseError):
            run_migrations(db_manager.engine, db_manager.database_url, auto_migrate=False)

        assert current_revision(db_manager.engine) is None
        db_manager.close()

    def test_read_only_create_tables_rejects_unversioned(self, db_manager):
        db_manager.connect()
        Base.metadata.create_all(bind=db_manager.engine)
        db_manager.read_only = True

        with pytest.raises(DatabaseError, match="not versioned"):
            db_manager.create_tables()
        db_manager.close()


class TestStampAndDowngrade:
    def test_stamp_sets_revision(self, db_manager):
        db_manager.connect()
        Base.metadata.create_all(bind=db_manager.engine)

        head = head_revision()
        assert head is not None
        stamp_revision(db_manager.engine, db_manager.database_url, head)

        assert current_revision(db_manager.engine) == head
        db_manager.close()

    def test_downgrade_to_base_drops_schema(self, migrated_db):
        downgrade_to(migrated_db.engine, migrated_db.database_url, "base")

        assert current_revision(migrated_db.engine) is None
        with migrated_db.engine.connect() as connection:
            assert not inspect(connection).has_table("papers")


class TestPostgresIdentifierLimits:
    """PostgreSQL rejects identifiers longer than 63 characters."""

    def test_model_identifiers_fit_postgres_limit(self):
        from sqlalchemy.dialects import postgresql
        from sqlalchemy.schema import CreateTable

        dialect = postgresql.dialect()
        max_len = dialect.max_identifier_length
        offenders = []

        for table in Base.metadata.sorted_tables:
            if len(table.name) > max_len:
                offenders.append((table.name, len(table.name)))
            for constraint in table.constraints:
                if constraint.name and len(constraint.name) > max_len:
                    offenders.append((constraint.name, len(constraint.name)))
            for index in table.indexes:
                if index.name and len(index.name) > max_len:
                    offenders.append((index.name, len(index.name)))
            str(CreateTable(table).compile(dialect=dialect))

        assert offenders == [], f"Identifiers exceed {max_len} chars: {offenders}"

    def test_migration_identifiers_fit_postgres_limit(self):
        import re
        from pathlib import Path

        versions = Path(__file__).resolve().parent.parent / "src" / "abstracts_explorer"
        versions = versions / "db" / "migrations" / "versions"
        offenders = []

        for path in sorted(versions.glob("*.py")):
            text = path.read_text(encoding="utf-8")
            for match in re.finditer(r'name="([^"]+)"', text):
                name = match.group(1)
                if len(name) > 63:
                    offenders.append((path.name, name, len(name)))

        assert offenders == [], f"Migration identifiers exceed 63 chars: {offenders}"
