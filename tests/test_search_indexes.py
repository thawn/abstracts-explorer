"""
Tests for PostgreSQL search index helpers.
"""

from __future__ import annotations

from typing import Any, List, Optional, Tuple
from unittest.mock import MagicMock, Mock

from abstracts_explorer.db.search_indexes import (
    INDEXES,
    IndexDefinition,
    create_statement,
    drop_statement,
    ensure_pg_search_indexes,
    is_postgresql,
    is_trigram_index,
    missing_pg_search_indexes,
)


def make_engine(
    *,
    dialect: str = "postgresql",
    installed: Any = 1,
    status: Optional[List[Tuple[str, bool]]] = None,
) -> Tuple[MagicMock, MagicMock]:
    """Build a mocked engine and autocommit connection."""
    engine = Mock()
    engine.dialect.name = dialect

    connection = MagicMock()
    connection.execute.return_value = status or []
    connection.scalar.return_value = installed
    connection.execution_options.return_value = connection
    engine.connect.return_value = connection
    return engine, connection


class TestStatements:
    def test_create_statement_concurrent(self):
        index = INDEXES[0]
        assert create_statement(index) == (f"CREATE INDEX CONCURRENTLY IF NOT EXISTS {index.name} ON {index.target}")

    def test_create_statement_blocking(self):
        index = INDEXES[0]
        assert create_statement(index, concurrently=False) == (
            f"CREATE INDEX IF NOT EXISTS {index.name} ON {index.target}"
        )

    def test_drop_statement_concurrent(self):
        index = INDEXES[0]
        assert drop_statement(index) == f"DROP INDEX CONCURRENTLY IF EXISTS {index.name}"

    def test_drop_statement_blocking(self):
        index = INDEXES[0]
        assert drop_statement(index, concurrently=False) == f"DROP INDEX IF EXISTS {index.name}"


class TestDialectHelpers:
    def test_is_postgresql_none(self):
        assert is_postgresql(None) is False

    def test_is_postgresql_sqlite(self):
        engine, _ = make_engine(dialect="sqlite")
        assert is_postgresql(engine) is False

    def test_is_postgresql_true(self):
        engine, _ = make_engine(dialect="postgresql")
        assert is_postgresql(engine) is True

    def test_is_trigram_index(self):
        assert is_trigram_index(IndexDefinition("ix", "papers USING gin (title gin_trgm_ops)"))
        assert not is_trigram_index(IndexDefinition("ix", "papers (conference, year)"))


class TestMissingIndexes:
    def test_non_postgresql_returns_empty(self):
        engine, connection = make_engine(dialect="sqlite")
        assert missing_pg_search_indexes(engine) == []
        engine.connect.assert_not_called()

    def test_none_returns_empty(self):
        assert missing_pg_search_indexes(None) == []

    def test_missing_and_invalid_are_reported(self):
        present = (INDEXES[0].name, True)
        invalid = (INDEXES[1].name, False)
        engine, _ = make_engine(status=[present, invalid])

        missing = missing_pg_search_indexes(engine)

        assert INDEXES[0].name not in missing
        assert INDEXES[1].name in missing
        assert len(missing) == len(INDEXES) - 1

    def test_all_valid_returns_empty(self):
        status = [(index.name, True) for index in INDEXES]
        engine, _ = make_engine(status=status)
        assert missing_pg_search_indexes(engine) == []

    def test_read_error_is_non_fatal(self):
        engine, connection = make_engine()
        connection.execute.side_effect = RuntimeError("boom")
        assert missing_pg_search_indexes(engine) == []


class TestEnsureIndexes:
    def test_non_postgresql_is_noop(self):
        engine, _ = make_engine(dialect="sqlite")
        assert ensure_pg_search_indexes(engine) == []
        engine.connect.assert_not_called()

    def test_none_is_noop(self):
        assert ensure_pg_search_indexes(None) == []

    def test_creates_all_indexes_and_analyzes(self):
        engine, connection = make_engine(status=[])

        statements = ensure_pg_search_indexes(engine)

        assert len(statements) == len(INDEXES) + 1
        assert statements[-1] == "ANALYZE papers"
        assert all("CONCURRENTLY" in statement for statement in statements[:-1])
        assert connection.exec_driver_sql.call_count == len(INDEXES) + 1

    def test_creates_extension_when_missing(self):
        engine, connection = make_engine(installed=None, status=[])

        statements = ensure_pg_search_indexes(engine)

        assert statements[0] == "CREATE EXTENSION IF NOT EXISTS pg_trgm"
        assert connection.exec_driver_sql.call_args_list[0].args[0] == statements[0]

    def test_skips_extension_when_present(self):
        engine, connection = make_engine(installed=1, status=[])

        statements = ensure_pg_search_indexes(engine)

        assert not any("CREATE EXTENSION" in statement for statement in statements)
        assert connection.exec_driver_sql.call_args_list[0].args[0].startswith("CREATE INDEX")

    def test_skip_extension_does_not_query_extension(self):
        engine, connection = make_engine(installed=None, status=[])

        statements = ensure_pg_search_indexes(engine, skip_extension=True)

        connection.scalar.assert_not_called()
        assert not any("CREATE EXTENSION" in statement for statement in statements)

    def test_extension_failure_skips_trigram_but_creates_composites(self):
        engine, connection = make_engine(installed=None, status=[])

        def exec_side_effect(statement: str) -> None:
            if "CREATE EXTENSION" in statement:
                raise RuntimeError("no privilege")

        connection.exec_driver_sql.side_effect = exec_side_effect

        statements = ensure_pg_search_indexes(engine)

        assert not any("gin_trgm_ops" in statement for statement in statements)
        assert any("ix_papers_conference_year" in statement for statement in statements)
        assert any("ix_papers_conference_year_session" in statement for statement in statements)
        assert statements[-1] == "ANALYZE papers"

    def test_valid_indexes_only_analyze(self):
        status = [(index.name, True) for index in INDEXES]
        engine, connection = make_engine(status=status)

        statements = ensure_pg_search_indexes(engine)

        assert statements == ["ANALYZE papers"]
        assert connection.exec_driver_sql.call_count == 1

    def test_invalid_index_is_dropped_and_recreated(self):
        index = INDEXES[-1]
        engine, connection = make_engine(status=[(index.name, False)])

        statements = ensure_pg_search_indexes(engine)

        assert drop_statement(index) in statements
        assert create_statement(index) in statements
        assert statements[-1] == "ANALYZE papers"

    def test_operation_error_is_non_fatal(self):
        engine, connection = make_engine(status=[])
        connection.exec_driver_sql.side_effect = RuntimeError("boom")

        assert isinstance(ensure_pg_search_indexes(engine), list)
