"""
Tests for the SQL profiling utilities.
"""

import importlib.util
import json
import sys
from pathlib import Path

import pytest
from sqlalchemy import create_engine, text

from abstracts_explorer.profiling import (
    SqlProfiler,
    explain_statement,
    normalize_sql,
    suppress_profiling,
)

_PROFILE_DB_ACCESS_PATH = Path(__file__).resolve().parents[1] / "scripts" / "profile_db_access.py"


def _load_profile_db_access():
    """Load the profiler script as a module without running main()."""
    spec = importlib.util.spec_from_file_location("profile_db_access", _PROFILE_DB_ACCESS_PATH)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def engine():
    """Create an in-memory SQLite engine with a small table."""
    engine = create_engine("sqlite://")
    with engine.begin() as connection:
        connection.execute(text("CREATE TABLE t (id INTEGER PRIMARY KEY, name TEXT, year INTEGER)"))
        connection.execute(text("INSERT INTO t (name, year) VALUES ('alpha', 2025), ('beta', 2024)"))
    yield engine
    engine.dispose()


class TestNormalizeSql:
    """Tests for normalize_sql()."""

    def test_replaces_string_and_numeric_literals(self):
        """String and numeric literals become parameter placeholders."""
        result = normalize_sql("SELECT * FROM papers WHERE title LIKE '%x%' AND year = 2025")
        assert result == "SELECT * FROM papers WHERE title LIKE ? AND year = ?"

    def test_collapses_in_lists(self):
        """IN-list length does not affect the fingerprint."""
        assert normalize_sql("SELECT * FROM t WHERE id IN (?, ?, ?)") == "SELECT * FROM t WHERE id IN (?)"
        assert normalize_sql("SELECT * FROM t WHERE id IN (?)") == "SELECT * FROM t WHERE id IN (?)"

    def test_replaces_named_and_pyformat_params(self):
        """Named and pyformat bind parameters become placeholders."""
        assert normalize_sql("SELECT * FROM t WHERE a = :param_1") == "SELECT * FROM t WHERE a = ?"
        assert normalize_sql("SELECT * FROM t WHERE a = %(param_1)s") == "SELECT * FROM t WHERE a = ?"

    def test_removes_comments_and_whitespace(self):
        """Comments and repeated whitespace are removed."""
        result = normalize_sql("SELECT  *\nFROM t -- comment\nWHERE a = 1 /* block */")
        assert result == "SELECT * FROM t WHERE a = ?"

    def test_does_not_confuse_cast_syntax(self):
        """PostgreSQL casts are preserved."""
        result = normalize_sql("SELECT a::text FROM t WHERE b = 1")
        assert result == "SELECT a::text FROM t WHERE b = ?"


class TestSqlProfiler:
    """Tests for SqlProfiler recording and aggregation."""

    def test_records_statements_in_a_case(self, engine):
        """Statements executed inside a case are attributed and timed."""
        with SqlProfiler() as profiler:
            with profiler.case("select.one"):
                with engine.connect() as connection:
                    connection.execute(text("SELECT * FROM t WHERE name = :name"), {"name": "alpha"}).all()

        cases = profiler.results()
        assert len(cases) == 1
        stats = cases[0]
        assert stats.label == "select.one"
        assert stats.statement_count == 1
        assert stats.sql_ms >= 0
        assert any("SELECT * FROM t WHERE name = ?" == sql for sql in stats.fingerprint_totals)

    def test_nested_cases_attribute_innermost_label(self, engine):
        """Nested cases expose the inner call while outer totals include it."""
        with SqlProfiler() as profiler:
            with profiler.case("outer"):
                with profiler.case("inner"):
                    with engine.connect() as connection:
                        connection.execute(text("SELECT * FROM t")).all()

        aggregated = {case.label: case for case in profiler.aggregated()}
        assert "outer" in aggregated
        assert "outer > inner" in aggregated
        assert aggregated["outer"].statement_count_mean == 1
        assert aggregated["outer > inner"].statement_count_mean == 1

    def test_detach_stops_recording(self, engine):
        """No statements are recorded after the profiler is detached."""
        with SqlProfiler() as profiler:
            with profiler.case("before"):
                with engine.connect() as connection:
                    connection.execute(text("SELECT * FROM t")).all()
        recorded = len(profiler.results())

        with engine.connect() as connection:
            connection.execute(text("SELECT * FROM t")).all()

        assert len(profiler.results()) == recorded

    def test_measure_repeats_and_aggregates(self, engine):
        """measure() runs the callable the requested number of times."""

        def query() -> None:
            with engine.connect() as connection:
                connection.execute(text("SELECT * FROM t")).all()

        with SqlProfiler() as profiler:
            aggregated = profiler.measure("measure.query", query, runs=3, warmup=1)

        assert aggregated.label == "measure.query"
        assert aggregated.runs == 3
        assert aggregated.statement_count_mean == 1
        assert aggregated.wall_ms_min <= aggregated.wall_ms_median <= aggregated.wall_ms_p95

    def test_measure_excludes_nested_cases(self, engine):
        """Nested cases do not inflate the measured run count."""
        with SqlProfiler() as profiler:

            def query() -> None:
                with profiler.case("inner"):
                    with engine.connect() as connection:
                        connection.execute(text("SELECT * FROM t")).all()

            aggregated = profiler.measure("outer", query, runs=2)

        assert aggregated.label == "outer"
        assert aggregated.runs == 2
        assert aggregated.statement_count_mean == 1

    def test_suppress_profiling_skips_sql(self, engine):
        """Statements inside suppress_profiling are not recorded."""
        with SqlProfiler() as profiler:
            with profiler.case("visible"):
                with engine.connect() as connection:
                    connection.execute(text("SELECT * FROM t")).all()
            with suppress_profiling():
                with profiler.case("hidden"):
                    with engine.connect() as connection:
                        connection.execute(text("SELECT * FROM t")).all()

        cases = {case.label: case for case in profiler.results()}
        assert "visible" in cases
        assert cases["hidden"].statement_count == 0

    def test_to_dict_is_json_serializable(self, engine):
        """The report can be serialized to JSON."""
        with SqlProfiler() as profiler:
            with profiler.case("case"):
                with engine.connect() as connection:
                    connection.execute(text("SELECT * FROM t")).all()

        document = json.loads(json.dumps(profiler.to_dict()))
        assert document["aggregated"][0]["label"] == "case"
        assert document["aggregated"][0]["statement_count_mean"] == 1

    def test_attach_and_detach_are_idempotent(self):
        """Attaching and detaching repeatedly does not raise."""
        profiler = SqlProfiler()
        profiler.attach()
        profiler.attach()
        profiler.detach()
        profiler.detach()

    def test_recorded_sql_parameters_when_enabled(self, engine):
        """Raw SQL and parameters are retained when capture_params is enabled."""
        with SqlProfiler(capture_params=True) as profiler:
            with profiler.case("capture"):
                with engine.connect() as connection:
                    connection.execute(text("SELECT * FROM t WHERE name = :name"), {"name": "alpha"}).all()

        records = profiler.records()
        assert len(records) == 1
        assert records[0].sql is not None
        assert records[0].parameters is not None
        assert "alpha" in str(records[0].parameters)


class TestExplainStatement:
    """Tests for explain_statement()."""

    def test_rejects_non_postgresql(self, engine):
        """EXPLAIN is only supported for PostgreSQL."""
        with pytest.raises(ValueError):
            explain_statement(engine, "SELECT 1")


class TestProfilingSession:
    """Tests for web request profiling."""

    def test_request_profile_records_spans_and_sql(self, engine, tmp_path):
        """A request record contains span categories, SQL fingerprints, and wall time."""
        from abstracts_explorer.profiling import ProfilingSession, profile_span, profiling_enabled

        output = tmp_path / "profile.jsonl"
        session = ProfilingSession(output)
        session.attach()
        try:
            assert profiling_enabled() is True
            profile = session.start_request("POST", "/api/search", query="q=learning", user_agent="pytest")
            with profile_span("chroma.query", "chroma", n_results=10):
                with engine.connect() as connection:
                    connection.execute(text("SELECT * FROM t WHERE name = :name"), {"name": "alpha"}).all()
            session.finish_request(profile, 200)
        finally:
            session.detach()

        assert profiling_enabled() is False
        record = json.loads(output.read_text(encoding="utf-8").strip())
        assert record["method"] == "POST"
        assert record["path"] == "/api/search"
        assert record["status"] == 200
        assert record["wall_ms"] >= 0
        assert record["categories_ms"]["sql"] >= 0
        assert record["categories_ms"]["chroma"] >= 0
        assert record["sql"]["count"] == 1
        assert any("SELECT * FROM t WHERE name = ?" in item["sql"] for item in record["sql"]["top"])
        assert any(span["name"] == "chroma.query" for span in record["spans"])

    def test_profile_span_is_noop_without_session(self):
        """profile_span works when profiling is disabled."""
        from abstracts_explorer.profiling import profile_span

        with profile_span("noop", "other", value=1):
            pass


class TestProfileDbAccessScript:
    """Tests for the profile_db_access.py benchmark cases."""

    def test_default_orcid_constant(self):
        """The profiler uses the documented default ORCID iD."""
        script = _load_profile_db_access()
        assert script.DEFAULT_ORCID == "0000-0002-2315-9247"

    def test_mcp_cases_includes_orcid_case(self):
        """The ORCID tool is profiled with max_terms=15 and an LLM requirement."""
        script = _load_profile_db_access()
        scope = script.Scope(conference="NeurIPS", year=2025, topic="transformers")

        cases = {
            label: (tool_name, arguments, requirements)
            for label, tool_name, arguments, requirements in script.mcp_cases(scope)
        }

        tool_name, arguments, requirements = cases["mcp:suggest_search_terms_from_orcid"]
        assert tool_name == "suggest_search_terms_from_orcid"
        assert arguments == {"orcid": script.DEFAULT_ORCID, "max_terms": 15}
        assert requirements == {"llm"}

    def test_mcp_cases_is_memoized(self):
        """Repeated calls for the same scope return the same cached list."""
        script = _load_profile_db_access()
        scope = script.Scope(conference="NeurIPS", year=2025, topic="transformers")

        assert script.mcp_cases(scope) is script.mcp_cases(scope)

    def test_mcp_cases_rebuilds_for_different_scope(self):
        """A different scope produces a fresh list."""
        script = _load_profile_db_access()
        first = script.Scope(conference="NeurIPS", year=2025, topic="transformers")
        second = script.Scope(conference="ICLR", year=2024, topic="diffusion")

        assert script.mcp_cases(first) is not script.mcp_cases(second)
