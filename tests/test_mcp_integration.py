"""Integration contract tests for MCP tools and dispatch."""

from __future__ import annotations

import json
import re
from types import SimpleNamespace
from unittest.mock import patch

import pytest

from abstracts_explorer.clustering import ClusteringError
from abstracts_explorer.config import get_config
from abstracts_explorer.db import DatabaseManager
from abstracts_explorer.embeddings import EmbeddingsManager
from abstracts_explorer.mcp import close_mcp_resources
from abstracts_explorer.mcp.errors import ClusterAnalysisError, ToolError
from abstracts_explorer.mcp_tools import TOOL_SPECS, execute_mcp_tool, format_tool_result_for_llm
from abstracts_explorer.orcid import OrcidError
from abstracts_explorer.plugin import LightweightPaper
from tests.conftest import get_env_test_path, set_test_db
from tests.helpers import seed_clustering_cache

pytestmark = pytest.mark.integration


class _FakeOpenAI:
    """Deterministic OpenAI-compatible client for MCP integration tests."""

    def __init__(self, *args, **kwargs):
        self.models = SimpleNamespace(list=lambda: SimpleNamespace(data=[]))
        self.embeddings = SimpleNamespace(create=self._create_embeddings)
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create_chat))

    def _create_embeddings(self, *, model, input, **kwargs):
        texts = [input] if isinstance(input, str) else list(input)
        return SimpleNamespace(
            data=[
                SimpleNamespace(embedding=[float((index % 5) + 1)] + [0.1] * 31, index=index)
                for index, _ in enumerate(texts)
            ]
        )

    def _create_chat(self, *, model, messages, **kwargs):
        return SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content="Label: Test\nDescription: Test topic."))]
        )


@pytest.fixture
def mcp_env(tmp_path, monkeypatch):
    """Create an isolated database, embedding collection, and clustering cache."""
    papers = [
        LightweightPaper(
            title="Attention Is All You Need",
            authors=["Ashish Vaswani"],
            abstract="Transformers use attention mechanisms for sequence modeling.",
            session="Oral Session 1",
            poster_position="O1",
            year=2025,
            conference="NeurIPS",
            keywords=["attention", "transformer"],
        ),
        LightweightPaper(
            title="Graph Neural Networks for Molecules",
            authors=["Jane Doe"],
            abstract="Graph neural networks learn molecular representations.",
            session="Poster Session 2",
            poster_position="P1",
            year=2025,
            conference="NeurIPS",
            keywords=["graph", "molecules"],
        ),
        LightweightPaper(
            title="Scaling Laws for Language Models",
            authors=["John Smith"],
            abstract="We study scaling laws for large language models.",
            session="Poster Session 3",
            poster_position="P2",
            year=2025,
            conference="ICLR",
            keywords=["scaling", "language models"],
        ),
    ]

    set_test_db(str(tmp_path / "papers.db"))
    monkeypatch.setenv("PAPER_DB", str(tmp_path / "papers.db"))
    monkeypatch.setenv("EMBEDDING_DB", str(tmp_path / "chroma"))
    monkeypatch.setenv("COLLECTION_NAME", "mcp_integration")
    monkeypatch.setenv("EMBEDDING_MODEL", "test-embedding")
    monkeypatch.setenv("LLM_BACKEND_URL", "http://localhost:1234")
    monkeypatch.setenv("READ_ONLY", "0")
    config = get_config(reload=True, env_path=get_env_test_path())

    close_mcp_resources(force=True)
    try:
        with patch("abstracts_explorer.embeddings.models.OpenAI", _FakeOpenAI):
            database = DatabaseManager()
            database.create_tables()
            database.add_papers(papers)

            embeddings = EmbeddingsManager(collection_name=config.collection_name)
            embeddings.create_collection(reset=True)
            for paper in database.find_papers():
                embeddings.add_paper(paper)

            seed_clustering_cache(
                database,
                embeddings,
                config.collection_name,
                (
                    (None, None),
                    ("NeurIPS", 2025),
                    ("ICLR", 2025),
                ),
            )
            database.close()

            with patch("abstracts_explorer.embeddings.models.OpenAI", _FakeOpenAI):
                yield config
    finally:
        close_mcp_resources(force=True)
        try:
            get_config(reload=True, env_path=get_env_test_path())
        except Exception:
            pass


class TestToolRegistryContract:
    """The MCP tool registry is the single source of tool metadata."""

    def test_tool_spec_entries_are_complete(self):
        for name, spec in TOOL_SPECS.items():
            assert spec.name == name
            assert callable(spec.func)
            assert isinstance(spec.rules, tuple)
            assert spec.description
            assert spec.example
            assert callable(spec.formatter)

    def test_tool_names_match_public_exports_and_cli_help(self, capsys):
        from abstracts_explorer.cli.servers import mcp_server_command
        from abstracts_explorer.mcp import _TOOL_EXPORTS

        # analyze_cluster_topics is an exported utility, not an LLM-facing tool.
        assert set(TOOL_SPECS) == set(_TOOL_EXPORTS) - {"analyze_cluster_topics"}

        with patch("abstracts_explorer.cli.servers.run_mcp_server"):
            mcp_server_command(SimpleNamespace(host="127.0.0.1", port=8000, transport="stdio"))

        output = capsys.readouterr().out
        cli_tools = set(re.findall(r"^\s*-\s+([a-z_]+):", output, flags=re.MULTILINE))
        assert cli_tools == set(TOOL_SPECS)


class TestToolAliasIntegration:
    """LLM argument aliases normalize without accepting arbitrary keys."""

    def test_search_alias_normalization(self, mcp_env):
        raw = execute_mcp_tool(
            "search_papers",
            {"topic": "attention", "conference": "NeurIPS", "year": 2025, "n_results": 2},
        )
        data = json.loads(raw)

        assert "error" not in data
        assert data["papers"]
        assert all(paper["conference"] == "NeurIPS" for paper in data["papers"])

    def test_conference_and_years_alias_normalization(self, mcp_env):
        raw = execute_mcp_tool(
            "get_conference_topics",
            {"conference": ["NeurIPS"], "year": [2025]},
        )
        data = json.loads(raw)

        assert "error" not in data
        assert [item["conference"] for item in data["conference_results"]] == ["NeurIPS"]

    def test_paper_id_alias_normalization(self, mcp_env):
        with DatabaseManager() as database:
            paper_uid = database.find_papers({"title": {"$contains": "Attention Is All You Need"}})[0]["uid"]

        raw = execute_mcp_tool("get_paper_details", {"paper_ids": [paper_uid]})
        data = json.loads(raw)

        assert "error" not in data
        assert data["papers_found"] == 1

    def test_unknown_keys_are_dropped_and_logged(self, mcp_env, caplog):
        raw = execute_mcp_tool(
            "get_conference_topics",
            {"conferences": ["NeurIPS"], "years": [2025], "made_up_key": "value"},
        )

        assert "error" not in json.loads(raw)
        assert "Ignoring unknown argument 'made_up_key'" in caplog.text

    def test_unknown_tool_returns_shared_error_and_logs(self, caplog):
        raw = execute_mcp_tool("does_not_exist", {})

        data = json.loads(raw)
        assert "Unknown MCP tool" in data["error"]
        assert "Unknown MCP tool requested" in caplog.text


class TestToolFormattingIntegration:
    """Tool results format consistently for LLM consumption."""

    def test_single_and_multi_conference_envelopes(self, mcp_env):
        single = execute_mcp_tool("get_conference_topics", {"conferences": ["NeurIPS"], "years": [2025]})
        single_data = json.loads(single)
        assert len(single_data["conference_results"]) == 1

        multi = execute_mcp_tool(
            "get_conference_topics",
            {"conferences": ["NeurIPS", "ICLR"], "years": [2025]},
        )
        multi_data = json.loads(multi)
        assert [item["conference"] for item in multi_data["conference_results"]] == ["NeurIPS", "ICLR"]

        formatted_single = format_tool_result_for_llm("get_conference_topics", single)
        formatted_multi = format_tool_result_for_llm("get_conference_topics", multi)
        assert "Conference Topics for NeurIPS" in formatted_single
        assert "unknown (0 papers, 0 topics)" not in formatted_single
        assert "Conference Topics for NeurIPS" in formatted_multi
        assert "Conference Topics for ICLR" in formatted_multi
        assert "unknown (0 papers, 0 topics)" not in formatted_multi

    def test_shared_error_format_without_double_wrapping(self, mcp_env):
        raw = execute_mcp_tool("get_conference_topics", {"conferences": ["MissingConf"]})
        formatted = format_tool_result_for_llm("get_conference_topics", raw)

        assert formatted.startswith("Tool execution failed:")
        assert "Tool execution failed: Tool execution failed:" not in formatted

    def test_non_json_results_are_returned_unchanged(self):
        assert format_tool_result_for_llm("get_conference_topics", "plain text") == "plain text"


class TestClusteringToolIntegration:
    """Clustering tools use the seeded cache and report truncation."""

    def test_conference_topics_uses_cached_hierarchy(self, mcp_env):
        data = json.loads(execute_mcp_tool("get_conference_topics", {"conferences": ["NeurIPS"], "years": [2025]}))

        conference = data["conference_results"][0]
        assert conference["total_papers"] == 3
        assert conference["n_topics"] >= 1
        assert conference["topics"]
        assert conference["topic_sizes"]
        assert "hierarchy_level" in conference

    def test_missing_cache_returns_tool_error(self, mcp_env):
        data = json.loads(execute_mcp_tool("get_conference_topics", {"conferences": ["MissingConf"]}))

        assert "No pre-computed clustering data" in data["error"]

    def test_visualization_reports_no_truncation_below_cap(self, mcp_env):
        data = json.loads(
            execute_mcp_tool("get_cluster_visualization", {"conferences": ["NeurIPS"], "years": [2025]})
        )

        assert data["truncated"] is False
        assert data["n_points"] == data["total_points"] == len(data["points"])

    def test_visualization_reports_truncation_above_cap(self, mcp_env):
        with patch("abstracts_explorer.mcp.tools.visualization.MAX_VISUALIZATION_POINTS", 2):
            data = json.loads(
                execute_mcp_tool("get_cluster_visualization", {"conferences": ["NeurIPS"], "years": [2025]})
            )

        assert data["truncated"] is True
        assert data["total_points"] > len(data["points"])
        assert data["n_points"] == data["total_points"]


class TestToolErrorTaxonomy:
    """Tool errors share one machine-readable envelope."""

    @pytest.mark.parametrize(
        ("tool_name", "patch_target", "exc"),
        [
            ("search_papers", "abstracts_explorer.mcp_tools.search_papers", ClusteringError("cluster boom")),
            (
                "suggest_search_terms_from_orcid",
                "abstracts_explorer.mcp_tools.suggest_search_terms_from_orcid",
                OrcidError("orcid boom"),
            ),
            ("get_topic_evolution", "abstracts_explorer.mcp_tools.get_topic_evolution", ValueError("value boom")),
            (
                "analyze_topic_relevance",
                "abstracts_explorer.mcp_tools.analyze_topic_relevance",
                TypeError("type boom"),
            ),
            (
                "get_cluster_visualization",
                "abstracts_explorer.mcp_tools.get_cluster_visualization",
                RuntimeError("unexpected boom"),
            ),
        ],
    )
    def test_execute_maps_failures_to_error_envelope(self, tool_name, patch_target, exc):
        with patch(patch_target, side_effect=exc):
            data = json.loads(execute_mcp_tool(tool_name, {}))

        assert isinstance(data.get("error"), str)
        assert data["error"]

    def test_cluster_analysis_error_is_tool_error(self):
        assert issubclass(ClusterAnalysisError, ToolError)

    def test_from_exception_preserves_and_maps(self):
        existing = ToolError("existing")
        assert ToolError.from_exception(existing, "ctx") is existing
        assert str(ToolError.from_exception(ValueError("bad value"), "ctx")) == "bad value"
        assert ToolError.from_exception(TypeError("bad type"), "ctx").args[0] == "bad type"

        hidden = ToolError.from_exception(RuntimeError("secret details"), "Operation failed")
        assert str(hidden) == "Operation failed; check server logs for details."
        assert "secret details" not in str(hidden)
