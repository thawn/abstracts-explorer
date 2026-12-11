"""
Tests for MCP Tools Integration Module.

Tests the integration between MCP clustering tools and RAG chat,
including tool execution, argument normalization, and result formatting.
"""

import json
from typing import Any
from unittest.mock import patch, Mock

from abstracts_explorer.mcp_tools import (
    execute_mcp_tool,
    format_tool_result_for_llm,
    abbreviate_result,
    _format_conference_topics_result,
    _format_topic_evolution_result,
    _format_search_papers_result,
    _format_visualization_result,
    _format_paper_details_result,
    _normalize_args,
    TOOL_SPECS,
    _filter_unknown_kwargs,
    _format_suggest_search_terms_from_orcid_result,
)


def _normalize_search_papers_args(arguments):
    """Test convenience wrapper for the search-papers rule set."""
    return _normalize_args(arguments, TOOL_SPECS["search_papers"].rules)


def _normalize_get_topic_evolution_args(arguments):
    """Test convenience wrapper for the topic-evolution rule set."""
    return _normalize_args(arguments, TOOL_SPECS["get_topic_evolution"].rules)


def _normalize_analyze_topic_relevance_args(arguments):
    """Test convenience wrapper for the topic-relevance rule set."""
    return _normalize_args(arguments, TOOL_SPECS["analyze_topic_relevance"].rules)


def _normalize_get_paper_details_args(arguments):
    """Test convenience wrapper for the paper-details rule set."""
    return _normalize_args(arguments, TOOL_SPECS["get_paper_details"].rules)


def _normalize_interesting_paper_tool_args(arguments, array_conference=True):
    """Test convenience wrapper for the interesting-paper rule sets."""
    name = "recommend_related_papers" if array_conference else "summarize_interesting_papers"
    return _normalize_args(arguments, TOOL_SPECS[name].rules)


def test_execute_mcp_tool_cluster_topics():
    """Test executing get_conference_topics tool."""
    with patch("abstracts_explorer.mcp_tools.get_conference_topics") as mock_tool:
        mock_result = json.dumps({"n_topics": 5, "total_papers": 100, "topics": []})
        mock_tool.return_value = mock_result

        result = execute_mcp_tool("get_conference_topics", {"conferences": ["NeurIPS"]})

        assert result == mock_result
        mock_tool.assert_called_once_with(conferences=["NeurIPS"])


def test_execute_mcp_tool_topic_evolution():
    """Test executing get_topic_evolution tool."""
    with patch("abstracts_explorer.mcp_tools.get_topic_evolution") as mock_tool:
        mock_result = json.dumps(
            {"topic": "transformers", "conference_data": {"NeurIPS": {"year_counts": {"2023": 10}}}}
        )
        mock_tool.return_value = mock_result

        result = execute_mcp_tool(
            "get_topic_evolution", {"topic_keywords": "transformers", "conferences": ["NeurIPS"]}
        )

        assert result == mock_result
        mock_tool.assert_called_once_with(topic_keywords="transformers", conferences=["NeurIPS"])


def test_execute_mcp_tool_recent_developments():
    """Test executing search_papers tool."""
    with patch("abstracts_explorer.mcp_tools.search_papers") as mock_tool:
        mock_result = json.dumps({"topic": "LLMs", "papers": [{"title": "Paper 1", "year": 2024}]})
        mock_tool.return_value = mock_result

        result = execute_mcp_tool("search_papers", {"topic_keywords": "LLMs", "n_years": 2})

        assert result == mock_result
        mock_tool.assert_called_once_with(topic_keywords="LLMs", n_years=2)


def test_execute_mcp_tool_unknown():
    """Test executing unknown tool raises error."""
    result = execute_mcp_tool("unknown_tool", {})

    # Should return error JSON
    result_data = json.loads(result)
    assert "error" in result_data
    assert "Unknown MCP tool" in result_data["error"]


def test_execute_mcp_tool_exception_handling():
    """Test that tool execution exceptions are caught and returned as JSON."""
    with patch("abstracts_explorer.mcp_tools.get_conference_topics") as mock_tool:
        mock_tool.side_effect = Exception("Database connection failed")

        result = execute_mcp_tool("get_conference_topics", {})

        result_data = json.loads(result)
        assert "error" in result_data
        assert "Tool execution failed" in result_data["error"]


def test_format_conference_topics_result():
    """Test formatting conference topics result for LLM."""
    data = {
        "conference": "NeurIPS",
        "n_topics": 3,
        "total_papers": 150,
        "topics": [
            {
                "topic": "Papers study transformer architectures and attention.",
                "label": "Transformers",
                "paper_count": 60,
                "keywords": ["reinforcement learning", "policy"],
            },
            {
                "topic": "Attention Mechanisms",
                "paper_count": 50,
                "keywords": ["transformer", "attention"],
            },
        ],
    }

    result = _format_conference_topics_result(data)

    assert "Conference Topics for NeurIPS" in result
    assert "150 papers" in result
    assert "3 topics" in result
    assert "Transformers" in result
    assert "Papers study transformer architectures and attention." in result
    assert "Label: Transformers" in result
    assert "60 papers" in result
    assert "reinforcement learning" in result
    assert "Attention Mechanisms" in result
    assert "50 papers" in result


def test_format_conference_topics_result_multiple_conferences():
    """Multi-conference envelopes are formatted instead of reported as unknown."""
    data = {
        "conference_results": [
            {
                "conference": "NeurIPS",
                "n_topics": 1,
                "total_papers": 150,
                "topics": [
                    {
                        "topic": "Transformers",
                        "paper_count": 60,
                        "keywords": ["attention"],
                    }
                ],
            },
            {
                "conference": "ICLR",
                "n_topics": 1,
                "total_papers": 80,
                "topics": [
                    {
                        "topic": "Diffusion Models",
                        "paper_count": 40,
                        "keywords": ["diffusion"],
                    }
                ],
            },
        ]
    }

    result = _format_conference_topics_result(data)

    assert "unknown (0 papers, 0 topics)" not in result
    assert "Conference Topics for NeurIPS" in result
    assert "150 papers" in result
    assert "Transformers" in result
    assert "Conference Topics for ICLR" in result
    assert "80 papers" in result
    assert "Diffusion Models" in result


def test_format_topic_evolution_result():
    """Test formatting topic evolution result for LLM."""
    data = {
        "topic": "transformers",
        "conference_data": {
            "NeurIPS": {
                "year_counts": {"2022": 10, "2023": 15, "2024": 20},
                "year_relative": {"2022": 5.0, "2023": 6.0, "2024": 7.5},
            }
        },
        "total_papers": 45,
    }

    result = _format_topic_evolution_result(data)

    assert "Topic Evolution Analysis" in result
    assert "transformers" in result
    assert "NeurIPS" in result
    assert "2022: 10 papers (5.0%)" in result
    assert "2023: 15 papers (6.0%)" in result
    assert "2024: 20 papers (7.5%)" in result
    assert "Total papers found: 45" in result


def test_format_search_papers_result():
    """Test formatting recent developments result for LLM."""
    data = {
        "topic": "LLMs",
        "papers": [
            {
                "title": "GPT-4 Architecture",
                "year": 2024,
                "abstract": "This paper presents the architecture of GPT-4...",
            },
            {"title": "Scaling Laws for LLMs", "year": 2024, "abstract": "We study scaling laws..."},
        ],
    }

    result = _format_search_papers_result(data)

    assert "Search Results" in result
    assert "LLMs" in result
    assert "GPT-4 Architecture (2024)" in result
    assert "Scaling Laws for LLMs (2024)" in result
    assert "This paper presents" in result


def test_format_search_papers_result_more_than_five_papers():
    """Test that formatting search papers includes all results when more than 5 papers are found."""
    papers = [
        {"title": f"Paper Number {i}", "year": 2024, "abstract": f"Abstract text for paper {i}"} for i in range(1, 9)
    ]
    data = {
        "topic": "Transformers",
        "papers": papers,
    }

    result = _format_search_papers_result(data)

    assert "Found 8 papers:" in result
    for i in range(1, 9):
        assert f"{i}. Paper Number {i} (2024)" in result


def test_format_search_papers_result_uses_global_citation_numbers():
    """Global paper numbers replace local result numbering."""
    data = {
        "topic": "LLMs",
        "papers": [
            {"uid": "a", "title": "GPT-4 Architecture", "year": 2024},
            {"uid": "b", "title": "Scaling Laws for LLMs", "year": 2024},
        ],
    }

    result = _format_search_papers_result(data, paper_numbers={"a": 3, "b": 7})

    assert "Paper-3: GPT-4 Architecture (2024)" in result
    assert "Paper-7: Scaling Laws for LLMs (2024)" in result
    assert "1. GPT-4 Architecture" not in result


def test_format_tool_result_for_llm_passes_global_citation_numbers():
    """The public formatter forwards the citation mapping to tool formatters."""
    data = {"papers": [{"uid": "a", "title": "Paper A", "year": 2024}]}

    result = format_tool_result_for_llm("search_papers", json.dumps(data), paper_numbers={"a": 5})

    assert "Paper-5: Paper A (2024)" in result


def test_format_visualization_result():
    """Test formatting visualization result for LLM."""
    data = {
        "n_dimensions": 2,
        "n_points": 500,
        "statistics": {"n_clusters": 8},
        "visualization_saved": True,
        "output_path": "/tmp/clusters.json",
    }

    result = _format_visualization_result(data)

    assert "Cluster Visualization Data Generated" in result
    assert "2D visualization" in result
    assert "500 points" in result
    assert "Clusters: 8" in result
    assert "Saved to:" not in result


def test_format_tool_result_with_error():
    """Test formatting tool result when error is present."""
    error_result = json.dumps({"error": "Database not found"})

    result = format_tool_result_for_llm("get_conference_topics", error_result)

    assert "Tool execution failed" in result
    assert "Database not found" in result


def test_format_tool_result_invalid_json():
    """Test formatting tool result with invalid JSON."""
    invalid_result = "This is not JSON"

    result = format_tool_result_for_llm("get_conference_topics", invalid_result)

    # Should return the original result
    assert result == invalid_result


def test_format_tool_result_unknown_tool():
    """Test formatting result for unknown tool."""
    result_json = json.dumps({"some": "data"})

    result = format_tool_result_for_llm("unknown_tool", result_json)

    # Should return raw result for unknown tools
    assert result == result_json


# Argument normalization unit tests
# ---------------------------------------------------------------------------


class TestNormalizeSearchPapersArgs:
    """Tests for _normalize_search_papers_args()."""

    def test_year_singular_int(self):
        """'year' as int is converted to 'years' list."""
        result = _normalize_search_papers_args({"topic_keywords": "RL", "year": 2025})
        assert result["years"] == [2025]
        assert "year" not in result

    def test_year_singular_list(self):
        """'year' as list is renamed to 'years'."""
        result = _normalize_search_papers_args({"topic_keywords": "RL", "year": [2024, 2025]})
        assert result["years"] == [2024, 2025]
        assert "year" not in result

    def test_year_and_years_coexist_drops_year(self):
        """When both 'year' and 'years' are present, 'year' is dropped."""
        result = _normalize_search_papers_args({"topic_keywords": "RL", "year": 2023, "years": [2024]})
        assert result["years"] == [2024]
        assert "year" not in result

    def test_topic_keywords_list_joined(self):
        """topic_keywords as list is joined into a space-separated string."""
        result = _normalize_search_papers_args(
            {"topic_keywords": ["reinforcement learning", "autoregressive", "image editing"]}
        )
        assert result["topic_keywords"] == "reinforcement learning autoregressive image editing"

    def test_conference_list_first_element(self):
        """conference as list uses the first element."""
        result = _normalize_search_papers_args({"topic_keywords": "RL", "conference": ["NeurIPS", "ICLR"]})
        assert result["conference"] == "NeurIPS"

    def test_conference_empty_list_becomes_none(self):
        """conference as empty list becomes None."""
        result = _normalize_search_papers_args({"topic_keywords": "RL", "conference": []})
        assert result["conference"] is None

    def test_conferences_wrong_field_name(self):
        """'conferences' (wrong plural field) is mapped to 'conference'."""
        result = _normalize_search_papers_args({"topic_keywords": "RL", "conferences": ["NeurIPS"]})
        assert result["conference"] == "NeurIPS"
        assert "conferences" not in result

    def test_valid_args_unchanged(self):
        """Already-valid args are passed through unchanged."""
        args = {"topic_keywords": "deep learning", "years": [2024, 2025], "limit": 5}
        result = _normalize_search_papers_args(args)
        assert result == args

    def test_full_llm_malformed_args(self):
        """Full example matching the reported error case."""
        raw = {
            "topic_keywords": ["reinforcement learning", "autoregressive", "image editing"],
            "conference": ["NeurIPS"],
            "year": [2025],
            "n_results": 2,
        }
        result = _normalize_search_papers_args(raw)
        assert result["topic_keywords"] == "reinforcement learning autoregressive image editing"
        assert result["conference"] == "NeurIPS"
        assert result["years"] == [2025]
        assert result["limit"] == 2
        assert "year" not in result

    def test_session_singular_to_list(self):
        """'session' as a scalar is normalized to a 'sessions' list."""
        result = _normalize_search_papers_args({"topic_keywords": "RL", "session": "Oral Session 1"})
        assert result["sessions"] == ["Oral Session 1"]
        assert "session" not in result

    def test_n_results_alias(self):
        """'n_results' alias is normalized to 'limit'."""
        result = _normalize_search_papers_args({"topic_keywords": "RL", "n_results": 20})
        assert result["limit"] == 20
        assert "n_results" not in result

    def test_num_results_alias(self):
        """'num_results' alias is normalized to 'limit'."""
        result = _normalize_search_papers_args({"topic_keywords": "RL", "num_results": 15})
        assert result["limit"] == 15
        assert "num_results" not in result

    def test_limit_and_n_results_coexist(self):
        """When both 'n_results' and 'limit' are present, 'limit' wins."""
        result = _normalize_search_papers_args({"topic_keywords": "RL", "n_results": 12, "limit": 25})
        assert result["limit"] == 25
        assert "n_results" not in result

    def test_n_results_string_converted_to_int(self):
        """'n_results' as string is converted to int."""
        result = _normalize_search_papers_args({"topic_keywords": "RL", "n_results": "20"})
        assert result["limit"] == 20
        assert isinstance(result["limit"], int)


class TestNormalizeGetTopicEvolutionArgs:
    """Tests for _normalize_get_topic_evolution_args()."""

    def test_topic_keywords_list_joined(self):
        """topic_keywords list is joined into a string."""
        result = _normalize_get_topic_evolution_args({"topic_keywords": ["transformers", "attention"]})
        assert result["topic_keywords"] == "transformers attention"

    def test_start_end_year_list(self):
        """start_year and end_year as list use first element."""
        result = _normalize_get_topic_evolution_args(
            {"topic_keywords": "RL", "start_year": [2022], "end_year": [2025]}
        )
        assert result["start_year"] == 2022
        assert result["end_year"] == 2025

    def test_valid_args_unchanged(self):
        """Already-valid args pass through unchanged."""
        args = {"topic_keywords": "transformers", "conferences": ["NeurIPS"], "start_year": 2022, "end_year": 2025}
        assert _normalize_get_topic_evolution_args(args) == args


class TestNormalizeAnalyzeTopicRelevanceArgs:
    """Tests for _normalize_analyze_topic_relevance_args()."""

    def test_topic_list_joined(self):
        """topic as list is joined into a string."""
        result = _normalize_analyze_topic_relevance_args({"topic": ["deep learning", "transformers"]})
        assert result["topic"] == "deep learning transformers"

    def test_conference_to_conferences(self):
        """conference (singular) is renamed to conferences (list)."""
        result = _normalize_analyze_topic_relevance_args({"topic": "RL", "conference": "NeurIPS"})
        assert result["conferences"] == ["NeurIPS"]
        assert "conference" not in result

    def test_conference_list_to_conferences(self):
        """conference as list becomes conferences."""
        result = _normalize_analyze_topic_relevance_args({"topic": "RL", "conference": ["NeurIPS", "ICLR"]})
        assert result["conferences"] == ["NeurIPS", "ICLR"]
        assert "conference" not in result

    def test_valid_args_unchanged(self):
        """Already-valid args pass through unchanged."""
        args = {"topic": "deep learning", "conferences": ["NeurIPS"], "years": [2024]}
        assert _normalize_analyze_topic_relevance_args(args) == args


# ---------------------------------------------------------------------------
# _filter_unknown_kwargs tests
# ---------------------------------------------------------------------------


class TestFilterUnknownKwargs:
    """Tests for _filter_unknown_kwargs()."""

    def test_valid_kwargs_pass_through(self):
        """All valid kwargs are retained unchanged."""

        def func(a: int, b: str = "hello") -> str:
            return f"{a} {b}"

        result = _filter_unknown_kwargs(func, {"a": 1, "b": "world"})
        assert result == {"a": 1, "b": "world"}

    def test_unknown_key_is_dropped(self, caplog):
        """Unknown kwargs are dropped with a warning."""

        def func(a: int) -> int:
            return a

        with caplog.at_level("WARNING", logger="abstracts_explorer.mcp_tools"):
            result = _filter_unknown_kwargs(func, {"a": 1, "unknown_key": "ignored"})

        assert result == {"a": 1}
        assert "unknown_key" in caplog.text

    def test_all_unknown_drops_all(self, caplog):
        """When all kwargs are unknown, result is empty dict with warnings."""

        def func() -> None:
            pass

        with caplog.at_level("WARNING", logger="abstracts_explorer.mcp_tools"):
            result = _filter_unknown_kwargs(func, {"x": 1, "y": 2})

        assert result == {}
        assert "x" in caplog.text
        assert "y" in caplog.text

    def test_function_with_var_keyword_passes_all(self):
        """Functions that accept **kwargs receive all arguments."""

        def func(a: int, **kwargs: Any) -> None:
            pass

        args = {"a": 1, "extra": "allowed"}
        result = _filter_unknown_kwargs(func, args)
        assert result == args

    def test_real_search_papers_unknown_key_dropped(self, caplog):
        """Unknown key 'n_years' is silently dropped for search_papers."""
        from abstracts_explorer.mcp import search_papers

        with caplog.at_level("WARNING", logger="abstracts_explorer.mcp_tools"):
            result = _filter_unknown_kwargs(search_papers, {"topic_keywords": "RL", "n_years": 5, "limit": 3})

        assert "topic_keywords" in result
        assert "limit" in result
        assert "n_years" not in result
        assert "n_years" in caplog.text


# ---------------------------------------------------------------------------
# End-to-end tests for execute_mcp_tool() — each MCP tool exercised through
# the full dispatch path with mocked backends.
# ---------------------------------------------------------------------------


class TestExecuteMCPToolE2E:
    """End-to-end tests for execute_mcp_tool() through the full dispatch path."""

    # ------------------------------------------------------------------
    # search_papers
    # ------------------------------------------------------------------

    def test_search_papers_basic(self):
        """search_papers executes and returns valid JSON."""
        mock_result = json.dumps(
            {
                "topic": "deep learning",
                "papers": [{"title": "DL Paper", "year": 2025}],
                "papers_found": 1,
            }
        )
        with patch("abstracts_explorer.mcp_tools.search_papers", return_value=mock_result) as mock_fn:
            result = execute_mcp_tool("search_papers", {"topic_keywords": "deep learning", "n_results": 3})

        assert json.loads(result)["topic"] == "deep learning"
        mock_fn.assert_called_once_with(topic_keywords="deep learning", limit=3)

    def test_search_papers_year_singular_normalized(self):
        """search_papers normalizes 'year' (singular) to 'years'."""
        mock_result = json.dumps({"topic": "RL", "papers": [], "papers_found": 0})
        with patch("abstracts_explorer.mcp_tools.search_papers", return_value=mock_result) as mock_fn:
            execute_mcp_tool(
                "search_papers",
                {"topic_keywords": "RL", "year": 2025, "conference": "NeurIPS"},
            )

        kwargs = mock_fn.call_args[1]
        assert kwargs["years"] == [2025]
        assert "year" not in kwargs

    def test_search_papers_full_llm_malformed(self):
        """search_papers handles the exact malformed args from reported error."""
        mock_result = json.dumps({"topic": "RL", "papers": [], "papers_found": 0})
        with patch("abstracts_explorer.mcp_tools.search_papers", return_value=mock_result) as mock_fn:
            result = execute_mcp_tool(
                "search_papers",
                {
                    "topic_keywords": ["reinforcement learning", "autoregressive", "image editing"],
                    "conference": ["NeurIPS"],
                    "year": [2025],
                    "n_results": 2,
                },
            )

        # Must not return an error
        result_data = json.loads(result)
        assert "error" not in result_data

        # Verify search_papers was called with normalized args
        mock_fn.assert_called_once()
        kwargs = mock_fn.call_args[1]
        assert kwargs["topic_keywords"] == "reinforcement learning autoregressive image editing"
        assert kwargs["conference"] == "NeurIPS"
        assert kwargs["years"] == [2025]
        assert kwargs["limit"] == 2

    def test_search_papers_query_alias(self):
        """search_papers maps 'query' to 'topic_keywords' (legacy alias)."""
        mock_result = json.dumps({"topic": "llm", "papers": [], "papers_found": 0})
        with patch("abstracts_explorer.mcp_tools.search_papers", return_value=mock_result) as mock_fn:
            execute_mcp_tool("search_papers", {"query": "llm trends"})

        kwargs = mock_fn.call_args[1]
        assert kwargs["topic_keywords"] == "llm trends"
        assert "query" not in kwargs

    def test_search_papers_unknown_kwarg_does_not_raise(self):
        """search_papers does not raise TypeError for unknown kwargs; result has no error."""
        mock_result = json.dumps({"topic": "RL", "papers": [], "papers_found": 0})
        with patch("abstracts_explorer.mcp_tools.search_papers", return_value=mock_result):
            result = execute_mcp_tool(
                "search_papers",
                {"topic_keywords": "RL", "n_results": 3, "totally_unknown_param": "should be ignored"},
            )

        data = json.loads(result)
        assert "error" not in data

    def test_get_conference_topics_unknown_kwarg_does_not_raise(self):
        """get_conference_topics does not raise TypeError for unknown kwargs."""
        mock_result = json.dumps({"n_topics": 2, "topics": []})
        with patch("abstracts_explorer.mcp_tools.get_conference_topics", return_value=mock_result):
            result = execute_mcp_tool(
                "get_conference_topics",
                {"conferences": ["NeurIPS"], "unknown_extra": "ignored"},
            )

        data = json.loads(result)
        assert "error" not in data

    def test_search_papers_real_execution(self):
        """search_papers executes end-to-end with mocked EmbeddingsManager and DatabaseManager."""
        mock_em = Mock()
        mock_em.search_similar.return_value = {
            "ids": [["p1", "p2"]],
            "metadatas": [
                [
                    {"title": "Paper 1", "year": 2025, "conference": "NeurIPS", "session": "ML"},
                    {"title": "Paper 2", "year": 2025, "conference": "NeurIPS", "session": "DL"},
                ]
            ],
            "distances": [[0.1, 0.3]],
            "documents": [["Abstract 1", "Abstract 2"]],
        }

        mock_db = Mock()
        mock_db.search.return_value = [
            {
                "uid": "p1",
                "title": "Paper 1",
                "year": 2025,
                "conference": "NeurIPS",
                "session": "ML",
                "authors": [],
                "abstract": "Abstract 1",
                "relevance_score": 0.9,
            },
            {
                "uid": "p2",
                "title": "Paper 2",
                "year": 2025,
                "conference": "NeurIPS",
                "session": "DL",
                "authors": [],
                "abstract": "Abstract 2",
                "relevance_score": 0.7,
            },
        ]

        with (
            patch("abstracts_explorer.mcp.shared_dependencies.EmbeddingsManager", return_value=mock_em),
            patch("abstracts_explorer.mcp.shared_dependencies.DatabaseManager", return_value=mock_db),
            patch("abstracts_explorer.mcp.shared_dependencies.get_config") as mock_cfg,
        ):
            mock_cfg.return_value = Mock(collection_name="papers")
            result = execute_mcp_tool(
                "search_papers", {"topic_keywords": "deep learning", "conference": "NeurIPS", "n_results": 2}
            )

        data = json.loads(result)
        assert "error" not in data
        assert "papers" in data
        assert len(data["papers"]) == 2
        assert data["papers"][0]["title"] == "Paper 1"

    # ------------------------------------------------------------------
    # get_conference_topics
    # ------------------------------------------------------------------

    def test_get_conference_topics_real_execution(self):
        """get_conference_topics derives the fixed hierarchy level from the tree."""
        points = [
            {"id": "p1", "cluster": 0, "x": 0.0, "y": 0.0, "title": "Paper 1"},
            {"id": "p2", "cluster": 0, "x": 0.1, "y": 0.1, "title": "Paper 2"},
            {"id": "p3", "cluster": 1, "x": 1.0, "y": 1.0, "title": "Paper 3"},
            {"id": "p4", "cluster": 1, "x": 1.1, "y": 1.1, "title": "Paper 4"},
            {"id": "p5", "cluster": 0, "x": 0.2, "y": 0.2, "title": "Paper 5"},
        ]
        cached = {
            "points": points,
            "statistics": {
                "n_clusters": 2,
                "n_noise": 0,
                "cluster_sizes": {0: 3, 1: 2},
                "total_papers": 5,
            },
            "cluster_labels": {"0": "Machine Learning", "1": "NLP"},
            "cluster_keywords": {"0": ["ml", "deep"], "1": ["nlp", "bert"]},
            "cluster_centers": {"0": {"x": 0.1, "y": 0.1}, "1": {"x": 1.05, "y": 1.05}},
            "hierarchy": {
                "method": "bertopic",
                "n_topics": 2,
                "tree": [
                    {
                        "id": 10,
                        "topics": [0, 1],
                        "label": "Machine Learning",
                        "description": "Papers apply learning methods to practical problems.",
                        "distance": 0.42,
                        "child_left_id": 0,
                        "child_right_id": 1,
                        "center": {"x": 0.2, "y": 0.2},
                    }
                ],
            },
        }

        mock_db = Mock()
        mock_db.get_clustering_cache.return_value = cached

        with (
            patch("abstracts_explorer.mcp.resources._get_shared_database", return_value=mock_db),
            patch("abstracts_explorer.mcp.shared_dependencies.get_config") as mock_cfg,
        ):
            mock_cfg.return_value = Mock(collection_name="papers", embedding_model="test-model")
            result = execute_mcp_tool("get_conference_topics", {"conferences": ["NeurIPS"]})

        data = json.loads(result)
        assert "error" not in data
        conference_data = data["conference_results"][0]
        assert conference_data["n_topics"] == 1
        assert conference_data["hierarchy_level"] == 0
        assert conference_data["hierarchy_max_distance"] == 0.42
        assert conference_data["topic_sizes"] == {"Papers apply learning methods to practical problems.": 5}
        assert conference_data["topics"][0]["topic"] == "Papers apply learning methods to practical problems."
        assert conference_data["topics"][0]["label"] == "Machine Learning"
        assert conference_data["topics"][0]["paper_count"] == 5
        assert conference_data["topics"][0]["sample_titles"] == [
            "Paper 1",
            "Paper 2",
            "Paper 3",
            "Paper 4",
            "Paper 5",
        ]
        assert conference_data["topics"][0]["source_topic_count"] == 2

    def test_get_conference_topics_rejects_missing_tree(self):
        """get_conference_topics reports outdated caches without a tree."""
        points = [
            {"id": "p1", "cluster": 0, "title": "Paper 1"},
            {"id": "p2", "cluster": 1, "title": "Paper 2"},
        ]
        cached = {
            "points": points,
            "statistics": {
                "n_clusters": 2,
                "n_noise": 0,
                "cluster_sizes": {0: 1, 1: 1},
                "total_papers": 2,
            },
            "cluster_labels": {"0": "A", "1": "B"},
            "cluster_descriptions": {"0": "Papers about A.", "1": "Papers about B."},
            "cluster_keywords": {"0": ["a"], "1": ["b"]},
        }
        mock_db = Mock()
        mock_db.get_clustering_cache.return_value = cached

        with (
            patch("abstracts_explorer.mcp.resources._get_shared_database", return_value=mock_db),
            patch("abstracts_explorer.mcp.shared_dependencies.get_config") as mock_cfg,
        ):
            mock_cfg.return_value = Mock(collection_name="papers", embedding_model="test-model")
            result = execute_mcp_tool("get_conference_topics", {"conferences": ["NeurIPS"]})

        data = json.loads(result)
        assert "error" in data
        assert "missing their hierarchy tree" in data["error"]

    def test_get_conference_topics_multiple_conferences_envelope(self):
        """Multi-conference results use the same envelope and are all formatted."""
        points = [{"id": "p1", "cluster": 0, "title": "Paper 1"}]
        tree = [
            {
                "id": 10,
                "topics": [0],
                "label": "Topic",
                "description": "A research topic.",
                "distance": 0.3,
                "center": {"x": 0.0, "y": 0.0},
            }
        ]
        cached = {
            "points": points,
            "statistics": {"n_clusters": 1, "n_noise": 0, "cluster_sizes": {0: 1}, "total_papers": 1},
            "cluster_labels": {"0": "Topic"},
            "cluster_keywords": {"0": ["kw"]},
            "hierarchy": {"method": "bertopic", "n_topics": 1, "tree": tree},
        }
        mock_db = Mock()
        mock_db.get_clustering_cache.side_effect = [dict(cached), dict(cached)]

        with (
            patch("abstracts_explorer.mcp.resources._get_shared_database", return_value=mock_db),
            patch("abstracts_explorer.mcp.shared_dependencies.get_config") as mock_cfg,
        ):
            mock_cfg.return_value = Mock(collection_name="papers", embedding_model="test-model")
            result = execute_mcp_tool("get_conference_topics", {"conferences": ["NeurIPS", "ICLR"]})

        data = json.loads(result)
        assert [item["conference"] for item in data["conference_results"]] == ["NeurIPS", "ICLR"]
        formatted = format_tool_result_for_llm("get_conference_topics", result)
        assert "Conference Topics for NeurIPS" in formatted
        assert "Conference Topics for ICLR" in formatted

    # ------------------------------------------------------------------
    # get_topic_evolution
    # ------------------------------------------------------------------

    def test_get_topic_evolution_real_execution(self):
        """get_topic_evolution executes end-to-end with mocked EmbeddingsManager."""
        mock_em = Mock()

        mock_em.find_ids_within_distance.return_value = [("a1", 0.1), ("a2", 0.2), ("a3", 0.3)]
        mock_db = Mock()
        mock_db.get_years.return_value = [2022, 2023, 2024]
        mock_db.resolve_paper_uids.return_value = ["a1", "a2", "a3"]
        mock_db.get_paper_summaries_by_uids.return_value = [
            {
                "uid": "a1",
                "title": "Paper 2022",
                "session": "ML",
                "year": 2022,
                "conference": "NeurIPS",
                "abstract": "",
            },
            {
                "uid": "a2",
                "title": "Paper 2023",
                "session": "ML",
                "year": 2023,
                "conference": "NeurIPS",
                "abstract": "",
            },
            {
                "uid": "a3",
                "title": "Paper 2024",
                "session": "ML",
                "year": 2024,
                "conference": "NeurIPS",
                "abstract": "",
            },
        ]
        mock_db.get_year_counts.return_value = {
            year: {"total_papers": 100, "presentations": 100} for year in (2022, 2023, 2024)
        }

        with (
            patch("abstracts_explorer.mcp.shared_dependencies.EmbeddingsManager", return_value=mock_em),
            patch("abstracts_explorer.mcp.shared_dependencies.DatabaseManager", return_value=mock_db),
            patch("abstracts_explorer.mcp.shared_dependencies.get_config") as mock_cfg,
        ):
            mock_cfg.return_value = Mock(collection_name="papers")
            result = execute_mcp_tool(
                "get_topic_evolution", {"topic_keywords": "transformers", "conferences": ["NeurIPS"]}
            )

        data = json.loads(result)
        assert "error" not in data
        assert data["topic"] == "transformers"
        assert data["total_papers"] == 3
        assert "conference_data" in data

    # ------------------------------------------------------------------
    # analyze_topic_relevance
    # ------------------------------------------------------------------

    def test_analyze_topic_relevance_real_execution(self):
        """analyze_topic_relevance executes end-to-end with mocked EmbeddingsManager."""
        mock_em = Mock()
        mock_em.find_ids_within_distance.return_value = [("p1", 0.5), ("p2", 1.0)]
        mock_db = Mock()
        mock_db.resolve_paper_uids.return_value = ["p1", "p2"]
        mock_db.get_paper_scopes_by_uids.return_value = {
            "p1": {"conference": "NeurIPS", "year": 2025},
            "p2": {"conference": "NeurIPS", "year": 2025},
        }
        mock_db.get_result_details.return_value = [
            {"uid": "p1", "title": "Paper 1", "year": 2025, "conference": "NeurIPS", "distance": 0.5},
            {"uid": "p2", "title": "Paper 2", "year": 2025, "conference": "NeurIPS", "distance": 1.0},
        ]

        with (
            patch("abstracts_explorer.mcp.shared_dependencies.EmbeddingsManager", return_value=mock_em),
            patch("abstracts_explorer.mcp.shared_dependencies.DatabaseManager", return_value=mock_db),
            patch("abstracts_explorer.mcp.shared_dependencies.get_config") as mock_cfg,
        ):
            mock_cfg.return_value = Mock(collection_name="papers")
            result = execute_mcp_tool(
                "analyze_topic_relevance",
                {"topic": "deep learning", "distance_threshold": 1.1, "conferences": ["NeurIPS"]},
            )

        data = json.loads(result)
        assert "error" not in data
        assert "topic" in data
        assert data["topic"] == "deep learning"
        assert data["total_papers"] == 2

    def test_analyze_topic_relevance_conference_singular_normalized(self):
        """analyze_topic_relevance maps 'conference' (singular) to 'conferences'."""
        mock_em = Mock()
        mock_em.find_ids_within_distance.return_value = [("p1", 0.5)]
        mock_db = Mock()
        mock_db.resolve_paper_uids.return_value = ["p1"]
        mock_db.get_paper_scopes_by_uids.return_value = {"p1": {"conference": "NeurIPS", "year": 2025}}
        mock_db.get_result_details.return_value = [
            {"uid": "p1", "title": "P", "year": 2025, "conference": "NeurIPS", "distance": 0.5}
        ]

        with (
            patch("abstracts_explorer.mcp.shared_dependencies.EmbeddingsManager", return_value=mock_em),
            patch("abstracts_explorer.mcp.shared_dependencies.DatabaseManager", return_value=mock_db),
            patch("abstracts_explorer.mcp.shared_dependencies.get_config") as mock_cfg,
        ):
            mock_cfg.return_value = Mock(collection_name="papers")
            # 'conference' (singular) should not crash
            result = execute_mcp_tool(
                "analyze_topic_relevance",
                {"topic": "RL", "conference": "NeurIPS"},
            )

        data = json.loads(result)
        assert "error" not in data

    # ------------------------------------------------------------------
    # get_cluster_visualization
    # ------------------------------------------------------------------

    def test_get_cluster_visualization_real_execution(self):
        """get_cluster_visualization executes end-to-end with mocked perform_clustering."""
        mock_viz_result = {
            "n_dimensions": 2,
            "n_points": 10,
            "statistics": {"n_clusters": 3},
            "visualization_saved": False,
            "points": [],
        }

        with patch(
            "abstracts_explorer.mcp_tools.get_cluster_visualization",
            return_value=json.dumps(mock_viz_result),
        ) as mock_fn:
            result = execute_mcp_tool("get_cluster_visualization", {"n_clusters": 3})

        data = json.loads(result)
        assert "error" not in data
        assert data["statistics"]["n_clusters"] == 3
        mock_fn.assert_called_once_with(n_clusters=3)

    # ------------------------------------------------------------------
    # Unknown tool
    # ------------------------------------------------------------------

    def test_unknown_tool_returns_error_json(self):
        """Unknown tool name returns error JSON without raising."""
        result = execute_mcp_tool("nonexistent_tool", {"x": 1})
        data = json.loads(result)
        assert "error" in data
        assert "Unknown MCP tool" in data["error"]

    # ------------------------------------------------------------------
    # get_paper_details
    # ------------------------------------------------------------------

    def test_get_paper_details_by_title(self):
        """get_paper_details searches by title and returns paper list."""
        mock_result = json.dumps(
            {
                "papers_found": 1,
                "papers": [
                    {
                        "uid": "abc123",
                        "title": "Attention Is All You Need",
                        "authors": ["Vaswani, Ashish", "Shazeer, Noam"],
                        "year": 2017,
                        "conference": "NeurIPS",
                        "url": "https://example.com/paper",
                        "paper_pdf_url": "https://example.com/paper.pdf",
                    }
                ],
            }
        )
        with patch("abstracts_explorer.mcp_tools.get_paper_details", return_value=mock_result) as mock_fn:
            result = execute_mcp_tool("get_paper_details", {"title": "Attention Is All You Need"})

        assert json.loads(result)["papers_found"] == 1
        mock_fn.assert_called_once_with(title="Attention Is All You Need")

    def test_get_paper_details_by_id(self):
        """get_paper_details looks up by paper_id when provided."""
        mock_result = json.dumps({"papers_found": 1, "papers": [{"uid": "abc123", "title": "A Paper"}]})
        with patch("abstracts_explorer.mcp_tools.get_paper_details", return_value=mock_result) as mock_fn:
            result = execute_mcp_tool("get_paper_details", {"paper_id": "abc123"})

        mock_fn.assert_called_once_with(paper_id="abc123")
        assert json.loads(result)["papers_found"] == 1

    def test_get_paper_details_real_execution_by_title(self):
        """get_paper_details executes end-to-end with mocked DatabaseManager."""
        mock_db = Mock()
        mock_db.get_paper_by_title.return_value = None
        mock_db.find_papers.return_value = [
            {
                "uid": "abc123",
                "original_id": "neurips2023/abc",
                "title": "A Test Paper",
                "authors": ["Smith, John", "Doe, Jane"],
                "abstract": "This is the abstract.",
                "session": "Poster Session 1",
                "poster_position": "P01",
                "paper_pdf_url": "https://example.com/paper.pdf",
                "poster_image_url": None,
                "url": "https://example.com/paper",
                "room_name": "Hall A",
                "keywords": "deep learning, transformers",
                "starttime": "09:00",
                "endtime": "11:00",
                "award": None,
                "year": 2023,
                "conference": "NeurIPS",
                "created_at": "2024-01-01",
            }
        ]

        with (patch("abstracts_explorer.mcp.shared_dependencies.DatabaseManager", return_value=mock_db),):
            result = execute_mcp_tool("get_paper_details", {"title": "Test Paper", "conference": "NeurIPS"})

        data = json.loads(result)
        assert "error" not in data
        assert data["papers_found"] == 1
        paper = data["papers"][0]
        assert paper["title"] == "A Test Paper"
        assert paper["authors"] == ["Smith, John", "Doe, Jane"]
        assert paper["paper_pdf_url"] == "https://example.com/paper.pdf"
        assert paper["keywords"] == "deep learning, transformers"

    def test_get_paper_details_real_execution_by_id(self):
        """get_paper_details executes exact UID/original_id lookup end-to-end."""
        mock_db = Mock()
        mock_db.get_paper_by_original_id_or_uid.return_value = {
            "uid": "abc123",
            "original_id": "neurips2023/abc",
            "title": "Exact Paper",
            "authors": ["Smith, John"],
            "abstract": "Abstract here.",
            "session": "Oral",
            "poster_position": None,
            "paper_pdf_url": "https://example.com/pdf",
            "poster_image_url": None,
            "url": "https://example.com",
            "room_name": "Room 1",
            "keywords": "ml",
            "starttime": None,
            "endtime": None,
            "award": "Best Paper",
            "year": 2023,
            "conference": "NeurIPS",
            "created_at": "2024-01-01",
        }

        with (patch("abstracts_explorer.mcp.shared_dependencies.DatabaseManager", return_value=mock_db),):
            result = execute_mcp_tool("get_paper_details", {"paper_id": "abc123"})

        data = json.loads(result)
        assert "error" not in data
        assert data["papers_found"] == 1
        paper = data["papers"][0]
        assert paper["uid"] == "abc123"
        assert paper["award"] == "Best Paper"
        assert paper["authors"] == ["Smith, John"]

    def test_get_paper_details_no_args_returns_error(self):
        """get_paper_details returns error JSON when neither title nor paper_id is given."""
        result = execute_mcp_tool("get_paper_details", {})
        data = json.loads(result)
        assert "error" in data
        assert "title" in data["error"] or "paper_id" in data["error"]

    def test_get_paper_details_year_normalized_from_string(self):
        """get_paper_details normalizes year from string to int."""
        mock_result = json.dumps({"papers_found": 0, "papers": []})
        with patch("abstracts_explorer.mcp_tools.get_paper_details", return_value=mock_result) as mock_fn:
            execute_mcp_tool("get_paper_details", {"title": "Paper", "year": "2023"})

        kwargs = mock_fn.call_args[1]
        assert kwargs["year"] == 2023
        assert isinstance(kwargs["year"], int)

    def test_get_paper_details_year_normalized_from_list(self):
        """get_paper_details normalizes year from list to int (first element)."""
        mock_result = json.dumps({"papers_found": 0, "papers": []})
        with patch("abstracts_explorer.mcp_tools.get_paper_details", return_value=mock_result) as mock_fn:
            execute_mcp_tool("get_paper_details", {"title": "Paper", "year": [2023, 2024]})

        kwargs = mock_fn.call_args[1]
        assert kwargs["year"] == 2023


# ---------------------------------------------------------------------------
# _normalize_get_paper_details_args unit tests
# ---------------------------------------------------------------------------


class TestNormalizeGetPaperDetailsArgs:
    """Tests for _normalize_get_paper_details_args()."""

    def test_year_as_int_unchanged(self):
        """year as int passes through unchanged."""
        args = {"title": "Paper", "year": 2023}
        result = _normalize_get_paper_details_args(args)
        assert result["year"] == 2023
        assert isinstance(result["year"], int)

    def test_year_as_string_converted_to_int(self):
        """year as string is converted to int."""
        result = _normalize_get_paper_details_args({"title": "Paper", "year": "2023"})
        assert result["year"] == 2023

    def test_year_as_list_uses_first_element(self):
        """year as list uses first element."""
        result = _normalize_get_paper_details_args({"title": "Paper", "year": [2023, 2024]})
        assert result["year"] == 2023

    def test_year_as_empty_list_becomes_none(self):
        """year as empty list becomes None."""
        result = _normalize_get_paper_details_args({"title": "Paper", "year": []})
        assert result["year"] is None

    def test_year_as_invalid_string_becomes_none(self):
        """year as non-numeric string becomes None."""
        result = _normalize_get_paper_details_args({"title": "Paper", "year": "not-a-year"})
        assert result["year"] is None

    def test_conference_as_list_uses_first_element(self):
        """conference as list uses first element."""
        result = _normalize_get_paper_details_args({"title": "Paper", "conference": ["NeurIPS", "ICLR"]})
        assert result["conference"] == "NeurIPS"

    def test_conference_as_empty_list_becomes_none(self):
        """conference as empty list becomes None."""
        result = _normalize_get_paper_details_args({"title": "Paper", "conference": []})
        assert result["conference"] is None

    def test_valid_args_unchanged(self):
        """Already-valid args pass through unchanged."""
        args = {"title": "My Paper", "year": 2024, "conference": "ICLR", "limit": 3}
        result = _normalize_get_paper_details_args(args)
        assert result == args


# ---------------------------------------------------------------------------
# _format_paper_details_result unit tests
# ---------------------------------------------------------------------------


class TestFormatPaperDetailsResult:
    """Tests for _format_paper_details_result()."""

    def test_no_papers(self):
        """Empty papers list shows appropriate message."""
        data = {"papers_found": 0, "papers": []}
        result = _format_paper_details_result(data)
        assert "Paper Details" in result
        assert "No papers found" in result

    def test_single_paper_basic_fields(self):
        """Single paper shows title, year, conference, and authors."""
        data = {
            "papers_found": 1,
            "papers": [
                {
                    "title": "Attention Is All You Need",
                    "year": 2017,
                    "conference": "NeurIPS",
                    "authors": ["Vaswani, Ashish", "Shazeer, Noam"],
                    "url": "",
                    "paper_pdf_url": "",
                    "session": "",
                    "room_name": "",
                    "keywords": "",
                    "award": "",
                    "abstract": "We propose a new model architecture.",
                }
            ],
        }
        result = _format_paper_details_result(data)
        assert "Attention Is All You Need" in result
        assert "2017" in result
        assert "NeurIPS" in result
        assert "Vaswani, Ashish" in result
        assert "Shazeer, Noam" in result
        assert "We propose" in result

    def test_paper_with_url_and_pdf(self):
        """URL and PDF fields are shown when present."""
        data = {
            "papers_found": 1,
            "papers": [
                {
                    "title": "My Paper",
                    "year": 2024,
                    "conference": "ICLR",
                    "authors": ["Author One"],
                    "url": "https://example.com/paper",
                    "paper_pdf_url": "https://example.com/paper.pdf",
                    "session": "",
                    "room_name": "",
                    "keywords": "",
                    "award": "",
                    "abstract": "",
                }
            ],
        }
        result = _format_paper_details_result(data)
        assert "https://example.com/paper" in result
        assert "https://example.com/paper.pdf" in result

    def test_paper_with_session_and_room(self):
        """Session and room information are formatted together."""
        data = {
            "papers_found": 1,
            "papers": [
                {
                    "title": "Paper",
                    "year": 2024,
                    "conference": "NeurIPS",
                    "authors": [],
                    "url": "",
                    "paper_pdf_url": "",
                    "session": "Poster Session 1",
                    "room_name": "Hall B",
                    "keywords": "",
                    "award": "",
                    "abstract": "",
                }
            ],
        }
        result = _format_paper_details_result(data)
        assert "Poster Session 1" in result
        assert "Hall B" in result

    def test_paper_with_award(self):
        """Award field is shown when present."""
        data = {
            "papers_found": 1,
            "papers": [
                {
                    "title": "Award-Winning Paper",
                    "year": 2024,
                    "conference": "NeurIPS",
                    "authors": ["Winner"],
                    "url": "",
                    "paper_pdf_url": "",
                    "session": "",
                    "room_name": "",
                    "keywords": "",
                    "award": "Outstanding Paper Award",
                    "abstract": "",
                }
            ],
        }
        result = _format_paper_details_result(data)
        assert "Outstanding Paper Award" in result

    def test_long_abstract_is_truncated(self):
        """Abstract longer than 200 characters is truncated."""
        long_abstract = "A" * 300
        data = {
            "papers_found": 1,
            "papers": [
                {
                    "title": "Paper",
                    "year": 2024,
                    "conference": "NeurIPS",
                    "authors": [],
                    "url": "",
                    "paper_pdf_url": "",
                    "session": "",
                    "room_name": "",
                    "keywords": "",
                    "award": "",
                    "abstract": long_abstract,
                }
            ],
        }
        result = _format_paper_details_result(data)
        assert "..." in result
        # Should not contain the full abstract
        assert long_abstract not in result

    def test_multiple_papers(self):
        """Multiple papers are all listed with numbering."""
        data = {
            "papers_found": 2,
            "papers": [
                {
                    "title": "First Paper",
                    "year": 2023,
                    "conference": "NeurIPS",
                    "authors": ["Author A"],
                    "url": "",
                    "paper_pdf_url": "",
                    "session": "",
                    "room_name": "",
                    "keywords": "",
                    "award": "",
                    "abstract": "",
                },
                {
                    "title": "Second Paper",
                    "year": 2024,
                    "conference": "ICLR",
                    "authors": ["Author B"],
                    "url": "",
                    "paper_pdf_url": "",
                    "session": "",
                    "room_name": "",
                    "keywords": "",
                    "award": "",
                    "abstract": "",
                },
            ],
        }
        result = _format_paper_details_result(data)
        assert "1. First Paper" in result
        assert "2. Second Paper" in result


# ---------------------------------------------------------------------------
# format_tool_result_for_llm – get_paper_details
# ---------------------------------------------------------------------------


def test_format_tool_result_for_llm_paper_details():
    """format_tool_result_for_llm dispatches to _format_paper_details_result."""
    data = {
        "papers_found": 1,
        "papers": [
            {
                "title": "My Paper",
                "year": 2024,
                "conference": "NeurIPS",
                "authors": ["Alice"],
                "url": "",
                "paper_pdf_url": "https://example.com/pdf",
                "session": "",
                "room_name": "",
                "keywords": "ml",
                "award": "",
                "abstract": "Some abstract text.",
            }
        ],
    }
    result = format_tool_result_for_llm("get_paper_details", json.dumps(data))
    assert "Paper Details" in result
    assert "My Paper" in result
    assert "Alice" in result


# ---------------------------------------------------------------------------
# abbreviate_result tests
# ---------------------------------------------------------------------------


class TestAbbreviateResult:
    """Tests for the abbreviate_result helper function."""

    def test_short_text_unchanged(self):
        """Short text is returned unchanged."""
        assert abbreviate_result("short") == "short"

    def test_exact_max_length_unchanged(self):
        """Text exactly at max_length is returned unchanged."""
        text = "a" * 200
        assert abbreviate_result(text) == text

    def test_long_text_truncated(self):
        """Text exceeding max_length is truncated with ellipsis."""
        text = "a" * 300
        result = abbreviate_result(text)
        assert len(result) == 201  # 200 chars + '…'
        assert result.endswith("…")

    def test_custom_max_length(self):
        """Custom max_length is respected."""
        text = "a" * 50
        result = abbreviate_result(text, max_length=10)
        assert len(result) == 11  # 10 chars + '…'

    def test_empty_string(self):
        """Empty string is returned unchanged."""
        assert abbreviate_result("") == ""


# ---------------------------------------------------------------------------
# Logging tests for execute_mcp_tool
# ---------------------------------------------------------------------------


class TestExecuteMCPToolLogging:
    """Tests that execute_mcp_tool logs tool calls and return values."""

    def test_logs_tool_call_and_result(self, caplog):
        """execute_mcp_tool logs both the call and the return value."""
        mock_result = json.dumps({"topics": []})
        with patch("abstracts_explorer.mcp_tools.get_conference_topics", return_value=mock_result):
            with caplog.at_level("INFO", logger="abstracts_explorer.mcp_tools"):
                execute_mcp_tool("get_conference_topics", {"conferences": ["NeurIPS"]})

        assert "Executing MCP tool: get_conference_topics" in caplog.text
        assert "MCP tool get_conference_topics returned:" in caplog.text

    def test_logs_abbreviated_long_result(self, caplog):
        """Long return values are abbreviated in the log."""
        mock_result = json.dumps({"papers": [{"title": f"Paper {i}"} for i in range(100)]})
        with patch("abstracts_explorer.mcp_tools.search_papers", return_value=mock_result):
            with caplog.at_level("INFO", logger="abstracts_explorer.mcp_tools"):
                execute_mcp_tool("search_papers", {"topic_keywords": "test"})

        # The result log should contain the abbreviated marker
        log_lines = [r.message for r in caplog.records if "returned:" in r.message]
        assert len(log_lines) == 1
        # Long result should be truncated
        assert len(log_lines[0]) < len(mock_result) + 100


# ---------------------------------------------------------------------------
# Interesting-paper tools
# ---------------------------------------------------------------------------


def test_normalize_interesting_paper_tool_args():
    """Interesting-paper argument aliases and types are normalised."""
    result = _normalize_interesting_paper_tool_args(
        {
            "ids": ["a", "b"],
            "year": "2026",
            "conference": "ICLR",
            "limit": "5",
        }
    )

    assert result["paper_ids"] == ["a", "b"]
    assert result["years"] == [2026]
    assert result["conferences"] == ["ICLR"]
    assert result["limit"] == 5


def test_execute_mcp_tool_summarize_interesting_papers():
    """execute_mcp_tool dispatches summarize_interesting_papers."""
    mock_result = json.dumps({"total_interesting": 2, "papers": []})
    with patch(
        "abstracts_explorer.mcp_tools.summarize_interesting_papers",
        return_value=mock_result,
    ) as mock_tool:
        result = execute_mcp_tool(
            "summarize_interesting_papers",
            {
                "paper_ids": ["a"],
                "priorities": {"a": {"priority": 4, "searchTerm": "x"}},
                "conference": "ICLR",
                "year": 2026,
            },
        )

    assert result == mock_result
    mock_tool.assert_called_once_with(
        paper_ids=["a"],
        priorities={"a": {"priority": 4, "searchTerm": "x"}},
        conference="ICLR",
        years=[2026],
    )


def test_execute_mcp_tool_recommend_related_papers():
    """execute_mcp_tool dispatches recommend_related_papers."""
    mock_result = json.dumps({"papers": [], "recommendations_count": 0})
    with patch(
        "abstracts_explorer.mcp_tools.recommend_related_papers",
        return_value=mock_result,
    ) as mock_tool:
        result = execute_mcp_tool(
            "recommend_related_papers",
            {"priorities": {"a": {"priority": 5}}, "conferences": ["ICLR"], "years": [2026], "n_results": 3},
        )

    assert result == mock_result
    mock_tool.assert_called_once_with(
        priorities={"a": {"priority": 5}},
        conferences=["ICLR"],
        years=[2026],
        limit=3,
    )


def test_format_summarize_interesting_papers_result():
    """The interesting-paper summary is formatted for the LLM."""
    data = {
        "total_interesting": 2,
        "rated_count": 2,
        "average_rating": 4.0,
        "rating_distribution": {"5": 1, "4": 1},
        "conferences": {"ICLR": 2},
        "years": {"2026": 2},
        "top_keywords": ["transformers", "alignment"],
        "search_terms": [{"search_term": "llms", "count": 2}],
        "sessions": [{"session": "Oral", "count": 2}],
        "top_rated_papers": [{"title": "Paper A", "priority": 5, "abstract_snippet": "A short abstract."}],
        "papers": [
            {
                "title": "Paper A",
                "conference": "ICLR",
                "year": 2026,
                "priority": 5,
                "searchTerm": "llms",
            }
        ],
    }

    formatted = format_tool_result_for_llm("summarize_interesting_papers", json.dumps(data))

    assert "Interesting Papers Summary" in formatted
    assert "Paper A" in formatted
    assert "transformers" in formatted
    assert "Abstract: A short abstract." in formatted


def test_format_summarize_interesting_papers_groups_by_search_term():
    """Top summary papers are grouped by search term without a global cap."""
    top_rated = []
    terms = [f"topic-{index}" for index in range(4)]
    for term in terms:
        for index in range(3):
            top_rated.append(
                {
                    "uid": f"{term}-{index}",
                    "title": f"{term} paper {index}",
                    "priority": 5 - index,
                    "searchTerm": term,
                    "abstract_snippet": f"Abstract for {term} paper {index}",
                }
            )
    data = {
        "total_interesting": len(top_rated),
        "rated_count": len(top_rated),
        "average_rating": 4.0,
        "top_rated_papers": top_rated,
        "papers": [],
    }

    formatted = format_tool_result_for_llm("summarize_interesting_papers", json.dumps(data))

    assert "Top papers per search term (up to 3 each):" in formatted
    assert formatted.count("Abstract:") == 12
    for term in terms:
        assert f"  {term}:" in formatted
        for index in range(3):
            assert f"{term} paper {index}" in formatted


def test_format_summarize_interesting_papers_renders_full_list():
    """The LLM-facing summary renders every paper instead of truncating it."""
    papers = [
        {
            "title": f"Paper {index}",
            "conference": "ICLR",
            "year": 2026,
            "priority": 5,
            "searchTerm": "llms",
        }
        for index in range(25)
    ]
    data = {
        "total_interesting": len(papers),
        "rated_count": len(papers),
        "average_rating": 5.0,
        "top_rated_papers": [],
        "papers": papers,
    }

    formatted = format_tool_result_for_llm("summarize_interesting_papers", json.dumps(data))

    for index in range(25):
        assert f"Paper {index}" in formatted
    assert "truncated" not in formatted.lower()


def test_format_recommend_related_papers_result():
    """Recommendations are formatted with scores and reasons."""
    data = {
        "papers": [
            {
                "title": "Paper B",
                "conference": "ICLR",
                "year": 2026,
                "recommendation_score": 0.87,
                "recommendation_reasons": ["Shares keywords: alignment"],
                "abstract_snippet": "An abstract",
            }
        ],
        "filters": {"conferences": ["ICLR"], "years": [2026]},
    }

    formatted = format_tool_result_for_llm("recommend_related_papers", json.dumps(data))

    assert "Recommended Papers" in formatted
    assert "Paper B" in formatted
    assert "Shares keywords" in formatted


def test_format_recommend_related_papers_uses_global_citation_numbers():
    """Recommendations use the conversation-wide paper labels."""
    data = {
        "papers": [
            {
                "uid": "b",
                "title": "Paper B",
                "conference": "ICLR",
                "year": 2026,
                "recommendation_score": 0.87,
            }
        ]
    }

    formatted = format_tool_result_for_llm("recommend_related_papers", json.dumps(data), paper_numbers={"b": 4})

    assert "Paper-4: Paper B" in formatted


def test_format_summarize_interesting_papers_uses_global_citation_numbers():
    """The interesting-paper summary labels rated papers with global numbers."""
    data = {
        "total_interesting": 1,
        "top_rated_papers": [{"uid": "c", "title": "Paper C", "priority": 5}],
        "papers": [
            {
                "uid": "c",
                "title": "Paper C",
                "conference": "ICLR",
                "year": 2026,
                "priority": 5,
                "searchTerm": "llms",
            }
        ],
    }

    formatted = format_tool_result_for_llm("summarize_interesting_papers", json.dumps(data), paper_numbers={"c": 9})

    assert formatted.count("Paper-9: Paper C") == 2


def test_execute_mcp_tool_suggest_authors_to_meet():
    """execute_mcp_tool dispatches suggest_authors_to_meet."""
    mock_result = json.dumps({"authors": [], "authors_count": 0})
    with patch(
        "abstracts_explorer.mcp_tools.suggest_authors_to_meet",
        return_value=mock_result,
    ) as mock_tool:
        result = execute_mcp_tool(
            "suggest_authors_to_meet",
            {
                "priorities": {"a": {"priority": 5}},
                "conferences": ["ICLR"],
                "years": [2026],
                "n_results": 3,
                "paper_limit": 20,
            },
        )

    assert result == mock_result
    mock_tool.assert_called_once_with(
        priorities={"a": {"priority": 5}},
        conferences=["ICLR"],
        years=[2026],
        limit=3,
        paper_limit=20,
    )


def test_format_suggest_authors_to_meet_result():
    """Suggested authors are formatted with stars, counts, and locations."""
    data = {
        "authors": [
            {
                "name": "Alice Smith",
                "score": 2.7,
                "similar_paper_count": 2,
                "starred_paper_count": 1,
                "starred_author": True,
                "why": ["Authored 2 similar papers", "Authored a paper you starred ⭐"],
                "papers": [
                    {
                        "title": "Similar Paper",
                        "conference": "ICLR",
                        "year": 2026,
                        "session": "Poster",
                        "poster_position": "12",
                    }
                ],
                "starred_papers": [
                    {
                        "title": "Starred Paper",
                        "conference": "ICLR",
                        "year": 2026,
                    }
                ],
            }
        ],
        "filters": {"conferences": ["ICLR"], "years": [2026]},
    }

    formatted = format_tool_result_for_llm("suggest_authors_to_meet", json.dumps(data))

    assert "Suggested Authors to Meet" in formatted
    assert "Alice Smith ⭐" in formatted
    assert "2 similar, 1 starred" in formatted
    assert "Starred Paper" in formatted
    assert "poster 12" in formatted


def test_normalize_suggest_search_terms_from_orcid_args():
    """ORCID aliases and scalar/list shapes are normalized."""
    args = {
        "orcid_id": ["https://orcid.org/0000-0002-2315-9247"],
        "n_terms": "5",
        "min_year": ["2020"],
        "n_works": 20,
    }

    result = _normalize_args(args, TOOL_SPECS["suggest_search_terms_from_orcid"].rules)

    assert result == {
        "orcid": "https://orcid.org/0000-0002-2315-9247",
        "max_terms": 5,
        "min_year": 2020,
        "max_works": 20,
    }


def test_execute_mcp_tool_suggest_search_terms_from_orcid():
    """Test executing the ORCID search-term tool with alias normalization."""
    with patch("abstracts_explorer.mcp_tools.suggest_search_terms_from_orcid") as mock_tool:
        mock_result = json.dumps({"suggested_terms": [{"term": "deep learning"}]})
        mock_tool.return_value = mock_result

        result = execute_mcp_tool(
            "suggest_search_terms_from_orcid",
            {"orcid_id": "0000-0002-2315-9247", "n_terms": 3},
        )

        assert result == mock_result
        mock_tool.assert_called_once_with(orcid="0000-0002-2315-9247", max_terms=3)


def test_format_suggest_search_terms_from_orcid_result():
    """Test formatting ORCID search-term suggestions for the LLM."""
    data = {
        "orcid": "0000-0002-2315-9247",
        "name": "Jane Doe",
        "works_found": 4,
        "works_used": 2,
        "keywords": ["deep learning", "computer vision"],
        "suggested_terms": [
            {"term": "deep learning", "reason": "Author keyword", "source": "llm"},
            {"term": "computer vision", "reason": "Work topic", "source": "llm"},
        ],
        "recent_titles": ["Deep Learning for Vision", "Graph Neural Networks"],
        "source": "llm",
        "warning": None,
    }

    result = _format_suggest_search_terms_from_orcid_result(data)

    assert "Jane Doe" in result
    assert "0000-0002-2315-9247" in result
    assert "4 found, 2 used" in result
    assert "deep learning" in result
    assert "Author keyword" in result
    assert "Deep Learning for Vision" in result


def test_format_suggest_search_terms_from_orcid_result_empty():
    """Test formatting an empty ORCID suggestion result."""
    result = _format_suggest_search_terms_from_orcid_result(
        {
            "orcid": "0000-0002-2315-9247",
            "name": None,
            "works_found": 0,
            "works_used": 0,
            "keywords": [],
            "suggested_terms": [],
            "recent_titles": [],
            "source": "none",
            "warning": "No public works.",
        }
    )

    assert "No search terms could be derived" in result
    assert "No public works." in result


def test_select_hierarchy_level_derives_from_tree():
    """MCP selects its fixed level from a tree-derived hierarchy."""
    from abstracts_explorer.mcp.constants import MCP_HIERARCHY_LEVEL
    from abstracts_explorer.mcp.tools.topics import _select_hierarchy_level

    tree = [
        {
            "id": 10 + index,
            "topics": [0, 1],
            "label": f"Parent {index}",
            "description": "",
            "distance": 0.1 * (index + 1),
            "child_left_id": 0,
            "child_right_id": 1,
            "center": {"x": 0.0, "y": 0.0},
        }
        for index in range(7)
    ]
    cached = {
        "points": [],
        "statistics": {"n_clusters": 2, "cluster_sizes": {0: 1, 1: 1}},
        "cluster_labels": {"0": "A", "1": "B"},
        "cluster_keywords": {"0": ["a"], "1": ["b"]},
        "cluster_centers": {"0": {"x": 0.0, "y": 0.0}, "1": {"x": 1.0, "y": 1.0}},
        "hierarchy": {"method": "bertopic", "n_topics": 2, "tree": tree},
    }

    level = _select_hierarchy_level(cached)

    assert level is not None
    assert level["level"] == MCP_HIERARCHY_LEVEL


class TestBidirectionalAliases:
    """Tools accept both canonical and alternate argument spellings."""

    def test_search_papers_accepts_topic_alias(self):
        mock_result = json.dumps({"papers": []})
        with patch("abstracts_explorer.mcp_tools.search_papers", return_value=mock_result) as mock_fn:
            execute_mcp_tool("search_papers", {"topic": "llms", "conference": "NeurIPS"})

        assert mock_fn.call_args.kwargs["topic_keywords"] == "llms"

    def test_relevance_accepts_topic_keywords_alias(self):
        mock_result = json.dumps({"papers": []})
        with patch("abstracts_explorer.mcp_tools.analyze_topic_relevance", return_value=mock_result) as mock_fn:
            execute_mcp_tool("analyze_topic_relevance", {"topic_keywords": "llms", "conferences": ["NeurIPS"]})

        assert mock_fn.call_args.kwargs["topic"] == "llms"

    def test_get_paper_details_accepts_paper_ids_alias(self):
        mock_result = json.dumps({"papers": []})
        with patch("abstracts_explorer.mcp_tools.get_paper_details", return_value=mock_result) as mock_fn:
            execute_mcp_tool("get_paper_details", {"paper_ids": ["abc", "def"]})

        assert mock_fn.call_args.kwargs["paper_id"] == "abc"

    def test_interesting_papers_accepts_paper_id_alias(self):
        mock_result = json.dumps({"papers": []})
        with patch("abstracts_explorer.mcp_tools.summarize_interesting_papers", return_value=mock_result) as mock_fn:
            execute_mcp_tool("summarize_interesting_papers", {"paper_id": "abc"})

        assert mock_fn.call_args.kwargs["paper_ids"] == ["abc"]

    def test_unknown_tool_is_logged(self, caplog):
        with caplog.at_level("WARNING", logger="abstracts_explorer.mcp_tools"):
            result = execute_mcp_tool("not_a_tool", {})

        assert "Unknown MCP tool" in json.loads(result)["error"]
        assert "not_a_tool" in caplog.text


def _topic_evolution_mocks():
    """Build shared mock resources for topic-evolution cache tests."""
    mock_em = Mock()
    mock_em.find_ids_within_distance.return_value = [("a1", 0.1)]
    mock_db = Mock()
    mock_db.database_url = "sqlite:///topic-cache.db"
    mock_db.get_years.return_value = [2023]
    mock_db.resolve_paper_uids.return_value = ["a1"]
    mock_db.get_paper_summaries_by_uids.return_value = [
        {
            "uid": "a1",
            "title": "Paper 2023",
            "session": "ML",
            "year": 2023,
            "conference": "NeurIPS",
            "abstract": "",
        }
    ]
    mock_db.get_year_counts.return_value = {2023: {"total_papers": 100, "presentations": 100}}
    return mock_em, mock_db


def _execute_topic_evolution(mock_em, mock_db, topic: str = "transformers") -> str:
    """Execute get_topic_evolution against shared mock resources."""
    with (
        patch("abstracts_explorer.mcp.shared_dependencies.EmbeddingsManager", return_value=mock_em),
        patch("abstracts_explorer.mcp.shared_dependencies.DatabaseManager", return_value=mock_db),
        patch("abstracts_explorer.mcp.shared_dependencies.get_config") as mock_cfg,
    ):
        mock_cfg.return_value = Mock(collection_name="papers")
        return execute_mcp_tool("get_topic_evolution", {"topic_keywords": topic, "conferences": ["NeurIPS"]})


class TestTopicEvolutionWithoutResultCache:
    """Topic evolution recomputes instead of using a whole-result cache."""

    def test_repeated_call_recomputes(self):
        mock_em, mock_db = _topic_evolution_mocks()

        first = _execute_topic_evolution(mock_em, mock_db)
        second = _execute_topic_evolution(mock_em, mock_db)

        assert first == second
        assert mock_em.find_ids_within_distance.call_count == 2
        assert mock_db.get_years.call_count == 2
