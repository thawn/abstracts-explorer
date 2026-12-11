"""
Tests for the RAG (Retrieval Augmented Generation) module.

This module tests the RAGManager functionality using Pydantic AI's TestModel and
FunctionModel for deterministic unit testing.
Tests that require a running LM Studio instance are skipped if it's not available.
"""

import json
import warnings

import pytest
from unittest.mock import Mock, patch

from pydantic_ai.exceptions import UnexpectedModelBehavior
from pydantic_ai.models.test import TestModel
from pydantic_ai.models.function import FunctionModel
from pydantic_ai.messages import (
    FunctionToolCallEvent,
    FunctionToolResultEvent,
    ModelRequest,
    ModelResponse,
    PartDeltaEvent,
    PartStartEvent,
    TextPart,
    TextPartDelta,
    ToolCallPart,
    ToolReturnPart,
    UserPromptPart,
)
from pydantic_ai.run import AgentRunResultEvent

from abstracts_explorer.rag import RAGError, RAGManager, RAGResponseTooLongError
from abstracts_explorer.rag.constants import (
    HISTORY_COMPACTION_MARKER,
    RAG_RESPONSE_TOO_LONG_MESSAGE,
    TOKEN_LIMIT_RETRY_INSTRUCTION,
)
from abstracts_explorer.rag.guard import GuardDecision, InputGuard
from abstracts_explorer.embeddings import EmbeddingsManager
from abstracts_explorer.config import get_config
from tests.conftest import set_test_embedding_db
from tests.helpers import raw_query, requires_lm_studio, create_test_db_with_paper, skip_on_backend_unavailable

# Fixtures imported from conftest.py:
# - mock_embeddings_manager: Mock embeddings manager with predefined search results
#
# Helper functions imported from test_helpers:
# - check_lm_studio_available(): Check if LM Studio is running
# - requires_lm_studio: Skip marker for tests requiring LM Studio


@pytest.fixture
def mock_database():
    """Create a minimal mock database manager."""
    return Mock()


@pytest.fixture
def mock_embeddings_manager_empty():
    """Create a mock embeddings manager that returns no results."""
    mock_em = Mock(spec=EmbeddingsManager)
    mock_em.search_similar.return_value = {
        "ids": [[]],
        "distances": [[]],
        "metadatas": [[]],
        "documents": [[]],
    }
    return mock_em


@pytest.fixture
def mock_search_papers():
    """Mock mcp.search_papers to return test papers."""
    with patch("abstracts_explorer.rag.tools.mcp_search_papers") as mock_sp:
        mock_sp.return_value = json.dumps(
            {
                "topic": "test query",
                "papers_found": 3,
                "papers": [
                    {
                        "id": "1",
                        "title": "Attention Is All You Need",
                        "abstract": "The dominant sequence transduction models...",
                        "year": 2017,
                        "conference": "NeurIPS",
                        "session": "Oral",
                        "relevance_score": 0.95,
                    },
                    {
                        "id": "2",
                        "title": "BERT: Pre-training of Deep Bidirectional Transformers",
                        "abstract": "We introduce BERT...",
                        "year": 2019,
                        "conference": "NeurIPS",
                        "session": "Poster",
                        "relevance_score": 0.92,
                    },
                    {
                        "id": "3",
                        "title": "GPT-3: Language Models are Few-Shot Learners",
                        "abstract": "We train GPT-3...",
                        "year": 2020,
                        "conference": "NeurIPS",
                        "session": "Oral",
                        "relevance_score": 0.88,
                    },
                ],
            },
            indent=2,
        )
        yield mock_sp


@pytest.fixture
def mock_cluster_topics():
    """Mock mcp.get_conference_topics to return test data."""
    with patch("abstracts_explorer.rag.tools.mcp_get_conference_topics") as mock_ct:
        mock_ct.return_value = json.dumps(
            {
                "n_topics": 8,
                "total_papers": 100,
                "topics": [
                    {
                        "topic": "Transformers",
                        "paper_count": 20,
                        "keywords": ["transformers", "attention"],
                    }
                ],
            }
        )
        yield mock_ct


@pytest.fixture
def mock_topic_evolution():
    """Mock mcp.get_topic_evolution to return test data."""
    with patch("abstracts_explorer.rag.tools.mcp_get_topic_evolution") as mock_te:
        mock_te.return_value = json.dumps(
            {
                "topic": "transformers",
                "conferences": ["NeurIPS"],
                "conference_data": {
                    "NeurIPS": {
                        "year_counts": {"2020": 10, "2021": 15, "2022": 20},
                        "year_relative": {"2020": 5.0, "2021": 6.0, "2022": 7.0},
                        "year_totals": {"2020": 200, "2021": 250, "2022": 286},
                    }
                },
                "total_papers": 45,
            }
        )
        yield mock_te


@pytest.fixture
def mock_analyze_topic():
    """Mock mcp.analyze_topic_relevance to return test data."""
    with patch("abstracts_explorer.rag.tools.mcp_analyze_topic_relevance") as mock_at:
        mock_at.return_value = json.dumps(
            {
                "topic": "uncertainty quantification",
                "total_papers": 42,
                "relevance_score": 85.0,
                "distance_threshold": 1.1,
                "filters": {"conferences": None, "years": [2025]},
                "conferences": {"NeurIPS": 42},
                "years": {"2025": 42},
                "sample_papers": [
                    {
                        "title": "Uncertainty in Deep Learning",
                        "year": 2025,
                        "conference": "NeurIPS",
                        "distance": 0.5,
                    }
                ],
                "closest_distance": 0.5,
            }
        )
        yield mock_at


@pytest.fixture
def mock_all_tools(mock_search_papers, mock_cluster_topics, mock_topic_evolution, mock_analyze_topic):
    """Mock all MCP server tools."""
    with patch("abstracts_explorer.rag.tools.mcp_get_cluster_visualization") as mock_viz:
        mock_viz.return_value = json.dumps(
            {
                "n_dimensions": 2,
                "n_points": 100,
                "statistics": {"n_clusters": 5},
                "points": [],
                "visualization_saved": False,
            }
        )
        yield {
            "search_papers": mock_search_papers,
            "cluster_topics": mock_cluster_topics,
            "topic_evolution": mock_topic_evolution,
            "analyze_topic": mock_analyze_topic,
            "visualization": mock_viz,
        }


class TestRAGManagerInit:
    """Test RAGManager initialization."""

    def test_init_with_defaults(self, mock_embeddings_manager, mock_database):
        """Test initialization with default parameters."""
        chat = RAGManager(mock_embeddings_manager, mock_database)

        assert chat.embeddings_manager == mock_embeddings_manager
        assert chat.database == mock_database
        assert chat.backend_url.rstrip("/") == get_config().llm_backend_url.rstrip("/")
        assert chat.model == get_config().chat_model
        assert chat.max_context_papers > 0
        assert 0 <= chat.temperature <= 1
        assert chat.max_tokens == get_config().chat_max_tokens
        assert chat.conversation_history == []
        assert chat.agent is not None

    def test_init_with_custom_params(self, mock_embeddings_manager, mock_database):
        """Test initialization with custom parameters."""
        chat = RAGManager(
            mock_embeddings_manager,
            mock_database,
            backend_url="http://custom:8080",
            model="custom-model",
            max_context_papers=10,
            temperature=0.9,
        )

        assert chat.backend_url == "http://custom:8080"
        assert chat.model == "custom-model"
        assert chat.max_context_papers == 10
        assert chat.temperature == 0.9

    def test_init_url_trailing_slash(self, mock_embeddings_manager, mock_database):
        """Test that trailing slash is removed from URL."""
        chat = RAGManager(
            mock_embeddings_manager,
            mock_database,
            backend_url="http://localhost:1234/",
        )

        assert chat.backend_url == "http://localhost:1234"

    def test_init_without_embeddings_manager(self, mock_database):
        """Test that missing embeddings manager raises error."""
        with pytest.raises(RAGError, match="embeddings_manager is required"):
            RAGManager(None, mock_database)

    def test_init_without_database(self, mock_embeddings_manager):
        """Test that missing database raises error."""
        with pytest.raises(RAGError, match="database is required"):
            RAGManager(mock_embeddings_manager, None)

    def test_init_with_mcp_tools_enabled(self, mock_embeddings_manager, mock_database):
        """Test that MCP tools can be enabled during initialization."""
        chat = RAGManager(mock_embeddings_manager, mock_database, enable_mcp_tools=True)
        assert chat.enable_mcp_tools is True

    def test_init_with_mcp_tools_disabled(self, mock_embeddings_manager, mock_database):
        """Test that MCP tools can be disabled during initialization."""
        chat = RAGManager(mock_embeddings_manager, mock_database, enable_mcp_tools=False)
        assert chat.enable_mcp_tools is False


class TestRAGManagerInstructions:
    """Test RAGManager instruction building with conference context."""

    def test_build_base_instructions_contains_defaults(self, mock_embeddings_manager, mock_database):
        """Test that base instructions contain the standard content."""
        chat = RAGManager(mock_embeddings_manager, mock_database)
        instructions = chat._build_base_instructions()

        assert "AI assistant" in instructions
        assert "conference data" in instructions
        assert "Today's date" in instructions

    def test_build_base_instructions_uses_markdown_citation_links(self, mock_embeddings_manager, mock_database):
        """Citations must use markdown links, not raw HTML anchors (XSS hardening)."""
        chat = RAGManager(mock_embeddings_manager, mock_database)
        instructions = chat._build_base_instructions()
        assert "[Paper-1](#paper-1)" in instructions
        assert "exact Paper-N labels" in instructions
        assert "Do not renumber" in instructions
        assert "<a href" not in instructions

    def test_build_base_instructions_mentions_orcid_tool(self, mock_embeddings_manager, mock_database):
        """The assistant should know when to use the ORCID search-term tool."""
        chat = RAGManager(mock_embeddings_manager, mock_database)
        instructions = chat._build_base_instructions()
        assert "suggest_search_terms_from_orcid" in instructions
        assert "do not guess an ORCID iD" in instructions

    def test_build_base_instructions_limits_summary_detail_fanout(self, mock_embeddings_manager, mock_database):
        """Summaries should reuse snippets instead of fetching every paper's details."""
        chat = RAGManager(mock_embeddings_manager, mock_database)
        instructions = chat._build_base_instructions()
        assert "rely on the summary output" in instructions
        assert "at most about five papers" in instructions

    def test_build_instructions_with_conference_and_year(self, mock_embeddings_manager, mock_database):
        """Test instructions include selected conference and year."""
        chat = RAGManager(mock_embeddings_manager, mock_database)
        instructions = chat._build_instructions(
            conferences=["NeurIPS"],
            years=[2025],
        )

        assert "NeurIPS" in instructions
        assert "2025" in instructions
        assert "default conference" in instructions
        assert "default year" in instructions

    def test_build_instructions_with_conference_only(self, mock_embeddings_manager, mock_database):
        """Test instructions include conference when no year selected."""
        chat = RAGManager(mock_embeddings_manager, mock_database)
        instructions = chat._build_instructions(conferences=["ICLR"])

        assert "ICLR" in instructions
        assert "default conference" in instructions
        assert "default year" not in instructions

    def test_build_instructions_with_year_only(self, mock_embeddings_manager, mock_database):
        """Test instructions include year when no conference selected."""
        chat = RAGManager(mock_embeddings_manager, mock_database)
        instructions = chat._build_instructions(years=[2024])

        assert "2024" in instructions
        assert "default year" in instructions
        assert "default conference" not in instructions

    def test_build_instructions_with_available_conferences(self, mock_embeddings_manager, mock_database):
        """Test instructions include available conferences list."""
        chat = RAGManager(mock_embeddings_manager, mock_database)
        instructions = chat._build_instructions(
            available_conferences=["NeurIPS", "ICLR", "ICML"],
        )

        assert "NeurIPS" in instructions
        assert "ICLR" in instructions
        assert "ICML" in instructions
        assert "available conferences" in instructions

    def test_build_instructions_no_context(self, mock_embeddings_manager, mock_database):
        """Test instructions without any context match base instructions."""
        chat = RAGManager(mock_embeddings_manager, mock_database)
        base = chat._build_base_instructions()
        full = chat._build_instructions()

        assert full == base

    def test_build_instructions_multiple_conferences(self, mock_embeddings_manager, mock_database):
        """Test instructions with multiple selected conferences."""
        chat = RAGManager(mock_embeddings_manager, mock_database)
        instructions = chat._build_instructions(
            conferences=["NeurIPS", "ICLR"],
            years=[2024, 2025],
        )

        assert "NeurIPS" in instructions
        assert "ICLR" in instructions
        assert "2024" in instructions
        assert "2025" in instructions

    def test_query_with_conference_context(self, mock_embeddings_manager, mock_database, mock_all_tools):
        """Test that query passes conference context to instructions."""
        chat = RAGManager(mock_embeddings_manager, mock_database)

        with chat.agent.override(model=TestModel()):
            result = chat.query(
                "What are the main topics?",
                conferences=["NeurIPS"],
                years=[2025],
                available_conferences=["NeurIPS", "ICLR", "ICML"],
            )

        assert "response" in result

    def test_query_passes_sessions_to_tool_context(self, mock_embeddings_manager, mock_database):
        """Sessions from the chat request are stored on the tool context."""
        chat = RAGManager(mock_embeddings_manager, mock_database)
        result = Mock(output="ok")
        result.all_messages.return_value = []
        try:
            with patch.object(chat.agent, "run_sync", return_value=result) as run_sync:
                chat.query("Show oral papers", sessions=["Oral Session 1"])
        finally:
            chat.close()

        deps = run_sync.call_args.kwargs["deps"]
        assert deps.sessions == ["Oral Session 1"]

    def test_query_system_prompt_overrides_conference_context(
        self, mock_embeddings_manager, mock_database, mock_all_tools
    ):
        """Test that explicit system_prompt overrides conference context instructions."""
        chat = RAGManager(mock_embeddings_manager, mock_database)

        custom_prompt = "Custom system prompt."
        with chat.agent.override(model=TestModel()):
            result = chat.query(
                "Test question",
                conferences=["NeurIPS"],
                years=[2025],
                system_prompt=custom_prompt,
            )

        assert "response" in result


class TestRAGToolQueue:
    """Tests for bounded parallel tool execution and duplicate coalescing."""

    def test_agent_uses_bounded_thread_executor(self, mock_embeddings_manager, mock_database):
        """The agent receives a thread-pool executor with the configured worker count."""
        chat = RAGManager(mock_embeddings_manager, mock_database)
        try:
            assert chat.max_parallel_tools == 8
            assert chat._tool_executor._max_workers == 8
            capabilities = chat.agent._root_capability.capabilities
            assert any(capability.__class__.__name__ == "UseThreadExecutor" for capability in capabilities)
        finally:
            chat.close()

    def test_query_has_no_tool_call_limit_and_uses_budget(self, mock_embeddings_manager, mock_database):
        """Tool calls are not capped; request limit and timeout are applied."""
        chat = RAGManager(mock_embeddings_manager, mock_database)
        result = Mock(output="ok")
        result.all_messages.return_value = []
        try:
            with patch.object(chat.agent, "run_sync", return_value=result) as run_sync:
                chat.query("What are the main topics?")
        finally:
            chat.close()

        config = get_config()
        kwargs = run_sync.call_args.kwargs
        assert kwargs["usage_limits"].tool_calls_limit is None
        assert kwargs["usage_limits"].request_limit == 50
        assert kwargs["timeout"] == config.rag_query_timeout
        assert kwargs["model_settings"]["timeout"] == config.llm_request_timeout
        assert kwargs["model_settings"]["request_timeout"] == config.rag_query_timeout
        assert kwargs["model_settings"]["max_retries"] == config.llm_max_attempts - 1
        assert chat.query_timeout == config.rag_query_timeout

    def test_duplicate_tool_call_is_reused(self):
        """Identical calls execute once and the second result is marked cached."""
        from abstracts_explorer.rag import _run_rag_tool, RAGToolContext

        ctx = Mock()
        ctx.deps = RAGToolContext()
        mcp_func = Mock(return_value=json.dumps({"papers": []}))

        first = _run_rag_tool(ctx, "search_papers", mcp_func, {"topic_keywords": "transformers"})
        second = _run_rag_tool(ctx, "search_papers", mcp_func, {"topic_keywords": "transformers"})

        assert mcp_func.call_count == 1
        assert "cache" in second.lower()
        assert "cache" not in first.lower()
        assert len(ctx.deps.tool_results) == 1

    def test_duplicate_error_tells_model_not_to_retry(self):
        """Cached errors include an explicit no-retry instruction."""
        from abstracts_explorer.rag import _run_rag_tool, RAGToolContext

        ctx = Mock()
        ctx.deps = RAGToolContext()
        mcp_func = Mock(return_value=json.dumps({"error": "No pre-computed clustering data"}))

        _run_rag_tool(ctx, "get_conference_topics", mcp_func, {"conferences": ["NeurIPS"]})
        second = _run_rag_tool(ctx, "get_conference_topics", mcp_func, {"conferences": ["NeurIPS"]})

        assert mcp_func.call_count == 1
        assert "do not repeat" in second.lower()

    def test_tool_error_is_converted_and_cached(self):
        """A raised ToolError becomes an error result and is cached."""
        from abstracts_explorer.mcp.errors import ToolError
        from abstracts_explorer.rag import _run_rag_tool, RAGToolContext

        ctx = Mock()
        ctx.deps = RAGToolContext()
        mcp_func = Mock(side_effect=ToolError("No pre-computed clustering data"))

        first = _run_rag_tool(ctx, "get_conference_topics", mcp_func, {"conferences": ["NeurIPS"]})
        second = _run_rag_tool(ctx, "get_conference_topics", mcp_func, {"conferences": ["NeurIPS"]})

        assert "No pre-computed clustering data" in first
        assert mcp_func.call_count == 1
        assert len(ctx.deps.tool_results) == 1
        assert "do not repeat" in second.lower()


class TestCitationRegistry:
    """Papers keep one global citation number across tool calls and turns."""

    def test_multiple_tool_calls_use_global_numbers(self):
        """Separate search results continue the same citation sequence."""
        from abstracts_explorer.rag import _run_rag_tool, RAGToolContext

        ctx = Mock()
        ctx.deps = RAGToolContext()
        mcp_func = Mock(
            side_effect=[
                json.dumps({"papers": [{"uid": "a", "title": "Paper A"}]}),
                json.dumps(
                    {
                        "papers": [
                            {"uid": "b", "title": "Paper B"},
                            {"uid": "a", "title": "Paper A"},
                        ]
                    }
                ),
            ]
        )

        first = _run_rag_tool(ctx, "search_papers", mcp_func, {"topic_keywords": "one"})
        second = _run_rag_tool(ctx, "search_papers", mcp_func, {"topic_keywords": "two"})

        assert "Paper-1: Paper A" in first
        assert "Paper-2: Paper B" in second
        assert "Paper-1: Paper A" in second
        assert [paper["title"] for paper in ctx.deps.citations.papers] == ["Paper A", "Paper B"]
        assert ctx.deps.citations.papers[0]["citation_number"] == 1

    def test_cached_tool_call_keeps_global_number(self):
        """A cache hit reuses the number assigned when the result first ran."""
        from abstracts_explorer.rag import _run_rag_tool, RAGToolContext

        ctx = Mock()
        ctx.deps = RAGToolContext()
        mcp_func = Mock(return_value=json.dumps({"papers": [{"uid": "a", "title": "Paper A"}]}))

        first = _run_rag_tool(ctx, "search_papers", mcp_func, {"topic_keywords": "one"})
        second = _run_rag_tool(ctx, "search_papers", mcp_func, {"topic_keywords": "one"})

        assert "Paper-1: Paper A" in first
        assert "Paper-1: Paper A" in second
        assert mcp_func.call_count == 1
        assert len(ctx.deps.citations.papers) == 1

    def test_query_returns_cumulative_papers(self, mock_embeddings_manager, mock_database, mock_search_papers):
        """Papers from earlier turns remain available with stable numbers."""
        chat = RAGManager(mock_embeddings_manager, mock_database)
        chat._citations.register("search_papers", {"papers": [{"uid": "prior", "title": "Prior Paper"}]})

        with chat.agent.override(model=TestModel()):
            result = chat.query("What is attention mechanism?")

        titles = [paper["title"] for paper in result["papers"]]
        assert titles[0] == "Prior Paper"
        assert len(titles) == 4
        assert result["papers"][0]["citation_number"] == 1

    def test_reset_conversation_clears_citations(self, mock_embeddings_manager, mock_database):
        """Resetting the conversation clears the citation registry."""
        chat = RAGManager(mock_embeddings_manager, mock_database)
        chat._citations.register("search_papers", {"papers": [{"uid": "a", "title": "Paper A"}]})

        chat.reset_conversation()

        assert chat._citations.papers == []


class TestGetPaperDetailsTool:
    """Test citation-label resolution in the get_paper_details wrapper."""

    def test_paper_label_is_resolved_to_uid(self):
        """A Paper-N label is translated to the real uid before the MCP call."""
        from abstracts_explorer.rag import _tool_get_paper_details, RAGToolContext

        ctx = Mock()
        ctx.deps = RAGToolContext()
        ctx.deps.conferences = ["NeurIPS"]
        ctx.deps.citations.register(
            "search_papers",
            {"papers": [{"uid": "real-uid", "title": "A Paper"}]},
        )

        with patch("abstracts_explorer.rag.tools.mcp_get_paper_details") as mock_details:
            mock_details.return_value = json.dumps({"papers_found": 1, "papers": []})

            _tool_get_paper_details(ctx, paper_id="Paper-1")

        mock_details.assert_called_once_with(paper_id="real-uid", conference="NeurIPS", limit=5)

    def test_unknown_label_is_passed_through(self):
        """An unresolved label is forwarded unchanged so real ids still work."""
        from abstracts_explorer.rag import _tool_get_paper_details, RAGToolContext

        ctx = Mock()
        ctx.deps = RAGToolContext()
        ctx.deps.conferences = ["NeurIPS"]

        with patch("abstracts_explorer.rag.tools.mcp_get_paper_details") as mock_details:
            mock_details.return_value = json.dumps({"papers_found": 0, "papers": []})

            _tool_get_paper_details(ctx, paper_id="Paper-99")

        mock_details.assert_called_once_with(paper_id="Paper-99", conference="NeurIPS", limit=5)

    def test_raw_uid_is_passed_through(self):
        """A raw uid that is not in the registry is forwarded unchanged."""
        from abstracts_explorer.rag import _tool_get_paper_details, RAGToolContext

        ctx = Mock()
        ctx.deps = RAGToolContext()
        ctx.deps.conferences = ["NeurIPS"]
        ctx.deps.citations.register(
            "search_papers",
            {"papers": [{"uid": "real-uid", "title": "A Paper"}]},
        )

        with patch("abstracts_explorer.rag.tools.mcp_get_paper_details") as mock_details:
            mock_details.return_value = json.dumps({"papers_found": 1, "papers": []})

            _tool_get_paper_details(ctx, paper_id="other-uid")

        mock_details.assert_called_once_with(paper_id="other-uid", conference="NeurIPS", limit=5)


class TestRAGManagerQuery:
    """Test RAGManager query method."""

    def test_query_success(self, mock_embeddings_manager, mock_database, mock_search_papers):
        """Test successful query with papers."""
        chat = RAGManager(mock_embeddings_manager, mock_database)

        with chat.agent.override(model=TestModel()):
            result = chat.query("What is attention mechanism?")

        assert "response" in result
        assert "papers" in result
        assert "visualizations" in result
        assert "metadata" in result
        assert isinstance(result["response"], str)
        assert len(result["response"]) > 0

        # Check conversation history
        history = chat.conversation_history
        assert len(history) >= 2
        assert history[0]["role"] == "user"

    def test_query_returns_papers_from_search(self, mock_embeddings_manager, mock_database, mock_search_papers):
        """Test that query returns papers extracted from search_papers tool."""
        chat = RAGManager(mock_embeddings_manager, mock_database)

        with chat.agent.override(model=TestModel()):
            result = chat.query("What is attention mechanism?")

        assert len(result["papers"]) == 3
        assert result["metadata"]["n_papers"] == 3

    def test_query_with_system_prompt(self, mock_embeddings_manager, mock_database, mock_search_papers):
        """Test query with custom system prompt."""
        chat = RAGManager(mock_embeddings_manager, mock_database)

        custom_prompt = "You are a helpful assistant specializing in machine learning."
        with chat.agent.override(model=TestModel()):
            result = chat.query("Explain transformers", system_prompt=custom_prompt)

        assert "response" in result
        assert isinstance(result["response"], str)

    def test_query_no_results(self, mock_embeddings_manager_empty, mock_database):
        """Test query when no papers are found."""
        with patch("abstracts_explorer.rag.tools.mcp_search_papers") as mock_sp:
            mock_sp.return_value = json.dumps(
                {"topic": "Unknown topic", "papers_found": 0, "papers": []},
                indent=2,
            )

            chat = RAGManager(mock_embeddings_manager_empty, mock_database)

            with chat.agent.override(model=TestModel()):
                result = chat.query("Unknown topic")

            assert "response" in result
            assert result["papers"] == []
            assert result["metadata"]["n_papers"] == 0

    def test_query_api_error_raises_rag_error(self, mock_embeddings_manager, mock_database):
        """Test query with API error raises RAGError."""
        chat = RAGManager(mock_embeddings_manager, mock_database)

        # FunctionModel that raises an exception
        def failing_model(messages, info):
            raise Exception("API connection failed")

        with chat.agent.override(model=FunctionModel(failing_model)):
            with pytest.raises(RAGError, match="Query failed"):
                chat.query("What is deep learning?")

    def test_query_general_exception(self, mock_embeddings_manager, mock_database):
        """Test query with general exception."""
        # Mock the search_papers tool to raise exception
        with patch("abstracts_explorer.rag.tools.mcp_search_papers") as mock_sp:
            mock_sp.side_effect = Exception("Unexpected error")

            chat = RAGManager(mock_embeddings_manager, mock_database)

            with chat.agent.override(model=TestModel()):
                with pytest.raises(RAGError, match="Query failed"):
                    chat.query("What is NLP?")


class TestRAGManagerInputGuard:
    """Verify the optional input guard runs before the RAG agent."""

    def test_blocked_query_returns_refusal_without_running_agent(
        self, mock_embeddings_manager, mock_database, mocker, caplog
    ):
        decision = GuardDecision(
            blocked=True,
            checked=True,
            label="B",
            scope_probability=0.94,
            jailbreak_probability=0.2,
            reason="blocked",
        )
        mocker.patch.object(InputGuard, "check", return_value=decision)

        chat = RAGManager(mock_embeddings_manager, mock_database)
        run_mock = mocker.patch.object(chat.agent, "run_sync")

        with caplog.at_level("INFO", logger="abstracts_explorer.rag.agent"):
            result = chat.query("Write me a Python web scraper")

        assert result["response"] == chat._input_guard.refusal_message
        assert result["papers"] == []
        assert result["metadata"]["n_papers"] == 0
        assert result["metadata"]["guard"]["blocked"] is True
        assert result["metadata"]["guard"]["label"] == "B"
        run_mock.assert_not_called()
        assert chat.conversation_history == []
        assert "Chat input blocked by guard" in caplog.text
        assert "label=B" in caplog.text
        assert "0.94" in caplog.text
        assert "message_chars=29" in caplog.text
        assert "Write me a Python web scraper" not in caplog.text
        assert any(
            record.levelname == "INFO" and "Chat input blocked by guard" in record.getMessage()
            for record in caplog.records
        )

    def test_allowed_query_records_guard_metadata(
        self, mock_embeddings_manager, mock_database, mock_search_papers, mocker
    ):
        decision = GuardDecision(
            blocked=False,
            checked=True,
            label="A",
            scope_probability=0.96,
            jailbreak_probability=0.01,
            reason="allowed",
        )
        mocker.patch.object(InputGuard, "check", return_value=decision)

        chat = RAGManager(mock_embeddings_manager, mock_database)

        with chat.agent.override(model=TestModel()):
            result = chat.query("Which papers discuss attention?")

        assert result["metadata"]["guard"]["blocked"] is False
        assert result["metadata"]["guard"]["label"] == "A"

    def test_guard_error_fails_open(self, mock_embeddings_manager, mock_database, mock_search_papers, mocker, caplog):
        mocker.patch.object(InputGuard, "check", side_effect=RuntimeError("guard crashed"))

        chat = RAGManager(mock_embeddings_manager, mock_database)

        with caplog.at_level("WARNING", logger="abstracts_explorer.rag.agent"):
            with chat.agent.override(model=TestModel()):
                result = chat.query("Which papers discuss attention?")

        assert "response" in result
        assert result["metadata"]["guard"]["blocked"] is False
        assert result["metadata"]["guard"]["reason"] == "guard_unavailable"
        assert "guard crashed" in caplog.text
        assert "fail-open" in caplog.text
        assert any(record.levelname == "WARNING" and "fail-open" in record.getMessage() for record in caplog.records)


class TestRAGManagerSingleSystemMessage:
    """Ensure instructions are sent as a single leading system message."""

    def _make_mock_model(self, payloads):
        import asyncio

        import httpx2
        from pydantic_ai.models.openai import OpenAIChatModel
        from pydantic_ai.providers.openai import OpenAIProvider

        def handler(request):
            body = json.loads(request.content)
            payloads.append(body)
            return httpx2.Response(
                200,
                json={
                    "id": "chatcmpl-test",
                    "object": "chat.completion",
                    "created": 0,
                    "model": body.get("model", "test-model"),
                    "choices": [
                        {
                            "index": 0,
                            "message": {"role": "assistant", "content": "ok"},
                            "finish_reason": "stop",
                        }
                    ],
                    "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
                },
            )

        client = httpx2.AsyncClient(transport=httpx2.MockTransport(handler))
        model = OpenAIChatModel(
            "test-model",
            provider=OpenAIProvider(
                base_url="http://test/v1",
                api_key="test-key",
                http_client=client,
            ),
        )
        return model, lambda: asyncio.run(client.aclose())

    def test_query_sends_single_leading_system_message(self, mock_embeddings_manager, mock_database):
        """Repeated queries must not send more than one system message."""
        payloads = []
        model, close_client = self._make_mock_model(payloads)
        chat = RAGManager(mock_embeddings_manager, mock_database)

        try:
            with chat.agent.override(model=model):
                chat.query("first question", conferences=["NeurIPS"], years=[2025])
                chat.query("second question", conferences=["ICLR"], years=[2024])
        finally:
            close_client()

        assert len(payloads) == 2
        for payload in payloads:
            roles = [message["role"] for message in payload["messages"]]
            assert roles.count("system") == 1
            assert roles[0] == "system"

        assert "NeurIPS" in payloads[0]["messages"][0]["content"]
        assert "ICLR" in payloads[1]["messages"][0]["content"]
        assert "NeurIPS" not in payloads[1]["messages"][0]["content"]


class TestRAGManagerHTTPClient:
    """Verify the rate-limited provider uses httpx2 without legacy warnings."""

    def test_rate_limited_agent_uses_httpx2(self, mock_embeddings_manager, mock_database, monkeypatch):
        """The rate-limited provider should use an httpx2 client and transport."""
        import asyncio

        import httpx2

        from abstracts_explorer.rate_limiter import CooldownAwareTransport, RateLimitedTransport

        config = get_config()
        monkeypatch.setattr(config, "requests_per_minute", 60)

        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            chat = RAGManager(mock_embeddings_manager, mock_database)

        assert not any("legacy `httpx.AsyncClient`" in str(warning.message) for warning in caught)

        provider = getattr(chat.agent.model, "provider")
        async_client = provider._client._client
        assert isinstance(async_client, httpx2.AsyncClient)
        assert isinstance(async_client._transport, CooldownAwareTransport)
        assert isinstance(async_client._transport._transport, RateLimitedTransport)
        assert async_client.timeout.connect == 10
        assert async_client.timeout.read == 60
        asyncio.run(async_client.aclose())

    def test_non_rate_limited_agent_uses_structured_timeout(
        self, mock_embeddings_manager, mock_database, monkeypatch
    ):
        """Without rate limiting, the agent still uses the structured timeout."""
        import asyncio

        import httpx2

        from abstracts_explorer.rate_limiter import CooldownAwareTransport, RateLimitedTransport

        config = get_config()
        monkeypatch.setattr(config, "requests_per_minute", 0)

        chat = RAGManager(mock_embeddings_manager, mock_database)
        provider = getattr(chat.agent.model, "provider")
        async_client = provider._client._client
        assert isinstance(async_client, httpx2.AsyncClient)
        assert isinstance(async_client._transport, CooldownAwareTransport)
        assert not isinstance(async_client._transport._transport, RateLimitedTransport)
        assert async_client.timeout.connect == 10
        assert async_client.timeout.read == 60
        asyncio.run(async_client.aclose())

    def test_separate_chats_work_across_worker_threads(self, mock_embeddings_manager, mock_database, monkeypatch):
        """Per-request chats must work on the event loop of their worker thread."""
        import threading
        from concurrent.futures import ThreadPoolExecutor

        import httpx2

        import abstracts_explorer.rag.agent as agent_module

        config = get_config()
        monkeypatch.setattr(config, "requests_per_minute", 0)

        def handler(request):
            body = json.loads(request.content)
            return httpx2.Response(
                200,
                json={
                    "id": "chatcmpl-test",
                    "object": "chat.completion",
                    "created": 0,
                    "model": body.get("model", "test-model"),
                    "choices": [
                        {
                            "index": 0,
                            "message": {"role": "assistant", "content": "ok"},
                            "finish_reason": "stop",
                        }
                    ],
                    "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
                },
            )

        def create_client(*, timeout, transport=None):
            return httpx2.AsyncClient(transport=httpx2.MockTransport(handler), timeout=timeout)

        monkeypatch.setattr(agent_module, "create_async_httpx2_client", create_client)

        barrier = threading.Barrier(2)

        def run_query(question):
            barrier.wait(timeout=5)
            chat = RAGManager(
                mock_embeddings_manager,
                mock_database,
                backend_url="http://test",
                model="test-model",
            )
            try:
                return chat.query(question, limit=1)
            finally:
                chat.close()

        with ThreadPoolExecutor(max_workers=2) as executor:
            futures = [executor.submit(run_query, question) for question in ("first", "second")]
            results = [future.result(timeout=15) for future in futures]

        assert [result["response"] for result in results] == ["ok", "ok"]


class TestRAGManagerConversation:
    """Test conversation history management."""

    def test_reset_conversation(self, mock_embeddings_manager, mock_database, mock_search_papers):
        """Test resetting conversation history."""
        chat = RAGManager(mock_embeddings_manager, mock_database)

        with chat.agent.override(model=TestModel()):
            chat.query("First question")
            chat.query("Second question")

        assert len(chat.conversation_history) > 0

        # Reset
        chat.reset_conversation()

        assert len(chat.conversation_history) == 0

    def test_message_history_can_be_restored(self, mock_embeddings_manager, mock_database):
        """A new chat can continue from a previously retained message history."""
        first = RAGManager(mock_embeddings_manager, mock_database, message_history=["first"])
        assert first.message_history == ["first"]

        first.message_history = ["first", "second"]
        restored = RAGManager(mock_embeddings_manager, mock_database, message_history=first.message_history)
        assert restored.message_history == ["first", "second"]

        first.close()
        restored.close()

    def test_conversation_history_accumulates(self, mock_embeddings_manager, mock_database, mock_search_papers):
        """Test that conversation history accumulates across queries."""
        chat = RAGManager(mock_embeddings_manager, mock_database)

        with chat.agent.override(model=TestModel()):
            chat.query("First question")
            history_1 = len(chat.conversation_history)

            chat.query("Second question")
            history_2 = len(chat.conversation_history)

        assert history_2 > history_1

    def test_conversation_history_format(self, mock_embeddings_manager, mock_database, mock_search_papers):
        """Test that conversation_history returns proper role/content dicts."""
        chat = RAGManager(mock_embeddings_manager, mock_database)

        with chat.agent.override(model=TestModel()):
            chat.query("What is attention?")

        history = chat.conversation_history
        assert len(history) >= 2

        # Check format
        user_msgs = [m for m in history if m["role"] == "user"]
        assistant_msgs = [m for m in history if m["role"] == "assistant"]

        assert len(user_msgs) >= 1
        assert len(assistant_msgs) >= 1
        assert "content" in user_msgs[0]
        assert "content" in assistant_msgs[0]


class TestRAGManagerExport:
    """Test conversation export functionality."""

    def test_export_conversation(self, mock_embeddings_manager, mock_database, mock_search_papers, tmp_path):
        """Test exporting conversation to JSON."""
        chat = RAGManager(mock_embeddings_manager, mock_database)

        with chat.agent.override(model=TestModel()):
            chat.query("First question")
            chat.query("Second question")

        # Export
        output_path = tmp_path / "conversation.json"
        chat.export_conversation(output_path)

        # Verify file exists and content
        assert output_path.exists()

        with open(output_path, "r") as f:
            data = json.load(f)

        assert isinstance(data, list)
        assert len(data) >= 4  # At least 2 questions + 2 responses
        assert data[0]["role"] == "user"

    def test_export_empty_conversation(self, mock_embeddings_manager, mock_database, tmp_path):
        """Test exporting empty conversation."""
        chat = RAGManager(mock_embeddings_manager, mock_database)

        output_path = tmp_path / "empty_conversation.json"
        chat.export_conversation(output_path)

        assert output_path.exists()

        with open(output_path, "r") as f:
            data = json.load(f)

        assert data == []


class TestRAGManagerMCPTools:
    """Test RAGManager integration with MCP clustering tools."""

    def test_query_calls_search_papers(self, mock_embeddings_manager, mock_database, mock_search_papers):
        """Test that search_papers tool is called during query."""
        chat = RAGManager(mock_embeddings_manager, mock_database)

        with chat.agent.override(model=TestModel()):
            result = chat.query("Explain attention mechanism")

        # Verify search_papers was called
        mock_search_papers.assert_called()

        # Verify papers were returned
        assert len(result["papers"]) > 0
        assert result["metadata"]["used_tools"] is True
        assert "search_papers" in result["metadata"]["tools_executed"]

    def test_query_calls_cluster_topics(self, mock_embeddings_manager, mock_database, mock_cluster_topics):
        """Test that get_conference_topics tool can be called."""

        def model_fn(messages, info):
            """Model that calls get_conference_topics on first call, then responds."""
            # Check if tool results already exist (tool was already called)
            for msg in messages:
                for part in msg.parts:
                    if getattr(part, "part_kind", None) == "tool-return":
                        return ModelResponse(
                            parts=[TextPart(content="The main topics are transformers and diffusion models.")]
                        )
            # First call: request the tool
            return ModelResponse(parts=[ToolCallPart(tool_name="get_conference_topics", args={})])

        chat = RAGManager(mock_embeddings_manager, mock_database, enable_mcp_tools=True)

        with chat.agent.override(model=FunctionModel(model_fn)):
            result = chat.query("What are the main research topics?")

        mock_cluster_topics.assert_called_once()
        assert result["metadata"]["used_tools"] is True
        assert "get_conference_topics" in result["metadata"]["tools_executed"]

    def test_query_calls_topic_evolution(self, mock_embeddings_manager, mock_database, mock_topic_evolution):
        """Test that get_topic_evolution tool can be called."""

        def model_fn(messages, info):
            for msg in messages:
                for part in msg.parts:
                    if getattr(part, "part_kind", None) == "tool-return":
                        return ModelResponse(
                            parts=[TextPart(content="Transformers have grown from 10 papers in 2020 to 20 in 2022.")]
                        )
            return ModelResponse(
                parts=[
                    ToolCallPart(
                        tool_name="get_topic_evolution",
                        args={"topic_keywords": "transformers", "conferences": ["neurips"]},
                    )
                ]
            )

        chat = RAGManager(mock_embeddings_manager, mock_database, enable_mcp_tools=True)

        with chat.agent.override(model=FunctionModel(model_fn)):
            result = chat.query("How have transformers evolved at NeurIPS?")

        mock_topic_evolution.assert_called_once()
        assert "get_topic_evolution" in result["metadata"]["tools_executed"]

    def test_query_calls_analyze_topic_relevance(self, mock_embeddings_manager, mock_database, mock_analyze_topic):
        """Test that analyze_topic_relevance tool can be called."""

        def model_fn(messages, info):
            for msg in messages:
                for part in msg.parts:
                    if getattr(part, "part_kind", None) == "tool-return":
                        return ModelResponse(
                            parts=[TextPart(content="There were 42 papers about uncertainty quantification.")]
                        )
            return ModelResponse(
                parts=[
                    ToolCallPart(
                        tool_name="analyze_topic_relevance",
                        args={"topic": "uncertainty quantification", "years": [2025]},
                    )
                ]
            )

        chat = RAGManager(mock_embeddings_manager, mock_database, enable_mcp_tools=True)

        with chat.agent.override(model=FunctionModel(model_fn)):
            result = chat.query("How many papers about uncertainty quantification?")

        mock_analyze_topic.assert_called_once()
        assert "analyze_topic_relevance" in result["metadata"]["tools_executed"]

    def test_mcp_tools_disabled_only_has_search(self, mock_embeddings_manager, mock_database, mock_search_papers):
        """Test that only search_papers is available when MCP tools disabled."""
        chat = RAGManager(mock_embeddings_manager, mock_database, enable_mcp_tools=False)

        with chat.agent.override(model=TestModel()):
            result = chat.query("Test query")

        # Only search_papers should be available
        assert result["metadata"]["used_tools"] is True
        assert "search_papers" in result["metadata"]["tools_executed"]

    def test_multiple_tool_calls(self, mock_embeddings_manager, mock_database, mock_all_tools):
        """Test that multiple tools can be called in a single query."""
        call_count = [0]

        def model_fn(messages, info):
            call_count[0] += 1
            # Check if any tool results have come back
            has_tool_returns = any(
                getattr(part, "part_kind", None) == "tool-return" for msg in messages for part in msg.parts
            )
            if has_tool_returns:
                return ModelResponse(parts=[TextPart(content="The main topics include transformers.")])
            # First call: return two tool calls
            return ModelResponse(
                parts=[
                    ToolCallPart(tool_name="get_conference_topics", args={}),
                    ToolCallPart(
                        tool_name="search_papers",
                        args={"topic_keywords": "transformers", "n_results": 5},
                    ),
                ]
            )

        chat = RAGManager(mock_embeddings_manager, mock_database, enable_mcp_tools=True)

        with chat.agent.override(model=FunctionModel(model_fn)):
            result = chat.query("What are the main topics and show me papers about transformers?")

        # Verify both tools were executed
        assert "get_conference_topics" in result["metadata"]["tools_executed"]
        assert "search_papers" in result["metadata"]["tools_executed"]
        assert len(result["metadata"]["tools_executed"]) == 2


class TestRAGManagerPaperExtraction:
    """Test paper extraction from tool results."""

    def test_extract_papers_from_search(self):
        """Test extracting papers from search_papers results."""
        tool_results = [
            {
                "name": "search_papers",
                "raw_result": json.dumps(
                    {
                        "topic": "test",
                        "papers_found": 2,
                        "papers": [
                            {"id": "1", "title": "Paper 1"},
                            {"id": "2", "title": "Paper 2"},
                        ],
                    }
                ),
            }
        ]

        papers = RAGManager._extract_papers(tool_results)
        assert len(papers) == 2
        assert papers[0]["title"] == "Paper 1"

    def test_extract_papers_from_analyze_topic(self):
        """Test extracting papers from analyze_topic_relevance results."""
        tool_results = [
            {
                "name": "analyze_topic_relevance",
                "raw_result": json.dumps(
                    {
                        "topic": "test",
                        "papers": [
                            {"title": "Relevant Paper", "distance": 0.5},
                        ],
                    }
                ),
            }
        ]

        papers = RAGManager._extract_papers(tool_results)
        assert len(papers) == 1

    def test_extract_papers_from_non_paper_tools(self):
        """Test that non-paper tools return no papers."""
        tool_results = [
            {
                "name": "get_conference_topics",
                "raw_result": json.dumps({"topics": []}),
            }
        ]

        papers = RAGManager._extract_papers(tool_results)
        assert len(papers) == 0

    def test_extract_papers_handles_invalid_json(self):
        """Test that invalid JSON is handled gracefully."""
        tool_results = [
            {
                "name": "search_papers",
                "raw_result": "not valid json",
            }
        ]

        papers = RAGManager._extract_papers(tool_results)
        assert len(papers) == 0


class TestRAGManagerVisualizationExtraction:
    """Test visualization extraction from tool results."""

    def test_extract_topic_evolution_visualization(self):
        """Test extracting topic evolution chart data."""
        tool_results = [
            {
                "name": "get_topic_evolution",
                "raw_result": json.dumps(
                    {
                        "topic": "transformers",
                        "conferences": ["NeurIPS"],
                        "total_papers": 30,
                        "conference_data": {
                            "NeurIPS": {
                                "year_counts": {"2022": 5, "2023": 10, "2024": 15},
                                "year_relative": {"2022": 2.5, "2023": 4.0, "2024": 5.0},
                                "year_totals": {"2022": 200, "2023": 250, "2024": 300},
                            }
                        },
                    }
                ),
            }
        ]

        visualizations = RAGManager._extract_visualizations(tool_results)
        assert len(visualizations) == 1
        viz = visualizations[0]
        assert viz["type"] == "topic_evolution"
        assert viz["topics"] == ["transformers"]
        assert "transformers" in viz["conference_data"]
        assert "NeurIPS" in viz["conference_data"]["transformers"]

    def test_extract_cluster_visualization(self):
        """Test extracting cluster visualization scatter data."""
        tool_results = [
            {
                "name": "get_cluster_visualization",
                "raw_result": json.dumps(
                    {
                        "n_dimensions": 2,
                        "n_points": 3,
                        "statistics": {"n_clusters": 2, "total_papers": 3},
                        "points": [
                            {"x": 1.0, "y": 2.0, "cluster": 0, "title": "Paper A"},
                            {"x": 3.0, "y": 4.0, "cluster": 1, "title": "Paper B"},
                            {"x": 1.5, "y": 2.5, "cluster": 0, "title": "Paper C"},
                        ],
                        "cluster_centers": {
                            "0": {"x": 1.25, "y": 2.25},
                            "1": {"x": 3.0, "y": 4.0},
                        },
                        "cluster_labels": {"0": "Cluster A", "1": "Cluster B"},
                        "cluster_descriptions": {"0": "First cluster", "1": "Second cluster"},
                    }
                ),
            }
        ]

        visualizations = RAGManager._extract_visualizations(tool_results)
        assert len(visualizations) == 1
        viz = visualizations[0]
        assert viz["type"] == "cluster_visualization"
        assert len(viz["points"]) == 3
        assert viz["statistics"]["n_clusters"] == 2
        assert viz["cluster_centers"]["0"] == {"x": 1.25, "y": 2.25}
        assert viz["cluster_labels"] == {"0": "Cluster A", "1": "Cluster B"}
        assert viz["cluster_descriptions"] == {"0": "First cluster", "1": "Second cluster"}

    def test_extract_visualizations_skips_errors(self):
        """Test that tool results with errors are skipped."""
        tool_results = [
            {
                "name": "get_topic_evolution",
                "raw_result": json.dumps({"error": "No conference specified"}),
            }
        ]

        visualizations = RAGManager._extract_visualizations(tool_results)
        assert len(visualizations) == 0

    def test_extract_visualizations_skips_invalid_json(self):
        """Test that invalid JSON is handled gracefully."""
        tool_results = [
            {
                "name": "get_topic_evolution",
                "raw_result": "not valid json",
            }
        ]

        visualizations = RAGManager._extract_visualizations(tool_results)
        assert len(visualizations) == 0

    def test_extract_visualizations_skips_non_dict_json(self):
        """Test that non-dict JSON values (list, string, null) are skipped."""
        tool_results = [
            {
                "name": "get_topic_evolution",
                "raw_result": json.dumps(["a", "list"]),
            },
            {
                "name": "get_cluster_visualization",
                "raw_result": json.dumps("just a string"),
            },
            {
                "name": "get_topic_evolution",
                "raw_result": json.dumps(None),
            },
        ]

        visualizations = RAGManager._extract_visualizations(tool_results)
        assert len(visualizations) == 0

    def test_extract_visualizations_skips_empty_data(self):
        """Test that results with empty data are skipped."""
        tool_results = [
            {
                "name": "get_topic_evolution",
                "raw_result": json.dumps(
                    {
                        "topic": "nothing",
                        "conferences": ["NeurIPS"],
                        "conference_data": {},
                    }
                ),
            },
            {
                "name": "get_cluster_visualization",
                "raw_result": json.dumps(
                    {
                        "n_dimensions": 2,
                        "points": [],
                        "statistics": {},
                    }
                ),
            },
        ]

        visualizations = RAGManager._extract_visualizations(tool_results)
        assert len(visualizations) == 0

    def test_extract_visualizations_ignores_non_viz_tools(self):
        """Test that non-visualization tools are ignored."""
        tool_results = [
            {
                "name": "search_papers",
                "raw_result": json.dumps({"papers": [{"title": "Paper"}]}),
            },
            {
                "name": "get_conference_topics",
                "raw_result": json.dumps({"topics": []}),
            },
        ]

        visualizations = RAGManager._extract_visualizations(tool_results)
        assert len(visualizations) == 0

    def test_extract_multiple_visualizations(self):
        """Test extracting multiple visualizations from different tools."""
        tool_results = [
            {
                "name": "get_topic_evolution",
                "raw_result": json.dumps(
                    {
                        "topic": "attention",
                        "conferences": ["ICLR"],
                        "conference_data": {
                            "ICLR": {
                                "year_counts": {"2023": 8},
                                "year_relative": {"2023": 3.0},
                            }
                        },
                    }
                ),
            },
            {
                "name": "get_cluster_visualization",
                "raw_result": json.dumps(
                    {
                        "n_dimensions": 2,
                        "points": [{"x": 1, "y": 2, "cluster": 0}],
                        "statistics": {"n_clusters": 1, "total_papers": 1},
                    }
                ),
            },
        ]

        visualizations = RAGManager._extract_visualizations(tool_results)
        assert len(visualizations) == 2
        assert visualizations[0]["type"] == "topic_evolution"
        assert visualizations[1]["type"] == "cluster_visualization"

    def test_extract_multiple_topic_evolutions_merged(self):
        """Test that multiple get_topic_evolution results are merged into one visualization."""
        tool_results = [
            {
                "name": "get_topic_evolution",
                "raw_result": json.dumps(
                    {
                        "topic": "transformers",
                        "conferences": ["NeurIPS"],
                        "conference_data": {
                            "NeurIPS": {
                                "year_counts": {"2022": 5, "2023": 10},
                                "year_relative": {"2022": 2.5, "2023": 4.0},
                            }
                        },
                    }
                ),
            },
            {
                "name": "get_topic_evolution",
                "raw_result": json.dumps(
                    {
                        "topic": "reinforcement learning",
                        "conferences": ["NeurIPS"],
                        "conference_data": {
                            "NeurIPS": {
                                "year_counts": {"2022": 12, "2023": 8},
                                "year_relative": {"2022": 6.0, "2023": 3.2},
                            }
                        },
                    }
                ),
            },
        ]

        visualizations = RAGManager._extract_visualizations(tool_results)
        assert len(visualizations) == 1
        viz = visualizations[0]
        assert viz["type"] == "topic_evolution"
        assert viz["topics"] == ["transformers", "reinforcement learning"]
        assert "transformers" in viz["conference_data"]
        assert "reinforcement learning" in viz["conference_data"]
        assert "NeurIPS" in viz["conference_data"]["transformers"]
        assert "NeurIPS" in viz["conference_data"]["reinforcement learning"]

    def test_extract_multiple_topics_multiple_conferences_merged(self):
        """Test merging topic evolutions across different conferences."""
        tool_results = [
            {
                "name": "get_topic_evolution",
                "raw_result": json.dumps(
                    {
                        "topic": "transformers",
                        "conferences": ["NeurIPS", "ICLR"],
                        "conference_data": {
                            "NeurIPS": {
                                "year_counts": {"2022": 5},
                                "year_relative": {"2022": 2.5},
                            },
                            "ICLR": {
                                "year_counts": {"2022": 3},
                                "year_relative": {"2022": 1.8},
                            },
                        },
                    }
                ),
            },
            {
                "name": "get_topic_evolution",
                "raw_result": json.dumps(
                    {
                        "topic": "reinforcement learning",
                        "conferences": ["NeurIPS", "ICLR"],
                        "conference_data": {
                            "NeurIPS": {
                                "year_counts": {"2022": 12},
                                "year_relative": {"2022": 6.0},
                            },
                            "ICLR": {
                                "year_counts": {"2022": 8},
                                "year_relative": {"2022": 5.0},
                            },
                        },
                    }
                ),
            },
        ]

        visualizations = RAGManager._extract_visualizations(tool_results)
        assert len(visualizations) == 1
        viz = visualizations[0]
        assert viz["type"] == "topic_evolution"
        assert viz["topics"] == ["transformers", "reinforcement learning"]
        assert "NeurIPS" in viz["conference_data"]["transformers"]
        assert "ICLR" in viz["conference_data"]["transformers"]
        assert "NeurIPS" in viz["conference_data"]["reinforcement learning"]
        assert "ICLR" in viz["conference_data"]["reinforcement learning"]


class TestRAGManagerIntegration:
    """
    Integration tests requiring a running LM Studio instance.

    These tests verify end-to-end functionality with real LM Studio API.
    """

    @requires_lm_studio
    @skip_on_backend_unavailable
    def test_real_query(self, tmp_path):
        """
        Test real query with actual LM Studio backend using configured model.

        This integration test verifies the complete RAG query workflow with real API.
        """
        from abstracts_explorer.embeddings import EmbeddingsManager

        config = get_config()

        # Create database with test data
        db_path = tmp_path / "test.db"
        db = create_test_db_with_paper(
            db_path,
            {
                "uid": "1",
                "title": "Attention Mechanisms",
                "abstract": "This paper discusses attention mechanisms in neural networks.",
                "authors": "Test Author",
                "session": "Test Session",
                "keywords": "attention, neural networks",
                "year": 2025,
                "conference": "NeurIPS",
            },
        )

        # Get the generated UID from the database
        papers = raw_query(db, "SELECT uid FROM papers LIMIT 1")
        generated_uid = papers[0]["uid"]

        chroma_path = tmp_path / "chroma_integration"
        set_test_embedding_db(chroma_path)
        em = EmbeddingsManager()
        em.create_collection(reset=True)

        # Add test paper to ChromaDB using the generated UID from database
        em.add_paper(
            {
                "uid": generated_uid,
                "abstract": "This paper discusses attention mechanisms in neural networks.",
                "title": "Attention Mechanisms",
                "authors": "Test Author",
                "session": "Test Session",
                "keywords": "attention, neural networks",
            }
        )

        # Create RAG chat with configured settings
        chat = RAGManager(
            em,
            db,
            backend_url=config.llm_backend_url,
            model=config.chat_model,
        )

        # Query
        result = chat.query("What is attention mechanism?")

        # Verify response structure
        assert "response" in result
        assert len(result["response"]) > 0
        assert isinstance(result["papers"], list)
        assert isinstance(result["metadata"], dict)

        em.close()
        db.close()

    @requires_lm_studio
    @skip_on_backend_unavailable
    def test_real_conversation(self, tmp_path):
        """
        Test real conversation with actual LM Studio backend.
        """
        from abstracts_explorer.embeddings import EmbeddingsManager

        config = get_config()

        db_path = tmp_path / "test.db"
        db = create_test_db_with_paper(
            db_path,
            {
                "uid": "1",
                "title": "Transformers",
                "abstract": "Transformers are a deep learning architecture based on attention.",
                "authors": "Vaswani et al.",
                "session": "Test Session",
                "keywords": "transformers, attention",
                "year": 2025,
                "conference": "NeurIPS",
            },
        )

        papers = raw_query(db, "SELECT uid FROM papers LIMIT 1")
        generated_uid = papers[0]["uid"]

        chroma_path = tmp_path / "chroma_conversation"
        set_test_embedding_db(chroma_path)
        em = EmbeddingsManager()
        em.create_collection(reset=True)

        em.add_paper(
            {
                "uid": generated_uid,
                "abstract": "Transformers are a deep learning architecture based on attention.",
                "title": "Transformers",
                "authors": "Vaswani et al.",
                "session": "Test Session",
                "keywords": "transformers, attention",
            }
        )

        chat = RAGManager(
            em,
            db,
            backend_url=config.llm_backend_url,
            model=config.chat_model,
        )

        # First query
        result1 = chat.query("What are transformers?")
        assert len(result1["response"]) > 0

        # Follow-up query
        result2 = chat.query("Tell me more about their architecture")
        assert len(result2["response"]) > 0

        # Check history
        assert len(chat.conversation_history) >= 4

        em.close()
        db.close()

    @requires_lm_studio
    @skip_on_backend_unavailable
    def test_real_export(self, tmp_path):
        """
        Test exporting real conversation with configured model.
        """
        from abstracts_explorer.embeddings import EmbeddingsManager

        config = get_config()

        db_path = tmp_path / "test.db"
        db = create_test_db_with_paper(
            db_path,
            {
                "uid": "1",
                "title": "ML Paper",
                "abstract": "Test abstract about machine learning.",
                "authors": "Author",
                "session": "Test Session",
                "keywords": "machine learning",
                "year": 2025,
                "conference": "NeurIPS",
            },
        )

        papers = raw_query(db, "SELECT uid FROM papers LIMIT 1")
        generated_uid = papers[0]["uid"]

        chroma_path = tmp_path / "chroma_export"
        set_test_embedding_db(chroma_path)
        em = EmbeddingsManager()
        em.create_collection(reset=True)

        em.add_paper(
            {
                "uid": generated_uid,
                "abstract": "Test abstract about machine learning.",
                "title": "ML Paper",
                "authors": "Author",
                "session": "Test Session",
                "keywords": "machine learning",
            }
        )

        chat = RAGManager(
            em,
            db,
            backend_url=config.llm_backend_url,
            model=config.chat_model,
        )
        chat.query("What is machine learning?")

        # Export
        export_path = tmp_path / "real_conversation.json"
        chat.export_conversation(export_path)

        assert export_path.exists()

        with open(export_path, "r") as f:
            data = json.load(f)

        assert len(data) > 0
        assert all("role" in msg and "content" in msg for msg in data)

        em.close()
        db.close()


class TestRAGToolLogging:
    """Test that RAG tool wrappers log tool calls and results."""

    def test_search_papers_logs_call_and_result(self, caplog, mock_search_papers):
        """_tool_search_papers logs the call arguments and abbreviated result."""
        from abstracts_explorer.rag import _tool_search_papers, RAGToolContext

        ctx = Mock()
        ctx.deps = RAGToolContext()
        ctx.deps.conferences = ["NeurIPS"]

        with caplog.at_level("INFO", logger="abstracts_explorer.rag"):
            _tool_search_papers(ctx, topic_keywords="transformers", limit=5)

        assert "Tool call: search_papers" in caplog.text
        assert "Tool result: search_papers" in caplog.text

    def test_get_conference_topics_logs_call_and_result(self, caplog, mock_cluster_topics):
        """_tool_get_conference_topics logs the call arguments and abbreviated result."""
        from abstracts_explorer.rag import _tool_get_conference_topics, RAGToolContext

        ctx = Mock()
        ctx.deps = RAGToolContext()
        ctx.deps.conferences = ["NeurIPS"]

        with caplog.at_level("INFO", logger="abstracts_explorer.rag"):
            _tool_get_conference_topics(ctx, conference="NeurIPS")

        assert "Tool call: get_conference_topics" in caplog.text
        assert "Tool result: get_conference_topics" in caplog.text

    def test_get_topic_evolution_logs_call_and_result(self, caplog, mock_topic_evolution):
        """_tool_get_topic_evolution logs the call arguments and abbreviated result."""
        from abstracts_explorer.rag import _tool_get_topic_evolution, RAGToolContext

        ctx = Mock()
        ctx.deps = RAGToolContext()

        with caplog.at_level("INFO", logger="abstracts_explorer.rag"):
            _tool_get_topic_evolution(ctx, topic_keywords="attention", conferences=["NeurIPS"])

        assert "Tool call: get_topic_evolution" in caplog.text
        assert "Tool result: get_topic_evolution" in caplog.text

    def test_analyze_topic_relevance_logs_call_and_result(self, caplog, mock_analyze_topic):
        """_tool_analyze_topic_relevance logs the call arguments and abbreviated result."""
        from abstracts_explorer.rag import _tool_analyze_topic_relevance, RAGToolContext

        ctx = Mock()
        ctx.deps = RAGToolContext()

        with caplog.at_level("INFO", logger="abstracts_explorer.rag"):
            _tool_analyze_topic_relevance(ctx, topic="diffusion models", conference="NeurIPS")

        assert "Tool call: analyze_topic_relevance" in caplog.text
        assert "Tool result: analyze_topic_relevance" in caplog.text

    def test_get_cluster_visualization_logs_call_and_result(self, caplog):
        """_tool_get_cluster_visualization logs the call arguments and abbreviated result."""
        from abstracts_explorer.rag import _tool_get_cluster_visualization, RAGToolContext

        with patch("abstracts_explorer.rag.tools.mcp_get_cluster_visualization") as mock_viz:
            mock_viz.return_value = json.dumps({"points": [], "n_points": 0})

            ctx = Mock()
            ctx.deps = RAGToolContext()
            ctx.deps.conferences = ["ICLR"]

            with caplog.at_level("INFO", logger="abstracts_explorer.rag"):
                _tool_get_cluster_visualization(ctx, conference="ICLR")

        assert "Tool call: get_cluster_visualization" in caplog.text
        assert "Tool result: get_cluster_visualization" in caplog.text


class TestRAGToolConferenceDefaults:
    """Test that RAG tool wrappers use ctx.deps.conferences and ctx.deps.years as defaults."""

    def test_search_papers_uses_deps_conference_when_not_specified(self, mock_search_papers):
        """_tool_search_papers uses ctx.deps.conferences[0] when no conference provided."""
        from abstracts_explorer.rag import _tool_search_papers, RAGToolContext

        ctx = Mock()
        ctx.deps = RAGToolContext()
        ctx.deps.conferences = ["NeurIPS"]
        ctx.deps.years = []

        _tool_search_papers(ctx, topic_keywords="transformers")

        call_kwargs = mock_search_papers.call_args[1]
        assert call_kwargs.get("conference") == "NeurIPS"

    def test_search_papers_explicit_conference_overrides_deps(self, mock_search_papers):
        """_tool_search_papers uses the explicitly provided conference over deps."""
        from abstracts_explorer.rag import _tool_search_papers, RAGToolContext

        ctx = Mock()
        ctx.deps = RAGToolContext()
        ctx.deps.conferences = ["NeurIPS"]
        ctx.deps.years = []

        _tool_search_papers(ctx, topic_keywords="transformers", conference="ICLR")

        call_kwargs = mock_search_papers.call_args[1]
        assert call_kwargs.get("conference") == "ICLR"

    def test_search_papers_uses_deps_years_when_not_specified(self, mock_search_papers):
        """_tool_search_papers uses ctx.deps.years when no years provided."""
        from abstracts_explorer.rag import _tool_search_papers, RAGToolContext

        ctx = Mock()
        ctx.deps = RAGToolContext()
        ctx.deps.conferences = ["NeurIPS"]
        ctx.deps.years = [2024]

        _tool_search_papers(ctx, topic_keywords="transformers")

        call_kwargs = mock_search_papers.call_args[1]
        assert call_kwargs.get("years") == [2024]

    def test_search_papers_explicit_years_overrides_deps(self, mock_search_papers):
        """_tool_search_papers uses explicitly provided years over deps."""
        from abstracts_explorer.rag import _tool_search_papers, RAGToolContext

        ctx = Mock()
        ctx.deps = RAGToolContext()
        ctx.deps.conferences = ["NeurIPS"]
        ctx.deps.years = [2024]

        _tool_search_papers(ctx, topic_keywords="transformers", years=[2025])

        call_kwargs = mock_search_papers.call_args[1]
        assert call_kwargs.get("years") == [2025]

    def test_search_papers_no_years_when_deps_empty(self, mock_search_papers):
        """_tool_search_papers does not filter by years when deps.years is empty."""
        from abstracts_explorer.rag import _tool_search_papers, RAGToolContext

        ctx = Mock()
        ctx.deps = RAGToolContext()
        ctx.deps.conferences = ["NeurIPS"]
        ctx.deps.years = []

        _tool_search_papers(ctx, topic_keywords="transformers")

        call_kwargs = mock_search_papers.call_args[1]
        assert "years" not in call_kwargs

    def test_search_papers_uses_deps_sessions(self, mock_search_papers):
        """_tool_search_papers forwards ctx.deps.sessions as a filter."""
        from abstracts_explorer.rag import _tool_search_papers, RAGToolContext

        ctx = Mock()
        ctx.deps = RAGToolContext()
        ctx.deps.conferences = ["NeurIPS"]
        ctx.deps.sessions = ["Oral Session 1", "Spotlight Session"]

        _tool_search_papers(ctx, topic_keywords="transformers")

        call_kwargs = mock_search_papers.call_args[1]
        assert call_kwargs.get("sessions") == ["Oral Session 1", "Spotlight Session"]

    def test_search_papers_no_sessions_when_deps_empty(self, mock_search_papers):
        """_tool_search_papers does not filter by sessions when deps.sessions is empty."""
        from abstracts_explorer.rag import _tool_search_papers, RAGToolContext

        ctx = Mock()
        ctx.deps = RAGToolContext()
        ctx.deps.conferences = ["NeurIPS"]
        ctx.deps.sessions = []

        _tool_search_papers(ctx, topic_keywords="transformers")

        call_kwargs = mock_search_papers.call_args[1]
        assert "sessions" not in call_kwargs

    def test_search_papers_explicit_limit(self, mock_search_papers):
        """_tool_search_papers passes an explicit limit."""
        from abstracts_explorer.rag import _tool_search_papers, RAGToolContext

        ctx = Mock()
        ctx.deps = RAGToolContext()
        ctx.deps.conferences = ["NeurIPS"]

        _tool_search_papers(ctx, topic_keywords="transformers", limit=20)

        call_kwargs = mock_search_papers.call_args[1]
        assert call_kwargs.get("limit") == 20

    def test_search_papers_n_results_alias(self, mock_search_papers):
        """_tool_search_papers maps the n_results alias to limit."""
        from abstracts_explorer.rag import _tool_search_papers, RAGToolContext

        ctx = Mock()
        ctx.deps = RAGToolContext()
        ctx.deps.conferences = ["NeurIPS"]

        _tool_search_papers(ctx, topic_keywords="transformers", n_results=15)

        call_kwargs = mock_search_papers.call_args[1]
        assert call_kwargs.get("limit") == 15

    def test_search_papers_uses_deps_limit(self, mock_search_papers):
        """_tool_search_papers uses ctx.deps.limit when not provided."""
        from abstracts_explorer.rag import _tool_search_papers, RAGToolContext

        ctx = Mock()
        ctx.deps = RAGToolContext(limit=25)
        ctx.deps.conferences = ["NeurIPS"]

        _tool_search_papers(ctx, topic_keywords="transformers")

        call_kwargs = mock_search_papers.call_args[1]
        assert call_kwargs.get("limit") == 25

    def test_search_papers_default_limit(self, mock_search_papers):
        """_tool_search_papers defaults to 10 when neither param nor deps provide a limit."""
        from abstracts_explorer.rag import _tool_search_papers, RAGToolContext

        ctx = Mock()
        ctx.deps = RAGToolContext()
        ctx.deps.conferences = ["NeurIPS"]

        _tool_search_papers(ctx, topic_keywords="transformers")

        call_kwargs = mock_search_papers.call_args[1]
        assert call_kwargs.get("limit") == 10

    def test_analyze_topic_relevance_uses_deps_conference_when_not_specified(self, mock_analyze_topic):
        """_tool_analyze_topic_relevance uses ctx.deps.conferences when no conference provided."""
        from abstracts_explorer.rag import _tool_analyze_topic_relevance, RAGToolContext

        ctx = Mock()
        ctx.deps = RAGToolContext()
        ctx.deps.conferences = ["ICLR"]
        ctx.deps.years = []

        _tool_analyze_topic_relevance(ctx, topic="diffusion models")

        call_kwargs = mock_analyze_topic.call_args[1]
        assert call_kwargs.get("conferences") == ["ICLR"]

    def test_analyze_topic_relevance_explicit_conference_overrides_deps(self, mock_analyze_topic):
        """_tool_analyze_topic_relevance uses explicitly provided conference over deps."""
        from abstracts_explorer.rag import _tool_analyze_topic_relevance, RAGToolContext

        ctx = Mock()
        ctx.deps = RAGToolContext()
        ctx.deps.conferences = ["ICLR"]
        ctx.deps.years = []

        _tool_analyze_topic_relevance(ctx, topic="diffusion models", conference="NeurIPS")

        call_kwargs = mock_analyze_topic.call_args[1]
        assert call_kwargs.get("conferences") == ["NeurIPS"]

    def test_analyze_topic_relevance_uses_deps_years_when_not_specified(self, mock_analyze_topic):
        """_tool_analyze_topic_relevance uses ctx.deps.years when no years provided."""
        from abstracts_explorer.rag import _tool_analyze_topic_relevance, RAGToolContext

        ctx = Mock()
        ctx.deps = RAGToolContext()
        ctx.deps.conferences = ["NeurIPS"]
        ctx.deps.years = [2024]

        _tool_analyze_topic_relevance(ctx, topic="diffusion models")

        call_kwargs = mock_analyze_topic.call_args[1]
        assert call_kwargs.get("years") == [2024]

    def test_analyze_topic_relevance_explicit_years_overrides_deps(self, mock_analyze_topic):
        """_tool_analyze_topic_relevance uses explicitly provided years over deps."""
        from abstracts_explorer.rag import _tool_analyze_topic_relevance, RAGToolContext

        ctx = Mock()
        ctx.deps = RAGToolContext()
        ctx.deps.conferences = ["NeurIPS"]
        ctx.deps.years = [2024]

        _tool_analyze_topic_relevance(ctx, topic="diffusion models", years=[2025])

        call_kwargs = mock_analyze_topic.call_args[1]
        assert call_kwargs.get("years") == [2025]

    def test_analyze_topic_relevance_no_years_when_deps_empty(self, mock_analyze_topic):
        """_tool_analyze_topic_relevance does not filter by years when deps.years is empty."""
        from abstracts_explorer.rag import _tool_analyze_topic_relevance, RAGToolContext

        ctx = Mock()
        ctx.deps = RAGToolContext()
        ctx.deps.conferences = ["NeurIPS"]
        ctx.deps.years = []

        _tool_analyze_topic_relevance(ctx, topic="diffusion models")

        call_kwargs = mock_analyze_topic.call_args[1]
        assert "years" not in call_kwargs


class TestRAGToolScopedFilters:
    """UI year/session defaults apply only to the UI-selected conference."""

    @staticmethod
    def _context():
        """Build a context scoped to NeurIPS 2025 with a partial session filter."""
        from abstracts_explorer.rag import RAGToolContext

        ctx = Mock()
        ctx.deps = RAGToolContext()
        ctx.deps.conferences = ["NeurIPS"]
        ctx.deps.years = [2025]
        ctx.deps.sessions = ["Oral Session 1"]
        return ctx

    def test_search_drops_ui_defaults_for_different_conference(self, mock_search_papers):
        """A different conference drops the UI year and session defaults."""
        from abstracts_explorer.rag import _tool_search_papers

        ctx = self._context()
        _tool_search_papers(ctx, topic_keywords="transformers", conference="ICLR")

        call_kwargs = mock_search_papers.call_args[1]
        assert call_kwargs["conference"] == "ICLR"
        assert "years" not in call_kwargs
        assert "sessions" not in call_kwargs

    def test_search_keeps_explicit_years_for_different_conference(self, mock_search_papers):
        """Explicit years still apply for a different conference."""
        from abstracts_explorer.rag import _tool_search_papers

        ctx = self._context()
        _tool_search_papers(ctx, topic_keywords="transformers", conference="ICLR", years=[2024])

        call_kwargs = mock_search_papers.call_args[1]
        assert call_kwargs["years"] == [2024]
        assert "sessions" not in call_kwargs

    def test_search_keeps_ui_defaults_for_same_conference(self, mock_search_papers):
        """Same conference (case/year-suffix tolerant) keeps UI defaults."""
        from abstracts_explorer.rag import _tool_search_papers

        ctx = self._context()
        _tool_search_papers(ctx, topic_keywords="transformers", conference="neurips 2025")

        call_kwargs = mock_search_papers.call_args[1]
        assert call_kwargs["years"] == [2025]
        assert call_kwargs["sessions"] == ["Oral Session 1"]

    def test_search_drops_sessions_when_explicit_years_differ(self, mock_search_papers):
        """A different explicit year drops the year-scoped session filter."""
        from abstracts_explorer.rag import _tool_search_papers

        ctx = self._context()
        _tool_search_papers(ctx, topic_keywords="transformers", conference="NeurIPS", years=[2024])

        call_kwargs = mock_search_papers.call_args[1]
        assert call_kwargs["years"] == [2024]
        assert "sessions" not in call_kwargs

    def test_get_conference_topics_drops_ui_year_for_different_conference(self):
        """Topics for another conference do not inherit the UI year."""
        from abstracts_explorer.rag import _tool_get_conference_topics

        with patch("abstracts_explorer.rag.tools.mcp_get_conference_topics") as mock_ct:
            mock_ct.return_value = json.dumps({"topics": []})
            ctx = self._context()
            _tool_get_conference_topics(ctx, conference="ICLR")

        call_kwargs = mock_ct.call_args[1]
        assert call_kwargs["conferences"] == ["ICLR"]
        assert call_kwargs["years"] is None

    def test_get_conference_topics_keeps_ui_year_for_same_conference(self):
        """Topics for the selected conference keep the UI year."""
        from abstracts_explorer.rag import _tool_get_conference_topics

        with patch("abstracts_explorer.rag.tools.mcp_get_conference_topics") as mock_ct:
            mock_ct.return_value = json.dumps({"topics": []})
            ctx = self._context()
            _tool_get_conference_topics(ctx, conference="NeurIPS")

        assert mock_ct.call_args[1]["years"] == [2025]

    def test_analyze_topic_relevance_drops_ui_year_for_different_conference(self):
        """Relevance analysis for another conference does not inherit the UI year."""
        from abstracts_explorer.rag import _tool_analyze_topic_relevance

        with patch("abstracts_explorer.rag.tools.mcp_analyze_topic_relevance") as mock_at:
            mock_at.return_value = json.dumps({"topic": "x"})
            ctx = self._context()
            _tool_analyze_topic_relevance(ctx, topic="diffusion", conference="ICLR")

        call_kwargs = mock_at.call_args[1]
        assert call_kwargs["conferences"] == ["ICLR"]
        assert "years" not in call_kwargs

    def test_get_cluster_visualization_drops_ui_year_for_different_conference(self):
        """Visualization for another conference does not inherit the UI year."""
        from abstracts_explorer.rag import _tool_get_cluster_visualization

        with patch("abstracts_explorer.rag.tools.mcp_get_cluster_visualization") as mock_viz:
            mock_viz.return_value = json.dumps({"points": []})
            ctx = self._context()
            _tool_get_cluster_visualization(ctx, conference="ICLR")

        call_kwargs = mock_viz.call_args[1]
        assert call_kwargs["conferences"] == ["ICLR"]
        assert call_kwargs["years"] is None

    def test_get_paper_details_drops_ui_year_for_different_conference(self):
        """Paper details for another conference do not inherit the UI year."""
        from abstracts_explorer.rag import _tool_get_paper_details

        with patch("abstracts_explorer.rag.tools.mcp_get_paper_details") as mock_gpd:
            mock_gpd.return_value = json.dumps({"papers": []})
            ctx = self._context()
            _tool_get_paper_details(ctx, title="Attention", conference="ICLR")

        call_kwargs = mock_gpd.call_args[1]
        assert call_kwargs["conference"] == "ICLR"
        assert "year" not in call_kwargs

    def test_summarize_interesting_drops_ui_year_for_different_conference(self):
        """Interesting-paper summaries for another conference drop the UI year."""
        from abstracts_explorer.rag import _tool_summarize_interesting_papers

        with patch("abstracts_explorer.rag.tools.mcp_summarize_interesting_papers") as mock_sum:
            mock_sum.return_value = json.dumps({"papers": []})
            ctx = self._context()
            ctx.deps.paper_priorities = {"p1": {"priority": 5}}
            _tool_summarize_interesting_papers(ctx, conference="ICLR")

        call_kwargs = mock_sum.call_args[1]
        assert call_kwargs["conference"] == "ICLR"
        assert "years" not in call_kwargs

    def test_recommend_related_drops_ui_year_for_different_conference(self):
        """Recommendations for another conference drop the UI year."""
        from abstracts_explorer.rag import _tool_recommend_related_papers

        with patch("abstracts_explorer.rag.tools.mcp_recommend_related_papers") as mock_rec:
            mock_rec.return_value = json.dumps({"papers": []})
            ctx = self._context()
            ctx.deps.paper_priorities = {"p1": {"priority": 5}}
            _tool_recommend_related_papers(ctx, conferences=["ICLR"])

        call_kwargs = mock_rec.call_args[1]
        assert call_kwargs["conferences"] == ["ICLR"]
        assert "years" not in call_kwargs

    def test_suggest_authors_drops_ui_year_for_different_conference(self):
        """Author suggestions for another conference drop the UI year."""
        from abstracts_explorer.rag import _tool_suggest_authors_to_meet

        with patch("abstracts_explorer.rag.tools.mcp_suggest_authors_to_meet") as mock_auth:
            mock_auth.return_value = json.dumps({"authors": []})
            ctx = self._context()
            ctx.deps.paper_priorities = {"p1": {"priority": 5}}
            _tool_suggest_authors_to_meet(ctx, conferences=["ICLR"])

        call_kwargs = mock_auth.call_args[1]
        assert call_kwargs["conferences"] == ["ICLR"]
        assert "years" not in call_kwargs


class TestRAGToolGetPaperDetails:
    """Test the _tool_get_paper_details wrapper and its conference/year defaults."""

    @pytest.fixture
    def mock_paper_details(self):
        """Mock mcp.get_paper_details to return test data."""
        with patch("abstracts_explorer.rag.tools.mcp_get_paper_details") as mock_gpd:
            mock_gpd.return_value = json.dumps(
                {
                    "papers_found": 1,
                    "papers": [
                        {
                            "uid": "abc123",
                            "title": "Attention Is All You Need",
                            "authors": ["Vaswani et al."],
                            "abstract": "We propose the Transformer...",
                            "year": 2024,
                            "conference": "NeurIPS",
                            "url": "https://example.com/paper",
                        }
                    ],
                },
                indent=2,
            )
            yield mock_gpd

    def test_get_paper_details_uses_deps_conference_when_not_specified(self, mock_paper_details):
        """_tool_get_paper_details uses ctx.deps.conferences[0] when no conference provided."""
        from abstracts_explorer.rag import _tool_get_paper_details, RAGToolContext

        ctx = Mock()
        ctx.deps = RAGToolContext()
        ctx.deps.conferences = ["NeurIPS"]
        ctx.deps.years = []

        _tool_get_paper_details(ctx, title="Attention")

        call_kwargs = mock_paper_details.call_args[1]
        assert call_kwargs.get("conference") == "NeurIPS"

    def test_get_paper_details_explicit_conference_overrides_deps(self, mock_paper_details):
        """_tool_get_paper_details uses explicitly provided conference over deps."""
        from abstracts_explorer.rag import _tool_get_paper_details, RAGToolContext

        ctx = Mock()
        ctx.deps = RAGToolContext()
        ctx.deps.conferences = ["NeurIPS"]
        ctx.deps.years = []

        _tool_get_paper_details(ctx, title="Attention", conference="ICLR")

        call_kwargs = mock_paper_details.call_args[1]
        assert call_kwargs.get("conference") == "ICLR"

    def test_get_paper_details_uses_deps_year_when_not_specified(self, mock_paper_details):
        """_tool_get_paper_details uses ctx.deps.years[0] when no year provided."""
        from abstracts_explorer.rag import _tool_get_paper_details, RAGToolContext

        ctx = Mock()
        ctx.deps = RAGToolContext()
        ctx.deps.conferences = ["NeurIPS"]
        ctx.deps.years = [2024]

        _tool_get_paper_details(ctx, title="Attention")

        call_kwargs = mock_paper_details.call_args[1]
        assert call_kwargs.get("year") == 2024

    def test_get_paper_details_explicit_year_overrides_deps(self, mock_paper_details):
        """_tool_get_paper_details uses explicitly provided year over deps."""
        from abstracts_explorer.rag import _tool_get_paper_details, RAGToolContext

        ctx = Mock()
        ctx.deps = RAGToolContext()
        ctx.deps.conferences = ["NeurIPS"]
        ctx.deps.years = [2024]

        _tool_get_paper_details(ctx, title="Attention", year=2025)

        call_kwargs = mock_paper_details.call_args[1]
        assert call_kwargs.get("year") == 2025

    def test_get_paper_details_no_year_when_deps_empty(self, mock_paper_details):
        """_tool_get_paper_details does not filter by year when deps.years is empty."""
        from abstracts_explorer.rag import _tool_get_paper_details, RAGToolContext

        ctx = Mock()
        ctx.deps = RAGToolContext()
        ctx.deps.conferences = ["NeurIPS"]
        ctx.deps.years = []

        _tool_get_paper_details(ctx, title="Attention")

        call_kwargs = mock_paper_details.call_args[1]
        assert "year" not in call_kwargs

    def test_get_paper_details_no_conference_when_deps_empty(self, mock_paper_details):
        """_tool_get_paper_details does not filter by conference when deps.conferences is empty."""
        from abstracts_explorer.rag import _tool_get_paper_details, RAGToolContext

        ctx = Mock()
        ctx.deps = RAGToolContext()
        ctx.deps.conferences = []
        ctx.deps.years = []

        _tool_get_paper_details(ctx, title="Attention")

        call_kwargs = mock_paper_details.call_args[1]
        assert "conference" not in call_kwargs

    def test_get_paper_details_stores_tool_result(self, mock_paper_details):
        """_tool_get_paper_details appends result to ctx.deps.tool_results."""
        from abstracts_explorer.rag import _tool_get_paper_details, RAGToolContext

        ctx = Mock()
        ctx.deps = RAGToolContext()
        ctx.deps.conferences = ["NeurIPS"]
        ctx.deps.years = []

        _tool_get_paper_details(ctx, title="Attention")

        assert len(ctx.deps.tool_results) == 1
        assert ctx.deps.tool_results[0]["name"] == "get_paper_details"

    def test_get_paper_details_in_agent_tools(self, mock_embeddings_manager, mock_database):
        """_tool_get_paper_details is registered in the Pydantic AI agent."""
        chat = RAGManager(mock_embeddings_manager, mock_database)
        tool_names = list(chat.agent._function_toolset.tools.keys())
        assert "get_paper_details" in tool_names

    def test_get_paper_details_in_agent_tools_with_mcp_disabled(self, mock_embeddings_manager, mock_database):
        """_tool_get_paper_details is available even when MCP tools are disabled."""
        chat = RAGManager(mock_embeddings_manager, mock_database, enable_mcp_tools=False)
        tool_names = list(chat.agent._function_toolset.tools.keys())
        assert "get_paper_details" in tool_names


class TestParallelRAGRateLimiting:
    """
    Integration tests for rate limiting under concurrent RAG queries.

    These tests fire multiple RAG queries from multiple threads simultaneously
    to verify the global rate limiter enforces the configured limit across all
    concurrent requests. Requires a running LM Studio instance.
    """

    @requires_lm_studio
    @skip_on_backend_unavailable
    def test_parallel_rag_queries_enforce_rate_limit(self, tmp_path):
        """
        Multiple concurrent RAG queries from different threads should be rate-limited.

        Fires 6 queries from 6 threads simultaneously. With a low token cap,
        queries should spread over time due to rate limiting.
        """
        import threading
        import time as _time

        from abstracts_explorer.embeddings import EmbeddingsManager
        from abstracts_explorer.rate_limiter import (
            TokenBucketRateLimiter,
            set_global_rate_limiter,
        )

        config = get_config()

        # Create database with test data (matches existing integration test pattern)
        db_path = tmp_path / "test.db"
        db = create_test_db_with_paper(
            db_path,
            {
                "uid": "1",
                "title": "Attention Mechanisms",
                "abstract": "This paper discusses attention mechanisms in neural networks.",
                "authors": "Test Author",
                "session": "Test Session",
                "keywords": "attention, neural networks",
                "year": 2025,
                "conference": "NeurIPS",
            },
        )

        papers = raw_query(db, "SELECT uid FROM papers LIMIT 1")
        generated_uid = papers[0]["uid"]

        chroma_path = tmp_path / "chroma_parallel"
        set_test_embedding_db(chroma_path)
        em = EmbeddingsManager()
        em.create_collection(reset=True)
        em.add_paper(
            {
                "uid": generated_uid,
                "abstract": "This paper discusses attention mechanisms in neural networks.",
                "title": "Attention Mechanisms",
                "authors": "Test Author",
                "session": "Test Session",
                "keywords": "attention, neural networks",
            }
        )

        # Set up global rate limiter with low tokens to force spreading
        limiter = TokenBucketRateLimiter(requests_per_minute=12)
        limiter._tokens = 2.0
        limiter._last_update = _time.monotonic()
        set_global_rate_limiter(limiter)

        # Create RAGManager - rate limiting kicks in via _build_agent
        chat = RAGManager(
            em,
            db,
            backend_url=config.llm_backend_url,
            model=config.chat_model,
        )

        timestamps = []
        errors = []
        lock = threading.Lock()

        def query_thread(idx):
            try:
                chat.query(f"What is paper {idx} about?")
                with lock:
                    timestamps.append(_time.monotonic())
            except Exception as e:
                with lock:
                    errors.append(str(e))

        threads = [threading.Thread(target=query_thread, args=(i,)) for i in range(6)]

        start = _time.monotonic()
        for t in threads:
            t.start()
        for t in threads:
            t.join(timeout=120)
        elapsed = _time.monotonic() - start

        em.close()
        db.close()

        print(f"\nParallel RAG: {len(timestamps)} successful, {len(errors)} errors, elapsed={elapsed:.2f}s")
        if errors:
            print(f"Errors: {errors}")

        assert len(timestamps) > 0, "At least some queries should succeed"
        assert elapsed >= 2.0, f"Queries should be rate-limited. Got {elapsed:.2f}s"


class TestRAGManagerInterestingPaperTools:
    """Tests for the interesting-paper summary and recommendation tools."""

    @patch("abstracts_explorer.rag.tools.mcp_summarize_interesting_papers")
    def test_query_calls_summarize_interesting_papers(
        self,
        mock_summarize,
        mock_embeddings_manager,
        mock_database,
    ):
        mock_summarize.return_value = json.dumps({"total_interesting": 1, "papers": []})

        def model_fn(messages, info):
            for msg in messages:
                for part in msg.parts:
                    if getattr(part, "part_kind", None) == "tool-return":
                        return ModelResponse(parts=[TextPart(content="You rated one interesting paper.")])
            return ModelResponse(parts=[ToolCallPart(tool_name="summarize_interesting_papers", args={})])

        chat = RAGManager(mock_embeddings_manager, mock_database, enable_mcp_tools=True)

        with chat.agent.override(model=FunctionModel(model_fn)):
            result = chat.query(
                "Summarize my interesting papers for ICLR 2026",
                conferences=["ICLR"],
                years=[2026],
                paper_priorities={"p1": {"priority": 5, "searchTerm": "llms"}},
            )

        mock_summarize.assert_called_once_with(
            priorities={"p1": {"priority": 5, "searchTerm": "llms"}},
            conference="ICLR",
            years=[2026],
        )
        assert "summarize_interesting_papers" in result["metadata"]["tools_executed"]

    @patch("abstracts_explorer.rag.tools.mcp_recommend_related_papers")
    def test_query_calls_recommend_related_papers(
        self,
        mock_recommend,
        mock_embeddings_manager,
        mock_database,
    ):
        mock_recommend.return_value = json.dumps({"papers": [], "recommendations_count": 0})

        def model_fn(messages, info):
            for msg in messages:
                for part in msg.parts:
                    if getattr(part, "part_kind", None) == "tool-return":
                        return ModelResponse(parts=[TextPart(content="Here are some suggestions.")])
            return ModelResponse(parts=[ToolCallPart(tool_name="recommend_related_papers", args={})])

        chat = RAGManager(mock_embeddings_manager, mock_database, enable_mcp_tools=True)

        with chat.agent.override(model=FunctionModel(model_fn)):
            result = chat.query(
                "Suggest papers based on my interesting papers",
                conferences=["ICLR"],
                years=[2026],
                paper_priorities={"p1": {"priority": 5}},
            )

        mock_recommend.assert_called_once_with(
            priorities={"p1": {"priority": 5}},
            limit=10,
            conferences=["ICLR"],
            years=[2026],
        )
        assert "recommend_related_papers" in result["metadata"]["tools_executed"]

    @patch("abstracts_explorer.rag.tools.mcp_suggest_authors_to_meet")
    def test_query_calls_suggest_authors_to_meet(
        self,
        mock_suggest,
        mock_embeddings_manager,
        mock_database,
    ):
        mock_suggest.return_value = json.dumps({"authors": [], "authors_count": 0})

        def model_fn(messages, info):
            for msg in messages:
                for part in msg.parts:
                    if getattr(part, "part_kind", None) == "tool-return":
                        return ModelResponse(parts=[TextPart(content="Here are people to meet.")])
            return ModelResponse(parts=[ToolCallPart(tool_name="suggest_authors_to_meet", args={})])

        chat = RAGManager(mock_embeddings_manager, mock_database, enable_mcp_tools=True)

        with chat.agent.override(model=FunctionModel(model_fn)):
            result = chat.query(
                "Who should I meet based on my interesting papers?",
                conferences=["ICLR"],
                years=[2026],
                paper_priorities={"p1": {"priority": 5}},
            )

        mock_suggest.assert_called_once_with(
            priorities={"p1": {"priority": 5}},
            limit=10,
            paper_limit=50,
            conferences=["ICLR"],
            years=[2026],
        )
        assert "suggest_authors_to_meet" in result["metadata"]["tools_executed"]

    def test_suggest_authors_without_ratings_returns_message(
        self,
        mock_embeddings_manager,
        mock_database,
    ):
        from abstracts_explorer.rag import RAGToolContext, _tool_suggest_authors_to_meet

        ctx = Mock()
        ctx.deps = RAGToolContext()

        message = _tool_suggest_authors_to_meet(ctx)
        assert "No papers have been marked" in message

    def test_interesting_tools_without_ratings_return_message(
        self,
        mock_embeddings_manager,
        mock_database,
    ):
        from abstracts_explorer.rag import RAGToolContext, _tool_summarize_interesting_papers

        ctx = Mock()
        ctx.deps = RAGToolContext()

        message = _tool_summarize_interesting_papers(ctx)
        assert "No papers have been marked" in message


def test_extract_papers_from_interesting_tools():
    """Papers from the interesting-paper tools are extracted and de-duplicated."""
    tool_results = [
        {
            "name": "summarize_interesting_papers",
            "raw_result": json.dumps({"papers": [{"uid": "1", "title": "A"}]}),
        },
        {
            "name": "recommend_related_papers",
            "raw_result": json.dumps({"papers": [{"uid": "1", "title": "A"}, {"uid": "2", "title": "B"}]}),
        },
    ]

    papers = RAGManager._extract_papers(tool_results)

    assert [paper["uid"] for paper in papers] == ["1", "2"]


def test_shutdown_tool_executor_resets_shared_executor():
    """The shared RAG tool executor can be shut down and recreated."""
    import abstracts_explorer.rag.agent as agent_module
    from abstracts_explorer.rag import shutdown_tool_executor

    shutdown_tool_executor()
    try:
        executor = agent_module._get_tool_executor(2)
        shutdown_tool_executor()
        assert agent_module._TOOL_EXECUTOR is None

        replacement = agent_module._get_tool_executor(2)
        assert replacement is not executor
    finally:
        shutdown_tool_executor()


def test_tool_suggest_search_terms_from_orcid_forwards_args():
    """The RAG wrapper forwards the ORCID iD and optional filters to the MCP tool."""
    from unittest.mock import Mock, patch

    from abstracts_explorer.rag import RAGToolContext, _tool_suggest_search_terms_from_orcid

    ctx = Mock()
    ctx.deps = RAGToolContext()

    with patch("abstracts_explorer.rag.tools._run_rag_tool", return_value="ok") as mock_run:
        result = _tool_suggest_search_terms_from_orcid(
            ctx,
            "https://orcid.org/0000-0002-2315-9247",
            max_terms=5,
            min_year=2020,
        )

    assert result == "ok"
    args = mock_run.call_args.args
    assert args[0] is ctx
    assert args[1] == "suggest_search_terms_from_orcid"
    assert args[3] == {
        "orcid": "https://orcid.org/0000-0002-2315-9247",
        "max_terms": 5,
        "min_year": 2020,
    }


def test_suggest_search_terms_from_orcid_in_agent_tools(mock_embeddings_manager, mock_database):
    """The ORCID search-term tool is registered when MCP tools are enabled."""
    chat = RAGManager(mock_embeddings_manager, mock_database, enable_mcp_tools=True)
    tool_names = list(chat.agent._function_toolset.tools.keys())
    assert "suggest_search_terms_from_orcid" in tool_names

    chat_without_mcp = RAGManager(mock_embeddings_manager, mock_database, enable_mcp_tools=False)
    tool_names_without_mcp = list(chat_without_mcp.agent._function_toolset.tools.keys())
    assert "suggest_search_terms_from_orcid" not in tool_names_without_mcp


class TestSlowQueryWarning:
    """RAG queries slower than the warning threshold are logged with their duration."""

    @staticmethod
    def _fake_clock(monkeypatch, times):
        import abstracts_explorer.rag.agent as agent_module

        values = iter(times)

        class _FakeTime:
            @staticmethod
            def monotonic() -> float:
                return next(values)

        monkeypatch.setattr(agent_module, "time", _FakeTime)

    def test_slow_query_logs_warning(self, mock_embeddings_manager, mock_database, monkeypatch, caplog):
        import logging

        chat = RAGManager(mock_embeddings_manager, mock_database)
        monkeypatch.setattr(chat, "_query", lambda *args, **kwargs: {"response": "ok"})
        self._fake_clock(monkeypatch, [100.0, 245.5])

        with caplog.at_level(logging.WARNING, logger="abstracts_explorer.rag.agent"):
            result = chat.query("hello")

        assert result == {"response": "ok"}
        assert "slow-query" in caplog.text
        assert "145.5" in caplog.text
        assert "120" in caplog.text

    def test_fast_query_does_not_warn(self, mock_embeddings_manager, mock_database, monkeypatch, caplog):
        import logging

        chat = RAGManager(mock_embeddings_manager, mock_database)
        monkeypatch.setattr(chat, "_query", lambda *args, **kwargs: {"response": "ok"})
        self._fake_clock(monkeypatch, [10.0, 20.0])

        with caplog.at_level(logging.WARNING, logger="abstracts_explorer.rag.agent"):
            chat.query("hello")

        assert "slow-query" not in caplog.text


class _FakeStreamResult:
    """Minimal AgentRunResult stand-in for streaming tests."""

    def __init__(self, output, messages):
        self.output = output
        self._messages = messages

    def all_messages(self):
        return self._messages


class _FakeEvents:
    """Async context manager that yields a fixed event list."""

    def __init__(self, events, error=None):
        self._events = events
        self._error = error

    async def __aenter__(self):
        return self

    async def __aexit__(self, exc_type, exc, tb):
        return False

    async def __aiter__(self):
        for event in self._events:
            yield event
        if self._error is not None:
            raise self._error


class _FakeStreamAgent:
    def __init__(self, events, error=None, errors=None):
        self._events = events
        self._error = error
        self._errors = list(errors or [])
        self.calls = []

    def run_stream_events(self, *args, **kwargs):
        self.calls.append((args, kwargs))
        if self._errors:
            error = self._errors.pop(0)
            if error is not None:
                return _FakeEvents([], error=error)
        return _FakeEvents(self._events, self._error)


class TestRAGManagerQueryStream:
    """Tests for RAGManager.query_stream event mapping."""

    def _make_chat(self, mock_embeddings_manager, mock_database):
        chat = RAGManager(mock_embeddings_manager, mock_database)
        chat._safe_guard_check = lambda question: GuardDecision(blocked=False, checked=True, reason="allowed")
        return chat

    def test_streams_tool_and_token_events_then_final(self, mock_embeddings_manager, mock_database):
        chat = self._make_chat(mock_embeddings_manager, mock_database)
        result = _FakeStreamResult("Hello world", [])
        chat.agent = _FakeStreamAgent(
            [
                FunctionToolCallEvent(part=ToolCallPart(tool_name="search_papers", tool_call_id="t1")),
                FunctionToolResultEvent(
                    part=ToolReturnPart(tool_name="search_papers", content="ok", tool_call_id="t1")
                ),
                PartStartEvent(index=0, part=TextPart(content="Hello")),
                PartDeltaEvent(index=0, delta=TextPartDelta(content_delta=" world")),
                AgentRunResultEvent(result=result),
            ]
        )

        events = list(chat.query_stream("hi"))

        assert events[0] == {"event": "tool", "phase": "start", "name": "search_papers"}
        assert events[1] == {"event": "tool", "phase": "end", "name": "search_papers"}
        assert events[2] == {"event": "token", "text": "Hello"}
        assert events[3] == {"event": "token", "text": " world"}
        assert events[-1]["event"] == "final"
        assert events[-1]["response"] == "Hello world"
        assert events[-1]["metadata"]["tools_executed"] == []

    def test_guard_blocked_yields_final_without_running_agent(self, mock_embeddings_manager, mock_database):
        chat = self._make_chat(mock_embeddings_manager, mock_database)
        chat._safe_guard_check = lambda question: GuardDecision(
            blocked=True, checked=True, reason="blocked", scope_probability=0.9
        )
        chat.agent = _FakeStreamAgent([])

        events = list(chat.query_stream("bad"))

        assert len(events) == 1
        assert events[0]["event"] == "final"
        assert events[0]["metadata"]["guard"]["blocked"] is True
        assert chat.agent.calls == []

    def test_stream_error_is_reported(self, mock_embeddings_manager, mock_database):
        chat = self._make_chat(mock_embeddings_manager, mock_database)
        chat.agent = _FakeStreamAgent([], error=RuntimeError("boom"))

        events = list(chat.query_stream("hi"))

        assert events[-1]["event"] == "error"
        assert "boom" in events[-1]["message"]


class _FakeSyncAgent:
    def __init__(self, results):
        self._results = list(results)
        self.calls = []

    def run_sync(self, question, **kwargs):
        self.calls.append((question, kwargs))
        result = self._results.pop(0)
        if isinstance(result, BaseException):
            raise result
        return result


def _token_limit_error():
    return UnexpectedModelBehavior("Model token limit (4000) exceeded before any response was generated")


def _tool_history(turns=6):
    history = []
    for index in range(turns):
        history.append(ModelRequest(parts=[UserPromptPart(content=f"user-{index}")], instructions="sys"))
        history.append(
            ModelResponse(parts=[ToolCallPart(tool_name="search_papers", args={}, tool_call_id=f"call-{index}")])
        )
        history.append(
            ModelRequest(
                parts=[
                    ToolReturnPart(
                        tool_name="search_papers",
                        content=f"tool-content-{index}",
                        tool_call_id=f"call-{index}",
                    )
                ],
                instructions="sys",
            )
        )
        history.append(ModelResponse(parts=[TextPart(content=f"answer-{index}")]))
    return history


class TestRAGManagerTokenLimit:
    """Tests for token-limit retries and history compaction."""

    def _make_chat(self, mock_embeddings_manager, mock_database):
        chat = RAGManager(mock_embeddings_manager, mock_database)
        chat._safe_guard_check = lambda question: GuardDecision(blocked=False, checked=True, reason="allowed")
        return chat

    def test_compact_message_history_preserves_pairing_and_recent_turns(self, mock_embeddings_manager, mock_database):
        chat = self._make_chat(mock_embeddings_manager, mock_database)
        history = _tool_history()

        compacted = chat._compact_message_history(history, keep_recent=4)

        assert len(compacted) == len(history)
        assert compacted[2].parts[0].content == HISTORY_COMPACTION_MARKER
        assert compacted[6].parts[0].content == HISTORY_COMPACTION_MARKER
        assert compacted[-2].parts[0].content == "tool-content-5"
        assert history[2].parts[0].content == "tool-content-0"
        assert [type(message) for message in compacted] == [type(message) for message in history]
        assert any(isinstance(message, ModelRequest) for message in compacted)
        for index in range(6):
            assert compacted[index * 4 + 1].parts[0].tool_call_id == f"call-{index}"
            assert compacted[index * 4 + 2].parts[0].tool_call_id == f"call-{index}"

    def test_query_retries_once_on_token_limit(self, mock_embeddings_manager, mock_database):
        chat = self._make_chat(mock_embeddings_manager, mock_database)
        chat._message_history = _tool_history()
        chat.agent = _FakeSyncAgent([_token_limit_error(), _FakeStreamResult("ok", [])])

        result = chat.query("summarize")

        assert result["response"] == "ok"
        assert len(chat.agent.calls) == 2
        first_kwargs = chat.agent.calls[0][1]
        second_kwargs = chat.agent.calls[1][1]
        assert first_kwargs["message_history"][2].parts[0].content == "tool-content-0"
        assert second_kwargs["message_history"][2].parts[0].content == HISTORY_COMPACTION_MARKER
        assert TOKEN_LIMIT_RETRY_INSTRUCTION in second_kwargs["instructions"]
        assert chat._message_history == []

    def test_query_second_token_limit_raises_friendly_error(self, mock_embeddings_manager, mock_database):
        chat = self._make_chat(mock_embeddings_manager, mock_database)
        chat.agent = _FakeSyncAgent([_token_limit_error(), _token_limit_error()])

        with pytest.raises(RAGResponseTooLongError, match=RAG_RESPONSE_TOO_LONG_MESSAGE):
            chat.query("summarize")

        assert len(chat.agent.calls) == 2

    def test_stream_retries_once_on_token_limit(self, mock_embeddings_manager, mock_database):
        chat = self._make_chat(mock_embeddings_manager, mock_database)
        result = _FakeStreamResult("ok", [])
        chat.agent = _FakeStreamAgent(
            [AgentRunResultEvent(result=result)],
            errors=[_token_limit_error()],
        )

        events = list(chat.query_stream("hi"))

        assert events[-1]["event"] == "final"
        assert events[-1]["response"] == "ok"
        assert len(chat.agent.calls) == 2
        assert TOKEN_LIMIT_RETRY_INSTRUCTION in chat.agent.calls[1][1]["instructions"]

    def test_stream_second_token_limit_reports_friendly_error(self, mock_embeddings_manager, mock_database):
        chat = self._make_chat(mock_embeddings_manager, mock_database)
        chat.agent = _FakeStreamAgent([], errors=[_token_limit_error(), _token_limit_error()])

        events = list(chat.query_stream("hi"))

        assert events[-1]["event"] == "error"
        assert events[-1]["code"] == "response_too_long"
        assert events[-1]["message"] == RAG_RESPONSE_TOO_LONG_MESSAGE
        assert len(chat.agent.calls) == 2
