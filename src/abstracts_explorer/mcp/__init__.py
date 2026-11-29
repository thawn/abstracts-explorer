"""
MCP (Model Context Protocol) server package.

Exposes clustering-analysis tools for LLM assistants. This package is the
canonical import path for the MCP server, tools, resources, and errors.
"""

from abstracts_explorer.mcp import tools as _tools  # noqa: F401  (registers MCP tools)
from abstracts_explorer.mcp.cache import _lookup_clustering_cache  # noqa: F401
from abstracts_explorer.mcp.errors import ClusterAnalysisError, ToolError
from abstracts_explorer.mcp.resources import _get_mcp_resources, close_mcp_resources  # noqa: F401
from abstracts_explorer.mcp.server import mcp, run_mcp_server
from abstracts_explorer.mcp.tools import (
    analyze_cluster_topics,
    analyze_topic_relevance,
    get_cluster_visualization,
    get_conference_topics,
    get_paper_details,
    get_topic_evolution,
    recommend_related_papers,
    search_papers,
    suggest_authors_to_meet,
    suggest_search_terms_from_orcid,
    summarize_interesting_papers,
)
from abstracts_explorer.mcp.tools.topics import (  # noqa: F401
    _get_conference_topics_for_single_conference,
)

__all__ = [
    "ClusterAnalysisError",
    "ToolError",
    "mcp",
    "run_mcp_server",
    "close_mcp_resources",
    "analyze_cluster_topics",
    "get_conference_topics",
    "get_topic_evolution",
    "search_papers",
    "get_paper_details",
    "summarize_interesting_papers",
    "recommend_related_papers",
    "suggest_authors_to_meet",
    "analyze_topic_relevance",
    "get_cluster_visualization",
    "suggest_search_terms_from_orcid",
]
