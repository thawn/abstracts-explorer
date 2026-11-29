"""
MCP (Model Context Protocol) server package.

Exposes clustering-analysis tools for LLM assistants. This package is the
canonical import path for the MCP server, tools, resources, and errors.
"""

from typing import Any

from abstracts_explorer.mcp import cache, resources, shared_dependencies  # noqa: F401
from abstracts_explorer.mcp.cache import _lookup_clustering_cache  # noqa: F401
from abstracts_explorer.mcp.errors import ClusterAnalysisError, ToolError
from abstracts_explorer.mcp.resources import _get_mcp_resources, close_mcp_resources  # noqa: F401
from abstracts_explorer.mcp.server import mcp, run_mcp_server

_TOOL_EXPORTS = {
    "analyze_cluster_topics": "abstracts_explorer.mcp.tools.topics",
    "get_conference_topics": "abstracts_explorer.mcp.tools.topics",
    "get_topic_evolution": "abstracts_explorer.mcp.tools.trends",
    "search_papers": "abstracts_explorer.mcp.tools.search",
    "get_paper_details": "abstracts_explorer.mcp.tools.search",
    "summarize_interesting_papers": "abstracts_explorer.mcp.tools.interesting",
    "recommend_related_papers": "abstracts_explorer.mcp.tools.interesting",
    "suggest_authors_to_meet": "abstracts_explorer.mcp.tools.interesting",
    "analyze_topic_relevance": "abstracts_explorer.mcp.tools.relevance",
    "get_cluster_visualization": "abstracts_explorer.mcp.tools.visualization",
    "suggest_search_terms_from_orcid": "abstracts_explorer.mcp.tools.orcid",
}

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


def __getattr__(name: str) -> Any:
    """Lazily import and register MCP tools on first access."""
    module_path = _TOOL_EXPORTS.get(name)
    if module_path is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    import importlib

    module = importlib.import_module(module_path)
    value = getattr(module, name)
    globals()[name] = value
    return value
