"""
Pydantic-AI tool wrappers around the MCP tools.
"""

import json
import logging
from typing import Any, Callable, Dict, List, Optional

from pydantic_ai import RunContext

from abstracts_explorer.mcp import (
    analyze_topic_relevance as mcp_analyze_topic_relevance,
    get_cluster_visualization as mcp_get_cluster_visualization,
    get_conference_topics as mcp_get_conference_topics,
    get_paper_details as mcp_get_paper_details,
    get_topic_evolution as mcp_get_topic_evolution,
    recommend_related_papers as mcp_recommend_related_papers,
    search_papers as mcp_search_papers,
    suggest_authors_to_meet as mcp_suggest_authors_to_meet,
    suggest_search_terms_from_orcid as mcp_suggest_search_terms_from_orcid,
    summarize_interesting_papers as mcp_summarize_interesting_papers,
)
from abstracts_explorer.mcp.errors import ToolError, tool_error_json
from abstracts_explorer.mcp_tools import abbreviate_result, format_tool_result_for_llm
from abstracts_explorer.profiling import profile_span
from abstracts_explorer.rag.tool_context import RAGToolContext
from abstracts_explorer.utils.conference_utils import resolve_conference_years

logger = logging.getLogger(__name__)


def _normalize_conference(name: str) -> str:
    """Return a conference name without a trailing year, case-folded."""
    return resolve_conference_years(name, None)[0].casefold()


def _matches_default_scope(
    ctx: RunContext[RAGToolContext],
    explicit_conferences: Optional[List[str]],
) -> bool:
    """
    Return whether explicit conferences stay within the UI-selected scope.

    The web UI conference, year, and session selectors form one scoped bundle:
    sessions and default years only apply to the conference they were fetched
    for.  An explicit request for a different conference is outside that scope.

    Parameters
    ----------
    ctx : RunContext[RAGToolContext]
        Agent context with dependencies.
    explicit_conferences : list of str or None
        Conferences explicitly requested by the LLM, if any.

    Returns
    -------
    bool
        ``True`` when defaults may be applied, ``False`` for a different
        conference scope.
    """
    if not explicit_conferences or not ctx.deps.conferences:
        return True
    defaults = {_normalize_conference(name) for name in ctx.deps.conferences}
    matches = all(_normalize_conference(name) in defaults for name in explicit_conferences)
    if not matches and (ctx.deps.years or ctx.deps.sessions):
        logger.info(
            "Ignoring UI year/session defaults for non-selected conference scope: %s",
            explicit_conferences,
        )
    return matches


def _resolve_years(
    ctx: RunContext[RAGToolContext],
    explicit_years: Optional[List[int]],
    *,
    matches_scope: bool,
) -> Optional[List[int]]:
    """Return explicit years, or UI default years when still in scope."""
    if explicit_years is not None:
        return list(explicit_years)
    if matches_scope and ctx.deps.years:
        return list(ctx.deps.years)
    return None


def _resolve_sessions(
    ctx: RunContext[RAGToolContext],
    explicit_years: Optional[List[int]],
    *,
    matches_scope: bool,
) -> Optional[List[str]]:
    """Return UI sessions only when the conference/year scope still matches."""
    if not matches_scope or not ctx.deps.sessions:
        return None
    if explicit_years is not None and ctx.deps.years:
        if set(explicit_years) != set(ctx.deps.years):
            return None
    return list(ctx.deps.sessions)


def _run_rag_tool(
    ctx: RunContext[RAGToolContext],
    tool_name: str,
    mcp_func: Callable[..., str],
    kwargs: Dict[str, Any],
) -> str:
    """
    Execute an MCP tool and record its result for post-processing.

    Parameters
    ----------
    ctx : RunContext[RAGToolContext]
        Agent context with dependencies.
    tool_name : str
        Name of the tool as exposed to the LLM.
    mcp_func : callable
        MCP server function to invoke.
    kwargs : dict
        Keyword arguments for *mcp_func*.

    Returns
    -------
    str
        Human-readable tool result for the LLM.
    """
    cache_key = f"{tool_name}:{json.dumps(kwargs, sort_keys=True, default=str)}"
    with ctx.deps.tool_cache_lock:
        cached = ctx.deps.tool_cache.get(cache_key)

    if cached is not None:
        logger.info("Tool cache hit: %s(keys=%s)", tool_name, sorted(kwargs))
        is_error = False
        try:
            parsed = json.loads(cached)
            is_error = isinstance(parsed, dict) and "error" in parsed
        except (TypeError, ValueError):
            parsed = None
        if is_error:
            note = (
                "\n\nNote: this identical tool call already ran and returned an error. "
                "Do not repeat it; change the arguments or answer with the data you have."
            )
        else:
            note = "\n\nNote: identical tool call reused from this query's cache."
        paper_numbers = ctx.deps.citations.register(tool_name, parsed)
        return format_tool_result_for_llm(tool_name, cached, paper_numbers) + note

    logger.info("Tool call: %s(keys=%s)", tool_name, sorted(kwargs))
    try:
        with profile_span(f"tool.{tool_name}", "tool", cached=False):
            raw = mcp_func(**kwargs)
    except ToolError as exc:
        raw = tool_error_json(str(exc))
    logger.info("Tool result: %s → %s", tool_name, abbreviate_result(raw))
    with ctx.deps.tool_cache_lock:
        ctx.deps.tool_cache[cache_key] = raw
    ctx.deps.tool_results.append({"name": tool_name, "raw_result": raw})
    try:
        parsed = json.loads(raw)
    except (TypeError, ValueError):
        parsed = None
    paper_numbers = ctx.deps.citations.register(tool_name, parsed)
    return format_tool_result_for_llm(tool_name, raw, paper_numbers)


def _tool_search_papers(
    ctx: RunContext[RAGToolContext],
    topic_keywords: str,
    limit: Optional[int] = None,
    years: Optional[List[int]] = None,
    conference: Optional[str] = None,
    n_results: Optional[int] = None,
) -> str:
    """Search for papers about a specific topic using semantic search.

    Use this tool to find papers related to a research topic. Returns
    matching papers with titles, abstracts, and relevance scores.

    A conference must be specified. If not provided by the user, the
    currently selected conference from the web UI is used automatically.
    The currently selected year and session filters are also applied
    automatically when not explicitly provided.  Those defaults are scoped
    to the UI-selected conference: for a different conference they are
    dropped, while explicitly provided years still apply.

    Parameters
    ----------
    ctx : RunContext[RAGToolContext]
        Agent context with dependencies.
    topic_keywords : str
        Keywords describing the topic to search for.
    limit : int, optional
        Number of papers to return (default: 10, or session default).
    years : list of int, optional
        Filter by publication years (e.g. [2024, 2025]).
        When omitted, the default year(s) from the current session are used
        only when searching the UI-selected conference.
    conference : str, optional
        Filter by conference name (e.g. "NeurIPS", "ICLR").
        When omitted, the default conference from the current session is used.
    n_results : int, optional
        Optional alias for ``limit`` accepted from LLM tool calls.
    """
    count = limit if limit is not None else (n_results if n_results is not None else (ctx.deps.limit or 10))
    count = max(1, min(int(count), 50))
    kwargs: Dict[str, Any] = {"topic_keywords": topic_keywords, "limit": count}

    explicit_conferences = [conference] if conference else None
    matches_scope = _matches_default_scope(ctx, explicit_conferences)

    # Determine conference: explicit param > deps default
    if conference:
        kwargs["conference"] = conference
    elif ctx.deps.conferences:
        kwargs["conference"] = ctx.deps.conferences[0]

    resolved_years = _resolve_years(ctx, years, matches_scope=matches_scope)
    if resolved_years is not None:
        kwargs["years"] = resolved_years

    # Session selection from the web UI is enforced for its conference/year
    # scope, but never for a different conference or year requested by the LLM.
    resolved_sessions = _resolve_sessions(ctx, years, matches_scope=matches_scope)
    if resolved_sessions:
        kwargs["sessions"] = resolved_sessions

    return _run_rag_tool(ctx, "search_papers", mcp_search_papers, kwargs)


def _tool_get_conference_topics(
    ctx: RunContext[RAGToolContext],
    conference: Optional[str] = None,
) -> str:
    """Get the main research topics of a conference.

    Returns the key research topics covered at the conference, each with
    a descriptive name, representative keywords, paper count, and example
    paper titles.

    A conference must be specified. If not provided by the user, the
    currently selected conference from the web UI is used automatically.
    The UI year default is only applied for the UI-selected conference.

    Parameters
    ----------
    ctx : RunContext[RAGToolContext]
        Agent context with dependencies.
    conference : str, optional
        Conference name (e.g. "NeurIPS").
        When omitted, the default conference from the current session is used.
    """
    explicit_conferences = [conference] if conference else None
    matches_scope = _matches_default_scope(ctx, explicit_conferences)

    # Determine conferences: explicit param > deps default
    if conference:
        conferences = [conference]
    elif ctx.deps.conferences:
        conferences = ctx.deps.conferences
    else:
        conferences = None

    years = _resolve_years(ctx, None, matches_scope=matches_scope)

    kwargs = {"conferences": conferences, "years": years}
    return _run_rag_tool(ctx, "get_conference_topics", mcp_get_conference_topics, kwargs)


def _tool_get_topic_evolution(
    ctx: RunContext[RAGToolContext],
    topic_keywords: str,
    conferences: Optional[list[str]] = None,
    start_year: Optional[int] = None,
    end_year: Optional[int] = None,
) -> str:
    """Analyze how a topic has evolved over the years.

    Use this tool to understand trends and year-over-year changes
    in a research topic. Returns paper counts and relative percentages
    by year for one or more conferences.

    At least one conference must be specified. If not provided by the user,
    the currently selected conferences from the web UI are used automatically.

    Parameters
    ----------
    ctx : RunContext[RAGToolContext]
        Agent context with dependencies.
    topic_keywords : str
        Keywords describing the topic to analyze (e.g. "transformers attention").
    conferences : list of str, optional
        Conference names to analyze (e.g. ["NeurIPS", "ICLR"]).
        When omitted, the default conferences from the current session are used.
    start_year : int, optional
        Start year for analysis (inclusive).
    end_year : int, optional
        End year for analysis (inclusive).
    """
    kwargs: Dict[str, Any] = {"topic_keywords": topic_keywords}

    # Determine conferences: explicit param > deps default
    if conferences:
        kwargs["conferences"] = conferences
    elif ctx.deps.conferences:
        kwargs["conferences"] = ctx.deps.conferences

    if start_year is not None:
        kwargs["start_year"] = start_year
    if end_year is not None:
        kwargs["end_year"] = end_year

    return _run_rag_tool(ctx, "get_topic_evolution", mcp_get_topic_evolution, kwargs)


def _tool_analyze_topic_relevance(
    ctx: RunContext[RAGToolContext],
    topic: str,
    distance_threshold: float = 1.1,
    conference: Optional[str] = None,
    years: Optional[List[int]] = None,
) -> str:
    """Analyze the relevance or popularity of a topic at a conference.

    Use this tool to count how many papers are semantically similar to a
    topic, measuring how prevalent or important a research topic is.
    Returns relevance score, paper counts, and conference/year breakdowns.

    A conference must be specified. If not provided by the user, the
    currently selected conference from the web UI is used automatically.
    The currently selected year is also applied automatically when not
    explicitly provided, but only for the UI-selected conference.

    Parameters
    ----------
    ctx : RunContext[RAGToolContext]
        Agent context with dependencies.
    topic : str
        The topic or research question to analyze.
    distance_threshold : float
        Maximum distance to consider papers relevant (default: 1.1).
    conference : str, optional
        Conference name to analyze (e.g. "NeurIPS", "ICLR").
        When omitted, the default conference from the current session is used.
    years : list of int, optional
        Filter results to specific years.
        When omitted, the default year(s) from the current session are used
        only when analyzing the UI-selected conference.
    """
    kwargs: Dict[str, Any] = {"topic": topic, "distance_threshold": distance_threshold}

    explicit_conferences = [conference] if conference else None
    matches_scope = _matches_default_scope(ctx, explicit_conferences)

    # Determine conferences: explicit param > deps default
    if conference:
        kwargs["conferences"] = [conference]
    elif ctx.deps.conferences:
        kwargs["conferences"] = ctx.deps.conferences

    resolved_years = _resolve_years(ctx, years, matches_scope=matches_scope)
    if resolved_years is not None:
        kwargs["years"] = resolved_years

    return _run_rag_tool(ctx, "analyze_topic_relevance", mcp_analyze_topic_relevance, kwargs)


def _tool_get_cluster_visualization(
    ctx: RunContext[RAGToolContext],
    conference: Optional[str] = None,
) -> str:
    """Generate 2D visualization data for pre-computed clustered paper embeddings.

    Use this tool to produce data for plotting papers grouped by topic
    cluster. Returns points with x/y coordinates and cluster assignments.

    A conference must be specified. If not provided by the user, the
    currently selected conference from the web UI is used automatically.

    Parameters
    ----------
    ctx : RunContext[RAGToolContext]
        Agent context with dependencies.
    conference : str, optional
        Conference name to retrieve visualization for (e.g. "NeurIPS").
        When omitted, the default conference from the current session is used.
    """
    explicit_conferences = [conference] if conference else None
    matches_scope = _matches_default_scope(ctx, explicit_conferences)

    # Determine conferences: explicit param > deps default
    if conference:
        conferences = [conference]
    elif ctx.deps.conferences:
        conferences = ctx.deps.conferences
    else:
        conferences = None

    years = _resolve_years(ctx, None, matches_scope=matches_scope)

    kwargs = {"conferences": conferences, "years": years}
    return _run_rag_tool(ctx, "get_cluster_visualization", mcp_get_cluster_visualization, kwargs)


def _tool_get_paper_details(
    ctx: RunContext[RAGToolContext],
    title: Optional[str] = None,
    paper_id: Optional[str] = None,
    conference: Optional[str] = None,
    year: Optional[int] = None,
    limit: int = 5,
) -> str:
    """Get detailed metadata for specific papers from the database.

    Use this tool when the user asks about: who wrote a paper, paper authors,
    where to find a paper, PDF or poster links, session or room details,
    paper awards, or any other metadata about a specific paper.

    At least one of title or paper_id must be provided. A conference filter
    is applied automatically from the current web UI selection when not
    explicitly provided.

    Parameters
    ----------
    ctx : RunContext[RAGToolContext]
        Agent context with dependencies.
    title : str, optional
        Title or partial title to search for (case-insensitive).
    paper_id : str, optional
        Paper identifier. Accepts a ``Paper-N`` citation label from an earlier
        tool result, a uid, or an original conference/OpenReview ID.
    conference : str, optional
        Filter by conference name (e.g. "NeurIPS", "ICLR").
        When omitted, the default conference from the current session is used.
    year : int, optional
        Filter by publication year.
        When omitted, the default year from the current session is used.
    limit : int
        Maximum number of papers to return when searching by title (default: 5).
    """
    kwargs: Dict[str, Any] = {"limit": limit}
    if title:
        kwargs["title"] = title
    if paper_id:
        resolved = ctx.deps.citations.resolve_reference(paper_id)
        if resolved is not None:
            paper_id = resolved.get("uid") or paper_id
        kwargs["paper_id"] = paper_id

    explicit_conferences = [conference] if conference else None
    matches_scope = _matches_default_scope(ctx, explicit_conferences)

    # Determine conference: explicit param > deps default
    if conference:
        kwargs["conference"] = conference
    elif ctx.deps.conferences:
        kwargs["conference"] = ctx.deps.conferences[0]

    # Determine year: explicit param > deps default (only within UI scope)
    if year is not None:
        kwargs["year"] = year
    elif matches_scope and ctx.deps.years:
        kwargs["year"] = ctx.deps.years[0]

    return _run_rag_tool(ctx, "get_paper_details", mcp_get_paper_details, kwargs)


def _tool_summarize_interesting_papers(
    ctx: RunContext[RAGToolContext],
    conference: Optional[str] = None,
    years: Optional[List[int]] = None,
) -> str:
    """Summarize the papers the user marked as interesting.

    Use this tool when the user asks for a summary, overview, or recap of the
    papers they starred, liked, marked, or rated as interesting. The user's
    ratings are provided automatically by the web UI, so do not ask for paper
    IDs.

    Parameters
    ----------
    ctx : RunContext[RAGToolContext]
        Agent context with dependencies.
    conference : str, optional
        Conference filter (e.g. "ICLR" or "ICLR 2026"). When omitted, the
        currently selected conference from the web UI is used automatically.
    years : list of int, optional
        Year filter. When omitted, the currently selected year from the web UI
        is used automatically.
    """
    priorities = ctx.deps.paper_priorities or {}
    if not priorities:
        return (
            "No papers have been marked as interesting yet. " "Rate papers with the star buttons in the web UI first."
        )

    explicit_conferences = [conference] if conference else None
    matches_scope = _matches_default_scope(ctx, explicit_conferences)
    conferences = explicit_conferences or (ctx.deps.conferences or None)
    resolved_years = _resolve_years(ctx, years, matches_scope=matches_scope)

    kwargs: Dict[str, Any] = {"priorities": priorities}
    if conferences:
        kwargs["conference"] = conferences[0]
    if resolved_years:
        kwargs["years"] = resolved_years

    return _run_rag_tool(ctx, "summarize_interesting_papers", mcp_summarize_interesting_papers, kwargs)


def _tool_recommend_related_papers(
    ctx: RunContext[RAGToolContext],
    conferences: Optional[List[str]] = None,
    years: Optional[List[int]] = None,
    limit: int = 10,
) -> str:
    """Recommend further papers based on the user's interesting papers.

    Use this tool when the user asks for suggestions, recommendations, or
    related papers based on the papers they starred, liked, marked, or rated
    as interesting. Already-rated papers are excluded. The user's ratings are
    provided automatically by the web UI, so do not ask for paper IDs.

    Parameters
    ----------
    ctx : RunContext[RAGToolContext]
        Agent context with dependencies.
    conferences : list of str, optional
        Restrict recommendations to these conferences. When omitted, the
        currently selected conferences from the web UI are used automatically.
    years : list of int, optional
        Restrict recommendations to these years. When omitted, the currently
        selected years from the web UI are used automatically.
    limit : int, optional
        Number of recommendations to return (default: 10).
    """
    priorities = ctx.deps.paper_priorities or {}
    if not priorities:
        return (
            "No papers have been marked as interesting yet. " "Rate papers with the star buttons in the web UI first."
        )

    matches_scope = _matches_default_scope(ctx, conferences)
    resolved_conferences = conferences if conferences else (ctx.deps.conferences or None)
    resolved_years = _resolve_years(ctx, years, matches_scope=matches_scope)

    kwargs: Dict[str, Any] = {"priorities": priorities, "limit": limit}
    if resolved_conferences:
        kwargs["conferences"] = resolved_conferences
    if resolved_years:
        kwargs["years"] = resolved_years

    return _run_rag_tool(ctx, "recommend_related_papers", mcp_recommend_related_papers, kwargs)


def _tool_suggest_authors_to_meet(
    ctx: RunContext[RAGToolContext],
    conferences: Optional[List[str]] = None,
    years: Optional[List[int]] = None,
    limit: int = 10,
    paper_limit: int = 50,
) -> str:
    """Suggest authors to meet based on the user's interesting papers.

    Use this tool when the user asks who to meet, which authors to talk to, or
    who works on similar topics at the conference. The user's ratings are
    provided automatically by the web UI, so do not ask for paper IDs.

    Parameters
    ----------
    ctx : RunContext[RAGToolContext]
        Agent context with dependencies.
    conferences : list of str, optional
        Restrict similar papers to these conferences. When omitted, the
        currently selected conferences from the web UI are used automatically.
    years : list of int, optional
        Restrict similar papers to these years. When omitted, the currently
        selected years from the web UI are used automatically.
    limit : int, optional
        Maximum number of authors to return (default: 10).
    paper_limit : int, optional
        Maximum number of similar papers to consider (default: 50).
    """
    priorities = ctx.deps.paper_priorities or {}
    if not priorities:
        return (
            "No papers have been marked as interesting yet. " "Rate papers with the star buttons in the web UI first."
        )

    matches_scope = _matches_default_scope(ctx, conferences)
    resolved_conferences = conferences if conferences else (ctx.deps.conferences or None)
    resolved_years = _resolve_years(ctx, years, matches_scope=matches_scope)

    kwargs: Dict[str, Any] = {"priorities": priorities, "limit": limit, "paper_limit": paper_limit}
    if resolved_conferences:
        kwargs["conferences"] = resolved_conferences
    if resolved_years:
        kwargs["years"] = resolved_years

    return _run_rag_tool(ctx, "suggest_authors_to_meet", mcp_suggest_authors_to_meet, kwargs)


def _tool_suggest_search_terms_from_orcid(
    ctx: RunContext[RAGToolContext],
    orcid: str,
    max_terms: int = 15,
    min_year: Optional[int] = None,
) -> str:
    """Suggest paper search terms based on the user's public ORCID record.

    Use this tool when the user provides an ORCID iD or profile URL and asks
    what to search for at the conference. If the user has not provided an ORCID
    iD, ask them for it; do not guess. The tool reads public ORCID works and
    keywords and returns concise search terms.

    Parameters
    ----------
    ctx : RunContext[RAGToolContext]
        Agent context with dependencies.
    orcid : str
        ORCID iD or ORCID profile URL (e.g. "0000-0002-2315-9247").
    max_terms : int, optional
        Maximum number of search terms to return (default: 15).
    min_year : int, optional
        Only consider works published in or after this year.
    """
    kwargs: Dict[str, Any] = {"orcid": orcid, "max_terms": max_terms}
    if min_year is not None:
        kwargs["min_year"] = min_year

    return _run_rag_tool(
        ctx,
        "suggest_search_terms_from_orcid",
        mcp_suggest_search_terms_from_orcid,
        kwargs,
    )
