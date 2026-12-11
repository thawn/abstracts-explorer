"""
MCP Tools Integration for RAG Chat
==================================

This module provides integration between MCP clustering tools and the RAG chat system.
It normalizes tool arguments to absorb common LLM output quirks and formats tool
execution results for LLM consumption.

The integration allows the LLM to automatically decide when to use clustering tools
to answer questions about conference topics, trends, and developments.
"""

import inspect
import json
import logging
from dataclasses import dataclass
from typing import Callable, Dict, List, Any, Optional, Tuple

from abstracts_explorer.mcp import (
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
from abstracts_explorer.mcp.errors import tool_error_json
from abstracts_explorer.paper_utils import paper_citation_key
from abstracts_explorer.utils.paper_presentation import truncate_abstract

logger = logging.getLogger(__name__)


def abbreviate_result(text: str, max_length: int = 200) -> str:
    """
    Abbreviate a result string for logging.

    Parameters
    ----------
    text : str
        The text to abbreviate.
    max_length : int
        Maximum number of characters to keep (default: 200).

    Returns
    -------
    str
        The original text if short enough, otherwise truncated with '…'.
    """
    if len(text) <= max_length:
        return text
    return text[:max_length] + "…"


def _identity(value: Any) -> Any:
    """Return *value* unchanged."""
    return value


def _paper_citation_label(paper: Dict[str, Any], paper_numbers: Optional[Dict[str, int]]) -> Optional[str]:
    """Return the global ``Paper-N`` label for *paper*, when assigned."""
    if not paper_numbers:
        return None
    number = paper_numbers.get(paper_citation_key(paper))
    return f"Paper-{number}" if number is not None else None


def _paper_prefix(paper: Dict[str, Any], paper_numbers: Optional[Dict[str, int]], index: int) -> str:
    """Return a global citation prefix or a local list number with a period."""
    label = _paper_citation_label(paper, paper_numbers)
    return f"{label}:" if label else f"{index}."


def _join_list(value: Any) -> Any:
    """Join a list of keywords into a space-separated string."""
    if isinstance(value, list):
        return " ".join(str(item) for item in value)
    return value


def _first_or_none(value: Any) -> Any:
    """Return the first list element, or *value* when it is not a list."""
    if isinstance(value, list):
        return value[0] if value else None
    return value


def _first_int_or_none(value: Any) -> Optional[int]:
    """Convert a scalar or first list element to an int."""
    value = _first_or_none(value)
    if value is None:
        return None
    return int(value)


def _to_int_list_or_none(value: Any) -> Optional[List[int]]:
    """Convert a value to a list of ints, discarding invalid entries."""
    values = value if isinstance(value, list) else [value]
    converted: List[int] = []
    for item in values:
        try:
            converted.append(int(item))
        except (TypeError, ValueError):
            continue
    return converted or None


def _to_conference_list(value: Any) -> Any:
    """Normalize a conference value to list form."""
    if isinstance(value, list):
        return value
    if value is None:
        return None
    return [value]


def _to_paper_ids(value: Any) -> Any:
    """Split a comma-separated paper ID string into a list."""
    if isinstance(value, str):
        return [uid.strip() for uid in value.split(",") if uid.strip()]
    return value


@dataclass(frozen=True)
class NormRule:
    """
    One normalization rule for LLM-generated tool arguments.

    Parameters
    ----------
    target : str
        Canonical argument name.
    aliases : tuple of str, optional
        Alternate names produced by the LLM.  Aliases are dropped when the
        canonical name is already present.
    convert : callable, optional
        Conversion applied to the selected value.
    convert_existing : bool, optional
        Whether to convert the value when the canonical name is already
        present.  Defaults to ``True``.
    drop_on_error : bool, optional
        Remove the canonical argument when conversion raises.  Otherwise the
        argument is set to ``None``.
    """

    target: str
    aliases: Tuple[str, ...] = ()
    convert: Callable[[Any], Any] = _identity
    convert_existing: bool = True
    drop_on_error: bool = False


@dataclass(frozen=True)
class ToolSpec:
    """
    Single registry entry describing an MCP tool.

    Parameters
    ----------
    name : str
        Tool name as exposed to the LLM.
    func : callable
        Tool implementation.
    rules : list of NormRule
        Argument-normalization rules applied before dispatch.
    description : str
        Short tool description used in prompts.
    example : str
        Example JSON arguments used in prompts.
    formatter : callable
        Result formatter accepting ``(data, paper_numbers)``.
    """

    name: str
    func: Callable[..., str]
    rules: Tuple[NormRule, ...]
    description: str
    example: str
    formatter: Callable[[Dict[str, Any], Optional[Dict[str, int]]], str]


CONFERENCE_YEARS_RULES = (
    NormRule("conferences", ("conference",), _to_conference_list),
    NormRule("years", ("year",), _to_int_list_or_none),
)

SEARCH_PAPERS_RULES = (
    NormRule("years", ("year",), _to_int_list_or_none),
    NormRule("sessions", ("session",), _to_conference_list),
    NormRule("topic_keywords", ("topic", "query"), _join_list),
    NormRule("conference", ("conferences",), _first_or_none),
    NormRule("limit", ("n_results", "num_results", "max_results", "count"), int, drop_on_error=True),
)

GET_TOPIC_EVOLUTION_RULES = (
    NormRule("topic_keywords", ("topic",), _join_list),
    NormRule("conferences", ("conference",), _to_conference_list),
    NormRule("start_year", ("start",), _first_int_or_none),
    NormRule("end_year", ("end",), _first_int_or_none),
)

ANALYZE_TOPIC_RELEVANCE_RULES = (
    NormRule("topic", ("topic_keywords",), _join_list),
    NormRule("years", ("year",), _to_int_list_or_none),
    NormRule("conferences", ("conference",), _to_conference_list),
)

GET_PAPER_DETAILS_RULES = (
    NormRule("year", ("years",), _first_int_or_none),
    NormRule("conference", ("conferences",), _first_or_none),
    NormRule("paper_id", ("paper_ids",), _first_or_none),
)

SUGGEST_SEARCH_TERMS_FROM_ORCID_RULES = (
    NormRule("orcid", ("orcid_id", "orcidId", "id"), _first_or_none),
    NormRule("max_terms", ("limit", "n_terms", "num_terms", "max_results"), int, drop_on_error=True),
    NormRule("min_year", (), _first_int_or_none),
    NormRule("max_works", ("n_works", "num_works"), int, drop_on_error=True),
)


def _interesting_paper_rules(array_conference: bool) -> Tuple[NormRule, ...]:
    """Build normalization rules for the interesting-paper tools."""
    if array_conference:
        conference_rule = NormRule("conferences", ("conference",), _to_conference_list)
    else:
        conference_rule = NormRule("conference", ("conferences",), _first_or_none)

    return (
        NormRule("paper_ids", ("paper_id", "ids", "paper_uids", "uids"), _to_paper_ids),
        NormRule("years", ("year",), _to_int_list_or_none),
        conference_rule,
        NormRule("limit", ("n_results", "num_results", "max_results", "count"), int, drop_on_error=True),
    )


INTERESTING_PAPER_SINGLE_RULES = _interesting_paper_rules(array_conference=False)
INTERESTING_PAPER_ARRAY_RULES = _interesting_paper_rules(array_conference=True)


def _normalize_args(arguments: Dict[str, Any], rules: Tuple[NormRule, ...]) -> Dict[str, Any]:
    """
    Normalize argument shapes produced by LLMs using declarative rules.

    Parameters
    ----------
    arguments : dict
        Raw arguments dict from the LLM.
    rules : tuple of NormRule
        Rules to apply in order.

    Returns
    -------
    dict
        A new dict with normalized argument values.
    """
    args = dict(arguments)

    for rule in rules:
        if rule.target in args:
            value = args[rule.target]
            for alias in rule.aliases:
                args.pop(alias, None)
            if not rule.convert_existing:
                continue
        else:
            matched_alias = next((name for name in rule.aliases if name in args), None)
            if matched_alias is None:
                continue
            value = args.pop(matched_alias)
            for other_alias in rule.aliases:
                args.pop(other_alias, None)

        try:
            args[rule.target] = rule.convert(value)
        except (ValueError, TypeError):
            if rule.drop_on_error:
                args.pop(rule.target, None)
            else:
                args[rule.target] = None

    return args


def _execute_tool(
    func: Callable,
    arguments: Dict[str, Any],
    rules: Tuple[NormRule, ...],
) -> Any:
    """Normalize arguments, filter unknown keys, and invoke *func*."""
    args = _filter_unknown_kwargs(func, _normalize_args(arguments, rules))
    return func(**args)


def _filter_unknown_kwargs(func: Callable, kwargs: Dict[str, Any]) -> Dict[str, Any]:
    """
    Filter out keyword arguments that are not accepted by *func*, logging a
    warning for each unexpected key.

    This makes MCP tool dispatch tolerant of extra keys that an LLM may send
    (e.g. it produces ``{"year": 2025}`` in addition to ``{"years": [2025]}``
    after normalisation has already renamed the field).

    Parameters
    ----------
    func : callable
        The target function whose signature is used to determine valid keys.
    kwargs : dict
        Keyword arguments intended for *func*.

    Returns
    -------
    dict
        A copy of *kwargs* with unrecognised keys removed.
    """
    try:
        sig = inspect.signature(func)
        valid_params = set(sig.parameters.keys())
        # If the function accepts **kwargs itself, pass everything through
        has_var_keyword = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values())
        if has_var_keyword:
            return dict(kwargs)
    except (ValueError, TypeError):
        # If we can't inspect the signature, pass everything through unchanged
        return dict(kwargs)

    filtered: Dict[str, Any] = {}
    for key, value in kwargs.items():
        if key in valid_params:
            filtered[key] = value
        else:
            logger.warning(f"Ignoring unknown argument '{key}' for {func.__name__}(); " "this key will be dropped.")
    return filtered


def execute_mcp_tool(tool_name: str, arguments: Dict[str, Any]) -> str:
    """
    Execute an MCP tool with the given arguments.

    Arguments are normalized before dispatch to handle common LLM output
    quirks (e.g. ``"year"`` instead of ``"years"``, list values for scalar
    string fields).  After normalization, any keyword arguments that are not
    accepted by the target function are silently dropped with a ``WARNING``
    log entry so that tools never raise ``TypeError`` for unexpected keys.

    Parameters
    ----------
    tool_name : str
        Name of the tool to execute
    arguments : dict
        Arguments to pass to the tool

    Returns
    -------
    str
        Tool execution result (JSON string). Errors (including unknown tool
        names) are returned as ``{"error": ...}`` JSON strings rather than
        raised, so callers always receive a string.
    """
    logger.info("Executing MCP tool: %s with argument keys: %s", tool_name, sorted(arguments))

    spec = TOOL_SPECS.get(tool_name)
    if spec is None:
        logger.warning("Unknown MCP tool requested: %s", tool_name)
        return tool_error_json(f"Unknown MCP tool: {tool_name}")

    try:
        func = globals().get(tool_name, spec.func)
        result = _execute_tool(func, arguments, spec.rules)
        logger.info("MCP tool %s returned: %s", tool_name, abbreviate_result(result))
        return result
    except Exception as e:
        logger.error("MCP tool execution failed: %s", e)
        return tool_error_json(f"Tool execution failed: {str(e)}")


def format_tool_result_for_llm(tool_name: str, result: str, paper_numbers: Optional[Dict[str, int]] = None) -> str:
    """
    Format tool execution result for LLM consumption.

    This function extracts the most relevant information from tool results
    and formats it in a way that's easy for the LLM to process.

    Parameters
    ----------
    tool_name : str
        Name of the tool that was executed
    result : str
        Raw tool result (JSON string)
    paper_numbers : dict, optional
        Mapping from paper identifier to its conversation-wide citation
        number.  When provided, paper-list tools label entries as
        ``Paper-N`` instead of restarting local numbering at 1.

    Returns
    -------
    str
        Formatted result suitable for LLM processing
    """
    try:
        result_data = json.loads(result)
    except json.JSONDecodeError:
        logger.warning(f"Failed to parse tool result as JSON: {result[:100]}...")
        return result

    if "error" in result_data:
        message = str(result_data["error"])
        if message.startswith("Tool execution failed:"):
            return message
        return f"Tool execution failed: {message}"

    spec = TOOL_SPECS.get(tool_name)
    if spec is None:
        logger.warning("No formatter registered for MCP tool: %s", tool_name)
        return result
    return spec.formatter(result_data, paper_numbers)


def _format_topic_relevance_result(data: Dict[str, Any], paper_numbers: Optional[Dict[str, int]] = None) -> str:
    """Format topic relevance result for LLM."""
    lines = [f"Topic Relevance Analysis for '{data.get('topic', 'unknown')}':\n"]

    total = data.get("total_papers", 0)
    total_considered = data.get("total_considered", 0)
    distance = data.get("distance_threshold", 0)
    relevance = data.get("relevance_score", 0)

    lines.append(f"Papers found: {total}/{total_considered} within distance {distance}")
    lines.append(f"Relevance score: {relevance}/100\n")

    if total > 0:
        # Show conferences
        conferences = data.get("conferences", {})
        if conferences:
            lines.append("Conferences:")
            for conf, count in list(conferences.items())[:5]:
                lines.append(f"  {conf}: {count} papers")

        # Show years
        years = data.get("years", {})
        if years:
            lines.append("\nYears:")
            for year, count in sorted(years.items()):
                lines.append(f"  {year}: {count} papers")

        # Show sample papers
        sample_papers = data.get("sample_papers", [])
        if sample_papers:
            lines.append("\nClosest papers:")
            for i, paper in enumerate(sample_papers[:3], 1):
                title = paper.get("title", "Unknown")
                dist = paper.get("distance", 0)
                prefix = _paper_prefix(paper, paper_numbers, i)
                lines.append(f"  {prefix} {title} (distance: {dist:.3f})")

        closest = data.get("closest_distance")
        if closest is not None:
            lines.append(f"\nClosest paper distance: {closest:.3f}")
    else:
        lines.append("\nNo papers found matching the topic within the distance threshold.")

    return "\n".join(lines)


def _format_conference_topics_result(data: Dict[str, Any], paper_numbers: Optional[Dict[str, int]] = None) -> str:
    """Format conference topics result for LLM."""
    conference_results = data.get("conference_results")
    if isinstance(conference_results, list) and conference_results:
        sections = [_format_conference_topics_result(item) for item in conference_results if isinstance(item, dict)]
        if sections:
            return "\n\n".join(sections)

    conference = data.get("conference", "unknown")
    total = data.get("total_papers", 0)
    n_topics = data.get("n_topics", 0)
    lines = [f"Conference Topics for {conference} ({total} papers, {n_topics} topics):\n"]

    topics = data.get("topics", [])
    for topic in topics[:10]:  # Limit to top 10 topics
        name = topic.get("topic") or "Unnamed"
        label = topic.get("label")
        paper_count = topic.get("paper_count", 0)
        keywords = topic.get("keywords", [])

        lines.append(f"\n{name} ({paper_count} papers):")
        if label and label != name:
            lines.append(f"  Label: {label}")
        if keywords:
            lines.append(f"  Keywords: {', '.join(keywords[:8])}")

    return "\n".join(lines)


def _format_topic_evolution_result(data: Dict[str, Any], paper_numbers: Optional[Dict[str, int]] = None) -> str:
    """Format topic evolution result for LLM."""
    lines = [f"Topic Evolution Analysis for '{data.get('topic', 'unknown')}':\n"]

    conference_data = data.get("conference_data", {})
    if conference_data:
        for conference, cdata in conference_data.items():
            lines.append(f"Conference: {conference}")
            year_counts = cdata.get("year_counts", {})
            year_relative = cdata.get("year_relative", {})
            if year_counts:
                lines.append("  Papers per year:")
                for year, count in sorted(year_counts.items()):
                    rel = year_relative.get(year, year_relative.get(str(year), 0))
                    lines.append(f"    {year}: {count} papers ({rel}%)")
            lines.append("")

    total = data.get("total_papers", 0)
    lines.append(f"Total papers found: {total}")

    return "\n".join(lines)


def _format_search_papers_result(data: Dict[str, Any], paper_numbers: Optional[Dict[str, int]] = None) -> str:
    """Format search papers result for LLM."""
    lines = [f"Search Results for '{data.get('topic', 'unknown')}':\n"]

    papers = data.get("papers", [])
    years_filter = data.get("years_filter")
    if years_filter:
        lines.append(f"Filtered by years: {years_filter}")
    lines.append(f"Found {len(papers)} papers:\n")
    if paper_numbers:
        lines.append("Cite papers as [Paper-N](#paper-N) using the labels shown below.\n")

    for i, paper in enumerate(papers, 1):
        title = paper.get("title", "Unknown")
        year = paper.get("year", "")
        prefix = _paper_prefix(paper, paper_numbers, i)
        lines.append(f"{prefix} {title} ({year})")

        # Add abstract snippet if available
        abstract = paper.get("abstract", "")
        if abstract:
            snippet = truncate_abstract(abstract, 150)
            lines.append(f"   {snippet}")

    return "\n".join(lines)


def _format_visualization_result(data: Dict[str, Any], paper_numbers: Optional[Dict[str, int]] = None) -> str:
    """Format visualization result for LLM."""
    lines = ["Cluster Visualization Data Generated:\n"]

    stats = data.get("statistics", {})
    n_points = data.get("n_points", 0)
    n_dims = data.get("n_dimensions", 0)

    lines.append(f"Generated {n_dims}D visualization with {n_points} points")
    lines.append(f"Clusters: {stats.get('n_clusters', 0)}")

    return "\n".join(lines)


def _format_paper_details_result(data: Dict[str, Any], paper_numbers: Optional[Dict[str, int]] = None) -> str:
    """Format paper details result for LLM."""
    papers = data.get("papers", [])
    lines = [f"Paper Details ({len(papers)} found):\n"]

    if not papers:
        lines.append("No papers found matching the given criteria.")
        return "\n".join(lines)

    for i, paper in enumerate(papers, 1):
        title = paper.get("title", "Unknown")
        year = paper.get("year", "")
        conference = paper.get("conference", "")
        prefix = _paper_prefix(paper, paper_numbers, i)
        lines.append(f"\n{prefix} {title} ({conference} {year})")

        authors = paper.get("authors") or []
        if authors:
            lines.append(f"   Authors: {', '.join(authors)}")

        url = paper.get("url") or ""
        if url:
            lines.append(f"   URL: {url}")

        pdf = paper.get("paper_pdf_url") or ""
        if pdf:
            lines.append(f"   PDF: {pdf}")

        session = paper.get("session") or ""
        room = paper.get("room_name") or ""
        if session or room:
            location = f"{session}" + (f" ({room})" if room else "")
            lines.append(f"   Session: {location}")

        keywords = paper.get("keywords") or ""
        if keywords:
            lines.append(f"   Keywords: {keywords}")

        award = paper.get("award") or ""
        if award:
            lines.append(f"   Award: {award}")

        abstract = paper.get("abstract") or ""
        if abstract:
            snippet = truncate_abstract(abstract, 200)
            lines.append(f"   Abstract: {snippet}")

    return "\n".join(lines)


def _format_summarize_interesting_papers_result(
    data: Dict[str, Any], paper_numbers: Optional[Dict[str, int]] = None
) -> str:
    """Format an interesting-paper summary for the LLM."""
    total = data.get("total_interesting", 0)
    filters = data.get("filters", {})
    lines = [f"Interesting Papers Summary ({total} papers):\n"]

    if filters.get("conferences") or filters.get("years"):
        lines.append(f"Filters: conferences={filters.get('conferences')}, years={filters.get('years')}")

    if data.get("warning"):
        lines.append(f"Note: {data['warning']}")

    if total == 0:
        return "\n".join(lines)

    lines.append(f"Rated papers: {data.get('rated_count', 0)}; average rating: {data.get('average_rating', 0)}/5")

    distribution = data.get("rating_distribution", {})
    if distribution:
        dist_text = ", ".join(f"{rating}★: {count}" for rating, count in distribution.items() if count)
        lines.append(f"Rating distribution: {dist_text}")

    conferences = data.get("conferences", {})
    if conferences:
        lines.append("Conferences: " + ", ".join(f"{conf} ({count})" for conf, count in conferences.items()))

    years = data.get("years", {})
    if years:
        lines.append("Years: " + ", ".join(f"{year} ({count})" for year, count in years.items()))

    keywords = data.get("top_keywords", [])
    if keywords:
        lines.append("Top keywords: " + ", ".join(keywords[:10]))

    search_terms = data.get("search_terms", [])
    if search_terms:
        lines.append(
            "Search themes: "
            + ", ".join(f"{item.get('search_term')} ({item.get('count')})" for item in search_terms[:8])
        )

    sessions = data.get("sessions", [])
    if sessions:
        lines.append(
            "Sessions: " + ", ".join(f"{item.get('session')} ({item.get('count')})" for item in sessions[:8])
        )

    summary_papers = data.get("top_rated_papers", [])
    if summary_papers:
        grouped: Dict[str, List[Dict[str, Any]]] = {}
        for paper in summary_papers:
            term = str(paper.get("searchTerm") or "Unknown")
            grouped.setdefault(term, []).append(paper)

        lines.append("\nTop papers per search term (up to 3 each):")
        for term, term_papers in grouped.items():
            lines.append(f"  {term}:")
            for paper in term_papers:
                label = _paper_citation_label(paper, paper_numbers)
                prefix = f"{label}: " if label else ""
                lines.append(f"    - {prefix}{paper.get('title')} ({paper.get('priority')}/5)")
                abstract = paper.get("abstract_snippet", "")
                if abstract:
                    lines.append(f"      Abstract: {abstract}")

    papers = data.get("papers", [])
    if papers:
        lines.append("\nPaper list:")
        for paper in papers:
            label = _paper_citation_label(paper, paper_numbers)
            prefix = f"{label}: " if label else ""
            lines.append(
                f"  - {prefix}{paper.get('title')} — {paper.get('conference')} {paper.get('year')} "
                f"({paper.get('priority')}/5, search term: {paper.get('searchTerm')})"
            )
        if data.get("papers_truncated"):
            lines.append("  (paper list truncated)")

    return "\n".join(lines)


def _format_recommend_related_papers_result(
    data: Dict[str, Any], paper_numbers: Optional[Dict[str, int]] = None
) -> str:
    """Format related-paper recommendations for the LLM."""
    papers = data.get("papers", [])
    lines = [f"Recommended Papers ({len(papers)} found):\n"]

    filters = data.get("filters", {})
    if filters.get("conferences") or filters.get("years"):
        lines.append(f"Scope: conferences={filters.get('conferences')}, years={filters.get('years')}")

    if data.get("warning"):
        lines.append(f"Note: {data['warning']}")

    if not papers:
        return "\n".join(lines)

    for index, paper in enumerate(papers, 1):
        score = paper.get("recommendation_score", 0)
        prefix = _paper_prefix(paper, paper_numbers, index)
        lines.append(
            f"\n{prefix} {paper.get('title')} ({paper.get('conference')} {paper.get('year')}) "
            f"— relevance: {score}"
        )
        reasons = paper.get("recommendation_reasons", [])
        if reasons:
            lines.append(f"   Why: {'; '.join(reasons)}")
        abstract = paper.get("abstract_snippet", "")
        if abstract:
            lines.append(f"   Abstract: {abstract}")

    return "\n".join(lines)


def _format_author_location(paper: Dict[str, Any]) -> str:
    """Format where an author can be found for one of their papers."""
    parts: List[str] = []
    session = paper.get("session")
    room = paper.get("room_name")
    poster = paper.get("poster_position")
    if session:
        parts.append(str(session))
    if room:
        parts.append(f"room {room}")
    if poster:
        parts.append(f"poster {poster}")
    return f" — {', '.join(parts)}" if parts else ""


def _format_suggest_authors_to_meet_result(
    data: Dict[str, Any], paper_numbers: Optional[Dict[str, int]] = None
) -> str:
    """Format suggested authors to meet for the LLM."""
    authors = data.get("authors", [])
    lines = [f"Suggested Authors to Meet ({len(authors)} found):\n"]

    filters = data.get("filters", {})
    if filters.get("conferences") or filters.get("years"):
        lines.append(f"Scope: conferences={filters.get('conferences')}, years={filters.get('years')}")

    if data.get("warning"):
        lines.append(f"Note: {data['warning']}")

    if not authors:
        return "\n".join(lines)

    for index, author in enumerate(authors, 1):
        star = " ⭐" if author.get("starred_author") else ""
        lines.append(
            f"\n{index}. {author.get('name')}{star} — relevance score: {author.get('score', 0)} "
            f"({author.get('similar_paper_count', 0)} similar, "
            f"{author.get('starred_paper_count', 0)} starred)"
        )

        reasons = author.get("why", [])
        if reasons:
            lines.append(f"   Why: {'; '.join(reasons)}")

        for paper in author.get("starred_papers", []):
            lines.append(
                f"   Starred paper: {paper.get('title')} "
                f"({paper.get('conference')} {paper.get('year')}){_format_author_location(paper)}"
            )

        for paper in author.get("papers", []):
            lines.append(
                f"   Similar paper: {paper.get('title')} "
                f"({paper.get('conference')} {paper.get('year')})"
                f"{_format_author_location(paper)}"
            )

    return "\n".join(lines)


def _format_suggest_search_terms_from_orcid_result(
    data: Dict[str, Any], paper_numbers: Optional[Dict[str, int]] = None
) -> str:
    """Format ORCID search-term suggestions for the LLM."""
    orcid_id = data.get("orcid", "unknown")
    name = data.get("name") or "Unknown researcher"
    works_found = data.get("works_found", 0)
    works_used = data.get("works_used", works_found)
    lines = [f"Suggested Search Terms for {name} ({orcid_id}):\n"]
    lines.append(f"Public ORCID works: {works_found} found, {works_used} used")

    keywords = data.get("keywords") or []
    if keywords:
        lines.append("ORCID keywords: " + ", ".join(keywords[:15]))

    if data.get("warning"):
        lines.append(f"Note: {data['warning']}")

    terms = data.get("suggested_terms") or []
    if terms:
        lines.append("\nSuggested search terms:")
        for index, item in enumerate(terms, 1):
            reason = item.get("reason") or ""
            suffix = f" — {reason}" if reason else ""
            lines.append(f"  {index}. {item.get('term')}{suffix}")
    else:
        lines.append("\nNo search terms could be derived from this ORCID record.")

    titles = data.get("recent_titles") or []
    if titles:
        lines.append("\nRecent work titles:")
        for title in titles[:10]:
            lines.append(f"  - {title}")

    return "\n".join(lines)


TOOL_SPECS: Dict[str, ToolSpec] = {
    "search_papers": ToolSpec(
        name="search_papers",
        func=search_papers,
        rules=SEARCH_PAPERS_RULES,
        description="Search for papers on a specific topic. Returns relevant papers from the database.",
        example='{"topic_keywords": "deep learning", "conference": "NeurIPS", "limit": 5}',
        formatter=_format_search_papers_result,
    ),
    "get_conference_topics": ToolSpec(
        name="get_conference_topics",
        func=get_conference_topics,
        rules=CONFERENCE_YEARS_RULES,
        description="Get the main research topics of a conference.",
        example='{"conferences": ["NeurIPS"], "years": [2025]}',
        formatter=_format_conference_topics_result,
    ),
    "analyze_topic_relevance": ToolSpec(
        name="analyze_topic_relevance",
        func=analyze_topic_relevance,
        rules=ANALYZE_TOPIC_RELEVANCE_RULES,
        description=(
            "Analyze the relevance and popularity of a research topic by counting "
            "papers within a specified distance in embedding space."
        ),
        example='{"topic": "transformers", "conferences": ["NeurIPS"], "distance_threshold": 1.1}',
        formatter=_format_topic_relevance_result,
    ),
    "get_topic_evolution": ToolSpec(
        name="get_topic_evolution",
        func=get_topic_evolution,
        rules=GET_TOPIC_EVOLUTION_RULES,
        description="Analyze how a specific topic has evolved over the years.",
        example='{"topic_keywords": "reinforcement learning", "conferences": ["NeurIPS"], "start_year": 2020}',
        formatter=_format_topic_evolution_result,
    ),
    "get_cluster_visualization": ToolSpec(
        name="get_cluster_visualization",
        func=get_cluster_visualization,
        rules=CONFERENCE_YEARS_RULES,
        description="Retrieve pre-computed visualization data for clustered embeddings.",
        example='{"conferences": ["NeurIPS"], "years": [2025]}',
        formatter=_format_visualization_result,
    ),
    "get_paper_details": ToolSpec(
        name="get_paper_details",
        func=get_paper_details,
        rules=GET_PAPER_DETAILS_RULES,
        description="Get detailed metadata for one or more papers by title or paper ID.",
        example='{"title": "attention is all you need"}',
        formatter=_format_paper_details_result,
    ),
    "summarize_interesting_papers": ToolSpec(
        name="summarize_interesting_papers",
        func=summarize_interesting_papers,
        rules=INTERESTING_PAPER_SINGLE_RULES,
        description="Summarize the papers the user marked as interesting.",
        example='{"conference": "ICLR", "years": [2026]}',
        formatter=_format_summarize_interesting_papers_result,
    ),
    "recommend_related_papers": ToolSpec(
        name="recommend_related_papers",
        func=recommend_related_papers,
        rules=INTERESTING_PAPER_ARRAY_RULES,
        description="Recommend further papers based on the user's interesting papers.",
        example='{"conferences": ["ICLR"], "years": [2026], "limit": 10}',
        formatter=_format_recommend_related_papers_result,
    ),
    "suggest_authors_to_meet": ToolSpec(
        name="suggest_authors_to_meet",
        func=suggest_authors_to_meet,
        rules=INTERESTING_PAPER_ARRAY_RULES,
        description="Suggest authors to meet based on the user's interesting papers.",
        example='{"conferences": ["ICLR"], "years": [2026], "limit": 10, "paper_limit": 50}',
        formatter=_format_suggest_authors_to_meet_result,
    ),
    "suggest_search_terms_from_orcid": ToolSpec(
        name="suggest_search_terms_from_orcid",
        func=suggest_search_terms_from_orcid,
        rules=SUGGEST_SEARCH_TERMS_FROM_ORCID_RULES,
        description="Suggest paper search terms based on a researcher's public ORCID record.",
        example='{"orcid": "0000-0002-2315-9247", "max_terms": 15}',
        formatter=_format_suggest_search_terms_from_orcid_result,
    ),
}
