# MCP Tools Module

The MCP tools module provides integration between MCP clustering tools and the
RAG chat system. It normalizes tool arguments to absorb common LLM output
quirks and formats tool execution results for LLM consumption.

## Overview

This module enables the LLM to automatically decide when to use clustering
analysis tools to answer questions about conference topics, trends, and
developments during RAG chat sessions. It also exposes
`summarize_interesting_papers`, `recommend_related_papers`, and
`suggest_authors_to_meet`, which use the paper ratings forwarded from the web
UI, and `suggest_search_terms_from_orcid`, which reads a public ORCID record.

## Quick Start

```python
from abstracts_explorer.mcp_tools import (
    execute_mcp_tool,
    format_tool_result_for_llm,
)

# Execute a tool
result = execute_mcp_tool(
    "get_conference_topics",
    {"conferences": ["NeurIPS"], "years": [2025]},
)

# Format the result for LLM consumption
formatted = format_tool_result_for_llm("get_conference_topics", result)
```

## Conference topics

`get_conference_topics` reads the cached BERTopic hierarchy and uses fixed
level 6 (clamped to the available levels). It returns the level’s parent
labels, aggregated keywords, paper counts, and sample titles without loading
embeddings. The web UI independently defaults to level 4.

## Argument normalization

LLM tool calls are normalized against `TOOL_SPECS[name].rules` before dispatch.
This absorbs common aliases and accidental singular/plural spellings. The
canonical names are the ones listed in the [MCP Server guide](../mcp_server.md).

| Tool | Canonical argument | Accepted aliases |
| ---- | ------------------ | ---------------- |
| most tools | `conferences` | `conference` |
| most tools | `years` | `year` |
| `get_paper_details` | `paper_id` | `paper_ids` |
| interesting-paper tools | `paper_ids` | `paper_id`, `ids`, `paper_uids`, `uids` |
| `search_papers`, `get_topic_evolution` | `topic_keywords` | `topic`, `query` |
| `analyze_topic_relevance` | `topic` | `topic_keywords` |
| `search_papers` | `conference` | `conferences` |
| `get_paper_details`, `summarize_interesting_papers` | `conference` | `conferences` |
| tools with `limit` | `limit` | `n_results`, `num_results`, `max_results`, `count` |
| `suggest_search_terms_from_orcid` | `orcid` | `orcid_id`, `orcidId`, `id` |

Unknown keys are dropped and logged; they do not raise. A value that cannot be
coerced for a rule marked `drop_on_error` (such as a non-integer `limit`) is
dropped rather than failing the call.

## Error envelope

`execute_mcp_tool` always returns a JSON string. Failures, including an unknown
tool name, are converted to the shared envelope:

```json
{"error": "Human-readable message"}
```

`ToolError.from_exception` preserves an existing `ToolError`, maps
`ValueError`/`TypeError` to a message-only error, and hides unexpected
exception details behind a contextual message that points to the server logs.
`ClusterAnalysisError` is a `ToolError` subclass. When formatted for the LLM,
shared error results become `Tool execution failed: <message>` without
double-wrapping.

## API Reference

```{eval-rst}
.. automodule:: abstracts_explorer.mcp_tools
   :members:
   :undoc-members:
   :show-inheritance:
```
