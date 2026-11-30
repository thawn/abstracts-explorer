# RAG Module

The RAG (Retrieval-Augmented Generation) module provides a chat interface for querying papers using LLMs.

## Overview

The `RAGManager` class implements:

- Retrieval-Augmented Generation for paper queries
- Conversation history management
- Integration with LM Studio LLM backend
- Context building from relevant papers
- **NEW: MCP Clustering Tools Integration** - Automatic tool calling for topic analysis

## Class Reference

```{eval-rst}
.. automodule:: abstracts_explorer.rag
   :members:
   :undoc-members:
   :show-inheritance:
   :special-members: __init__
   :exclude-members: datetime, dataclass, field, Path, List, Dict, Optional, Any, Agent, RunContext, Tool, ModelMessage, ModelRequest, OpenAIChatModel, OpenAIProvider, ModelSettings, logger
```

## Usage Examples

### Basic Setup

```python
from abstracts_explorer.db import DatabaseManager
from abstracts_explorer.embeddings import EmbeddingsManager
from abstracts_explorer.rag import RAGManager

# Initialize embeddings manager and database (both are required)
em = EmbeddingsManager()
db = DatabaseManager()

# Initialize RAG chat
chat = RAGManager(
    embeddings_manager=em,
    database=db,
    backend_url="http://localhost:1234",
    model="diffbot-small-xl-2508"
)
```

### Simple Query

```python
# Ask a question
response = chat.query(
    "What are the latest developments in transformer architectures?"
)

print(response)
```

### Conversation

```python
# Start a conversation
response1 = chat.query("Tell me about vision transformers")
print(response1)

# Continue the conversation (maintains context)
response2 = chat.query("What are their main advantages?")
print(response2)

response3 = chat.query("Can you explain the first paper in more detail?")
print(response3)
```

### Custom Parameters

Per-query settings are passed as a `RAGQueryOptions` object. Model-level
settings such as `temperature` are configured on `RAGManager` itself.

```python
from abstracts_explorer.rag import RAGQueryOptions

# Query with custom settings
response = chat.query(
    "Explain self-attention mechanisms",
    options=RAGQueryOptions(
        limit=10,  # Use 10 papers for context
        system_prompt="You are a helpful research assistant.",
    ),
)
```

`RAGQueryOptions` accepts `limit`, `system_prompt`, `conferences`, `years`,
`sessions`, `available_conferences`, and `paper_priorities`. Passing these as
keyword arguments to `query`/`query_stream` is still supported for
convenience.

## MCP Clustering Tools Integration

`RAGManager` integrates with MCP tools, allowing the LLM to automatically analyze conference topics, trends, and developments.

### What Are MCP Tools?

MCP (Model Context Protocol) tools are specialized functions that the LLM can call to perform specific tasks. The RAG system includes the following tools:

1. **get_conference_topics** - Analyze overall conference topics
2. **get_topic_evolution** - Track how topics evolve over time
3. **search_papers** - Find recent papers in specific areas
4. **analyze_topic_relevance** - Measure how prominent a topic is
5. **get_cluster_visualization** - Generate cluster visualizations
6. **get_paper_details** - Look up authors, links, sessions, and other metadata
7. **summarize_interesting_papers** - Summarize the papers the user marked as interesting
8. **recommend_related_papers** - Suggest related papers based on the user's interesting papers
9. **suggest_authors_to_meet** - Suggest authors to meet based on the user's interesting papers
10. **suggest_search_terms_from_orcid** - Suggest search terms from a public ORCID record

The full parameter reference lives in the [MCP Server guide](../mcp_server.md).

### How It Works

When MCP tools are enabled (default), the LLM automatically decides when to use clustering tools based on the user's question:

```python
from abstracts_explorer.embeddings import EmbeddingsManager
from abstracts_explorer.db import DatabaseManager
from abstracts_explorer.rag import RAGManager, RAGQueryOptions

# Initialize components
em = EmbeddingsManager()
db = DatabaseManager()

# Create RAG chat with MCP tools enabled (default)
chat = RAGManager(em, db, enable_mcp_tools=True)

# Ask about general topics - LLM will use clustering tools
response = chat.query("What are the main research topics at NeurIPS?")
print(response)
# The LLM automatically calls get_conference_topics() and analyzes the results

# Ask about trends - LLM uses topic evolution tool
response = chat.query("How have transformers evolved at NeurIPS over the years?")
print(response)
# The LLM calls get_topic_evolution(topic_keywords="transformers")

# Ask about recent work - LLM uses recent developments tool
response = chat.query("What are the latest papers on reinforcement learning?")
print(response)
# The LLM calls search_papers(topic_keywords="reinforcement learning")

# Summarize interesting papers and recommend related work.
# The web UI forwards these ratings automatically; API callers can pass them
# through RAGQueryOptions.
response = chat.query(
    "Summarize my interesting papers for ICLR 2026 and suggest related work",
    options=RAGQueryOptions(
        conferences=["ICLR"],
        years=[2026],
        paper_priorities={"paper-uid": {"priority": 5, "searchTerm": "llms"}},
    ),
)
print(response)
# The LLM calls summarize_interesting_papers, recommend_related_papers, and suggest_authors_to_meet
```

### Tool Selection

The LLM automatically decides which tool(s) to use based on the question:

- **Questions about "main topics", "themes", "areas"** → Uses `get_conference_topics`
- **Questions about "evolution", "trends", "over time"** → Uses `get_topic_evolution`
- **Questions about "recent", "latest", "new"** → Uses `search_papers`
- **Questions about "papers I marked/starred/rated as interesting"** → Uses `summarize_interesting_papers`
- **Questions about suggestions/recommendations based on interesting papers** → Uses `recommend_related_papers`
- **Questions about who to meet, talk to, or network with** → Uses `suggest_authors_to_meet`
- **Questions about specific papers** → Uses standard RAG (no tools)

### Disabling MCP Tools

If you want to disable MCP tools and use only standard RAG:

```python
# Disable MCP tools
chat = RAGManager(em, db, enable_mcp_tools=False)

# Now all queries use only paper embeddings search
response = chat.query("What are the main topics?")
# Will search for relevant papers instead of clustering
```

### Combining Tools with RAG

The LLM can use both tools AND paper retrieval in the same query:

```python
# Complex query that might use both
response = chat.query(
    "What are the main topics at NeurIPS, and can you explain "
    "the attention mechanism paper in detail?"
)
# The LLM might:
# 1. Call get_conference_topics() to identify main topics
# 2. Search for "attention mechanism" papers
# 3. Combine both to generate comprehensive answer
```

### Tool Call Examples

Here are example questions that trigger different tools:

```python
# Cluster analysis
chat.query("What topics are covered in the conference?")
chat.query("Show me the main research areas")
chat.query("Analyze the distribution of papers by topic")

# Topic evolution
chat.query("How has deep learning research changed over time?")
chat.query("Show me the trend for transformer papers from 2020-2025")
chat.query("Has interest in GANs increased or decreased?")

# Recent developments
chat.query("What are the latest papers on LLMs?")
chat.query("Show me recent work in computer vision")
chat.query("What's new in the last 2 years for neural architecture search?")

# Specific papers (no tools, standard RAG)
chat.query("Explain the Vision Transformer paper")
chat.query("What does the BERT paper say about pre-training?")
chat.query("Find papers about attention mechanisms")
```

### Advanced: Tool Call Debugging

To see which tools the LLM is calling, check the logs:

```python
import logging

# Enable debug logging
logging.basicConfig(level=logging.INFO)

# Now tool calls will be logged
chat = RAGManager(em, db, enable_mcp_tools=True)
response = chat.query("What are the main topics?")
# Logs: "LLM requested tool: get_conference_topics with args: {'n_clusters': 8}"
```

### Requirements

MCP tools require:

- **Embeddings created**: Run `abstracts-explorer embeddings create` first
- **Papers downloaded**: Have conference data in database
- **Tool-capable LLM**: Model must support function calling (e.g., GPT-3.5+, Gemma 3, Claude)

If your LLM doesn't support function calling, disable MCP tools:

```python
chat = RAGManager(em, db, enable_mcp_tools=False)
```

### Conference, Year, and Session Context

```python
# Query papers from a specific conference, year, and set of sessions
response = chat.query(
    "What are the main themes?",
    conferences=["NeurIPS"],
    years=[2025],
    sessions=["Oral Session 1", "Spotlight Session"],
)
```

The `sessions` filter is applied automatically to `search_papers` and cannot be
overridden by the LLM.  It is typically populated from the web UI session
selector.  The UI conference, year, and session selection forms one scoped
bundle: when the agent searches a different conference, the UI session and
default-year filters are dropped so the other conference is not filtered by
session names or years that belong to the selected conference.  Years that the
LLM explicitly passes still apply.

## Conversation Management

### Reset Conversation

```python
# Clear conversation history
chat.reset_conversation()

# Start fresh conversation
response = chat.query("New topic...")
```

### Export Conversation

```python
# Export to JSON file
chat.export_conversation("conversation.json")

# Export returns the conversation data
conversation_data = chat.export_conversation("chat_history.json")
```

### Conversation Format

Exported conversations include:

```python
{
    "timestamp": "2025-11-26T10:00:00",
    "model": "diffbot-small-xl-2508",
    "messages": [
        {
            "role": "user",
            "content": "What is a transformer?",
            "timestamp": "2025-11-26T10:00:00"
        },
        {
            "role": "assistant",
            "content": "A transformer is...",
            "papers_used": [
                {"id": "123", "title": "Attention Is All You Need"}
            ],
            "timestamp": "2025-11-26T10:00:05"
        }
    ]
}
```

## LLM Backend Configuration

### Supported Backends

The module is designed for LM Studio but works with any OpenAI-compatible API:

- **LM Studio** (default)
- OpenAI API
- LocalAI
- Ollama (with OpenAI compatibility)

### Authentication

```python
# With authentication token
chat = RAGManager(
    em,
    backend_url="https://api.example.com",
    model="gpt-4",
    auth_token="sk-..."
)
```

### Custom Endpoints

```python
# Different backend URL
chat = RAGManager(
    em,
    backend_url="http://localhost:8080",
    model="custom-model"
)
```

## Response Generation

### How RAG Works

1. **Retrieve**: Search for relevant papers using embeddings
2. **Augment**: Build context from paper abstracts
3. **Generate**: Send context + query to LLM
4. **Return**: Get AI-generated response with citations

### Context Building

The RAG system builds context from retrieved papers:

```text
Context includes:
- Paper titles
- Paper abstracts
- Paper years
- Relevance scores

Formatted for optimal LLM comprehension
```

### System Prompts

Default system prompt:

```text
You are a helpful research assistant specializing in NeurIPS papers.
Answer questions based on the provided paper abstracts.
Cite papers by title when referencing them.
```

Custom system prompt:

```python
chat.query(
    "Your question",
    system_prompt="You are an expert in computer vision..."
)
```

## Input Guardrails

`RAGManager` can classify each user message with a local
[Ollaya](https://ollaya.dev/) decision model before doing any retrieval or LLM
work. The guard asks two typed questions:

- a `choice` question separating conference-data requests (`A`), coding or
  general-purpose LLM requests (`B`), and unrelated input (`C`);
- a `noul` question asking whether the message tries to override the
  assistant's instructions.

A message is refused when the `B` (scope) probability or the jailbreak probability
exceeds its configured threshold. The refusal is returned as a normal chat
response with an empty paper list and `metadata.guard.blocked = true`; it is not
added to the conversation history.

The guard is optional and **fail-open**: if Ollaya is disabled, unreachable,
times out, or returns an unexpected payload, the query proceeds normally.
Configuration lives in `GUARD_ENABLED`, `GUARD_BACKEND_URL`, `GUARD_MODEL`,
`GUARD_TOPIC_THRESHOLD`, `GUARD_JAILBREAK_THRESHOLD`, and related settings. See
[Configuration](../configuration.md#chat-input-guard-ollaya) and
[Docker and Podman Setup](../docker.md#optional-chat-input-guard-ollaya).

## Error Handling

```python
try:
    response = chat.query("What is deep learning?")
except requests.RequestException:
    print("LLM backend connection failed")
except ValueError as e:
    print(f"Invalid response: {e}")
except Exception as e:
    print(f"Error: {e}")
```

## Performance Considerations

### Response Time

Factors affecting response time:

- Number of papers retrieved (`limit`)
- LLM model size and speed
- Token generation length (`CHAT_MAX_TOKENS`)
- Network latency to LLM backend

### Memory Usage

- Conversation history stored in memory
- Each message adds to context
- Use `reset_conversation()` for long sessions

### Optimization Tips

```python
from abstracts_explorer.rag import RAGQueryOptions

# Faster responses
chat.query("Your question", options=RAGQueryOptions(limit=3))

# More comprehensive but slower
chat.query("Your question", options=RAGQueryOptions(limit=10))

# Balance quality and speed
chat.query("Your question", options=RAGQueryOptions(limit=5))
```

## Best Practices

1. **Start specific** - Focused queries get better results
2. **Use filters** - Provide conference/year context to narrow results
3. **Manage history** - Reset conversation when changing topics
4. **Export important conversations** - Save valuable interactions
5. **Adjust parameters** - Tune limit and temperature for your needs
6. **Monitor backend** - Ensure LM Studio/LLM is running and responsive
7. **Handle errors** - Wrap calls in try-except for production use
