# API Reference

Complete API documentation for Abstracts Explorer.

## Core Modules

- [Database Module](db.md) — paper storage and retrieval (SQLite/PostgreSQL)
- [Embeddings Module](embeddings.md) — vector embeddings and semantic search
- [Clustering Module](clustering.md) — clustering algorithms and visualization
- [RAG Module](rag.md) — Retrieval-Augmented Generation chat
- [Config Module](config.md) — configuration management

## Plugin & Registry

- [Plugin Module](plugin.md) — plugin framework for conference downloaders
- [Registry Module](registry.md) — OCI registry push/pull of data artifacts

## MCP Integration

- [MCP Module](mcp.md) — Model Context Protocol server for cluster analysis
- [MCP Tools Module](mcp_tools.md) — MCP tools integration for RAG chat

## Web API

- [Web API Reference](web_api.md) — HTTP endpoints, request/response schemas,
  and error envelope

## Utilities

- [Export Module](export.md) — paper export (ZIP, Markdown)
- [Keywords Module](keywords.md) — keyword extraction, aggregation, and
  generation
- [Paper Utilities](paper_utils.md) — paper formatting helpers
- [ORCID Module](orcid.md) — public ORCID record lookup and search-term
  suggestions
- [Database Models](db_models.md) — SQLAlchemy ORM models
- [Evaluation Module](evaluation.md) — automatic RAG evaluation

## Package Layout

Most implementation lives in focused sub-packages. The canonical import paths
are the packages themselves; there are no compatibility facades:

- `abstracts_explorer.db` — `DatabaseManager` mixins and query filters
- `abstracts_explorer.embeddings` — ChromaDB store, generation, queries,
  artifacts
- `abstracts_explorer.clustering` — BERTopic + UMAP, hierarchy tree and
  derived levels, labeling, cache
- `abstracts_explorer.plugin` — plugin framework, models, registry, HTTP,
  persistence
- `abstracts_explorer.mcp` — MCP server/resources/cache/tools/constants
- `abstracts_explorer.mcp_tools` — tool registry, normalization, and LLM
  formatting
- `abstracts_explorer.rag` — agent, tool wrappers, conversation, extraction
- `abstracts_explorer.evaluation` — prompts, formatting, generation, running
- `abstracts_explorer.interesting_papers` — loading, summary, recommendations,
  author suggestions
- `abstracts_explorer.orcid` — public ORCID record lookup and search-term
  suggestions
- `abstracts_explorer.export` — Markdown/ZIP export
- `abstracts_explorer.oci_registry` — OCI registry client
- `abstracts_explorer.plugin_registry` — plugin registry
- `abstracts_explorer.cli` — `main.py` dispatch, `parsers.py` wiring,
  per-command modules
- `abstracts_explorer.utils` — shared time/json/url/conference/presentation
  helpers

The SQL and request profilers live in `abstracts_explorer.profiling`. Web
request profiling is opt-in via `WEB_PROFILE=1`.

## Public API Surface

The public contract is the `__all__` of the top-level package and of the
`db`, `embeddings`, `clustering`, `plugin`, `mcp`, `rag`, `evaluation`, and
`export` packages. Every name in those lists is importable and no private
names are exported.

The top-level package exposes:

```python
from abstracts_explorer import (
    Config,
    get_config,
    DatabaseManager,
    EmbeddingsManager,
    ClusteringManager,
    ClusteringError,
    perform_clustering,
    RAGManager,
    RAGQueryOptions,
    RAGToolContext,
    PaperCitationRegistry,
    EvaluationManager,
    MetadataCache,
    check_consistency,
    ConsistencyReport,
    RegistryClient,
    RegistryError,
    EmbeddingModelMismatchError,
    DownloaderPlugin,
    HTTPDownloaderPlugin,
    LightweightPaper,
    PluginRegistry,
    register_plugin,
    get_plugin,
    list_plugins,
    list_plugin_names,
)
```

Key stability guarantees:

- **Canonical packages only.** The legacy facade modules
  `abstracts_explorer.database`, `abstracts_explorer.export_utils`, and
  `abstracts_explorer.mcp_server` are removed and raise
  `ModuleNotFoundError`.
- **No legacy class aliases.** `RAGChat` and `Evaluator` no longer exist; use
  `RAGManager` and `EvaluationManager`.
- **Typed options.** `DatabaseManager.search`, `keyword_search`, and
  `find_paper_ids_within_distance` take `SearchOptions`,
  `KeywordSearchOptions`, and `DistanceSearchOptions`; `RAGManager.query` and
  `query_stream` take `RAGQueryOptions`. `paper_priorities` is an option field,
  not a direct parameter.
- **Authoritative lookup.** `DatabaseManager.find_papers` is the single paper
  lookup method.
- **Lazy imports.** Importing `abstracts_explorer` does not eagerly import the
  clustering or embeddings packages, `abstracts_explorer.mcp` does not import
  individual tool modules until a tool symbol is accessed, and
  `abstracts_explorer.plugins` does not import built-in plugin
  implementations until needed.

`MetadataCache`, `check_consistency`/`ConsistencyReport`, and
`EmbeddingModelMismatchError` are the public entry points for the metadata
cache, consistency checks, and embedding-model conflict handling.
