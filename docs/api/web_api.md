# Web API Reference

The Flask application in `abstracts_explorer.web_ui.app` serves the browser UI
and a JSON HTTP API. This page documents every route, the accepted request
schema, the success response shape, and the shared error envelope.

Page routes (`/`, `/<conference>`) return HTML. Every `/api/*` route returns
JSON, except the chat stream (Server-Sent Events) and the export download
(ZIP). Error responses use a single envelope:

```json
{"error": "Human-readable message", "code": "stable_machine_code"}
```

`error` is always a string. `code` is a stable identifier from
`abstracts_explorer.web_ui.constants`; match on `code` rather than on message
text. An error response never uses a 2xx status.

## Error Envelope

| HTTP | `code` | Meaning |
| ---- | ------ | ------- |
| 400 | `bad_request` | Invalid or missing value |
| 400 | `invalid_json` | Body is not a JSON object |
| 400 | `missing_body` | A body is required but absent |
| 403 | `read_only` | Server runs in read-only mode |
| 404 | `not_found` | Requested resource does not exist |
| 405 | `method_not_allowed` | HTTP method not allowed for the route |
| 409 | `conflict` | Cached data is outdated or incomplete |
| 413 | `payload_too_large` | Body exceeds the configured limit |
| 415 | `unsupported_media_type` | Body is not `application/json` |
| 429 | `rate_limited` | Client request budget exhausted |
| 429 | `upstream_rate_limited` | The LLM backend is rate limiting |
| 500 | `internal_error` | Unexpected server failure |
| 502 | `upstream_error` | LLM/MCP backend failure |
| 502 | `tool_error` | MCP tool execution failed |
| 503 | `upstream_unavailable` | LLM backend unavailable |
| 504 | `upstream_timeout` | LLM backend timed out |

## Page Routes

### `GET /`

Render the main web UI. Returns HTML (`200`).

### `GET /<conference_name>`

Render the web UI with a conference pre-selected. The name is resolved
case-insensitively. Returns HTML with `200` when the conference has data and
`404` (with an error banner) when it does not. Database failures render the
page with `500`/`503`.

### `GET /health`

Container health probe. Returns `{"status": "healthy", "service":
"abstracts-explorer"}` with `200`, or `{"status": "unhealthy", "error":
"Service unavailable"}` with `503`.

## Metadata Endpoints

### `GET /api/stats`

Query parameters:

| Name | Type | Required | Notes |
| ---- | ---- | -------- | ----- |
| `year` | int | no | Filter by year |
| `conference` | str | no | Filter by conference |
| `locations` | repeatable str | no | Filter by presentation location(s) |

Success shape:

```json
{
  "total_papers": 0,
  "unique_papers": 0,
  "presentations": 0,
  "year": null,
  "conference": null,
  "locations": null
}
```

### `GET /api/embedding-model-check`

No parameters. Success shape:

```json
{
  "compatible": true,
  "stored_model": null,
  "current_model": "text-embedding-qwen3-embedding-4b",
  "warning": null
}
```

`compatible` is `false` and `warning` describes the mismatch when the stored
embedding model differs from the configured one.

### `GET /api/filters`

Returns session options for a conference/year/location combination.

Query parameters: `year` (int), `conference` (str), `locations`
(repeatable str). All optional.

Success shape:

```json
{"sessions": ["Poster Session 1", "Oral Session 2"]}
```

### `GET /api/available-filters`

No parameters. Success shape:

```json
{
  "conferences": ["NeurIPS"],
  "years": [2025, 2024],
  "conference_years": {"NeurIPS": [2025, 2024]},
  "conference_year_locations": {"NeurIPS": {"2025": ["Atlanta", "Paris"]}},
  "default_conference": "NeurIPS",
  "default_year": 2025,
  "default_conference_error": null,
  "default_distance_threshold": 1.2
}
```

`default_conference_error` is an object when the configured default is
unavailable and otherwise `null`.

### `GET /api/papers-per-year`

Query parameters: `conference` (str, optional).

Success shape:

```json
{"year_counts": {"2024": 1200, "2025": 1500}, "conference": "NeurIPS"}
```

## Paper Endpoints

### `POST /api/search`

Request body (`application/json`):

| Field | Type | Default | Notes |
| ----- | ---- | ------- | ----- |
| `query` | str | — | Required, non-blank; max 2000 chars |
| `use_embeddings` | bool | `false` | Semantic search |
| `limit` | int | `10` | Maximum papers |
| `sessions` | list[str] | `[]` | Session filter |
| `years` | list[int] | `[]` | Year filter |
| `conferences` | list[str] | `[]` | Conference filter |
| `locations` | list[str] | `[]` | Location filter |
| `distance_threshold` | float | `1.2` | Semantic distance radius |

Success shape:

```json
{
  "papers": [{"uid": "...", "title": "...", "authors": "..."}],
  "count": 1,
  "query": "graph neural networks",
  "use_embeddings": true,
  "related_topics": ["graph", "neural", "networks"]
}
```

Semantic searches (`use_embeddings: true`) are rate limited and may return
`429 rate_limited`.

### `GET /api/paper/<paper_uid>`

Path parameter `paper_uid` (str). Success shape: a single paper object with
metadata fields such as `uid`, `title`, `authors`, `abstract`, `year`,
`conference`, `session`, `poster_position`, and URLs. Returns `404 not_found`
when the UID does not exist.

### `POST /api/papers/batch`

Request body:

```json
{"paper_ids": ["uid-1", "uid-2"]}
```

`paper_ids` is a non-empty list of up to 1000 UIDs. Success shape:

```json
{"papers": [{"uid": "uid-1", "title": "..."}]}
```

Rate limited; may return `429 rate_limited`.

## Chat Endpoints

### `POST /api/chat`

Request body:

| Field | Type | Default | Notes |
| ----- | ---- | ------- | ----- |
| `message` | str | — | Required, non-blank; max 8000 chars |
| `n_papers` | int | config `MAX_CONTEXT_PAPERS` | Max context papers |
| `reset` | bool | `false` | Reset the conversation first |
| `sessions` | list[str] | `[]` | Session filter |
| `years` | list[int] | `[]` | Year filter |
| `conferences` | list[str] | `[]` | Conference filter |
| `paper_priorities` | object | `{}` | Interesting-paper ratings |

The response is a Server-Sent Events stream (`text/event-stream`). Events are
`start`, `tool`, `token`, `final`, and `error`; each carries a JSON `data`
payload. Errors inside the stream use `{"message": "..."}` instead of the JSON
error envelope. Establishing the stream is rate limited; may return
`429 rate_limited`.

### `POST /api/chat/reset`

No body. Success shape:

```json
{"success": true, "message": "Conversation reset"}
```

## Clustering Endpoints

### `GET /api/clusters` and `POST /api/clusters`

Read-only access to pre-computed clustering results. Both query parameters and
an optional JSON body are accepted; list values may be repeated query params.

| Field | Type | Default | Notes |
| ----- | ---- | ------- | ----- |
| `conferences` | list[str] | none | Conference filter |
| `years` | list[int] | none | Year filter |
| `locations` | list[str] | none | Location filter |
| `hierarchy_levels` | int | default level count | 1–100 |
| `hierarchy_level_scale` | str | `"linear"` | `linear` or `log` |

Success shape:

```json
{
  "points": [{"x": 0.1, "y": 0.2, "cluster": 0, "title": "..."}],
  "statistics": {"n_clusters": 12, "n_noise": 3, "total_papers": 100},
  "cluster_centers": {"0": [0.1, 0.2]},
  "cluster_labels": {"0": "Label"},
  "cluster_descriptions": {"0": "Description"},
  "cluster_keywords": {"0": ["keyword"]},
  "hierarchy": {"tree": [], "levels": []}
}
```

Returns `404 not_found` when no cache exists, `409 conflict` when the cached
payload is outdated or lacks precomputed centers, and `429 rate_limited`.

### `POST /api/clusters/search`

Find papers within a distance of a free-text query used as a cluster center.

Request body:

| Field | Type | Default | Notes |
| ----- | ---- | ------- | ----- |
| `query` | str | — | Required, non-blank |
| `distance` | float | `1.2` | Euclidean radius |
| `conference` | str | config default | Single conference |
| `year` | int | config default | Single year |
| `locations` | list[str] | none | Location filter |

Success shape:

```json
{
  "query": "uncertainty quantification",
  "distance": 1.2,
  "papers": [{"uid": "uid-1", "distance": 0.87}],
  "count": 1
}
```

Rate limited; may return `429 rate_limited`.

### `POST /api/topic-evolution`

Request body:

| Field | Type | Default | Notes |
| ----- | ---- | ------- | ----- |
| `topic_keywords` | str | — | Required, non-blank |
| `conferences` | list[str] | none | Conference filter |
| `distance_threshold` | float | `1.2` | Semantic distance radius |

Success shape:

```json
{
  "topic": "transformers",
  "conferences": ["NeurIPS"],
  "distance_threshold": 1.2,
  "total_papers": 120,
  "year_range": {"start": 2020, "end": 2025},
  "conference_data": {
    "NeurIPS": {
      "year_counts": {"2025": 30},
      "year_relative": {"2025": 2.1},
      "year_totals": {"2025": 1400},
      "papers_by_year": {
        "2025": {
          "count": 30,
          "relative_percent": 2.1,
          "total_for_year": 1400,
          "sample_papers": []
        }
      }
    }
  }
}
```

Backend failures return `502 tool_error` or `502 upstream_error`. Rate limited.

## Export & Donation Endpoints

### `POST /api/export/interesting-papers`

Request body:

| Field | Type | Default | Notes |
| ----- | ---- | ------- | ----- |
| `paper_ids` | list[str] | — | Required, non-empty, max 1000 |
| `priorities` | object | `{}` | UID → `{priority, searchTerm}` |
| `sort_order` | str | `search-rating-poster` | One of the three export orders |

Success response is a ZIP download (`application/zip`,
`Content-Disposition: attachment`). Returns `404 not_found` when no requested
papers exist. Rate limited.

### `POST /api/donate-data`

Request body:

```json
{"paper_priorities": {"uid-1": {"priority": 5, "searchTerm": "topic"}}}
```

Success shape:

```json
{
  "success": true,
  "message": "Successfully donated 1 paper(s). Thank you for contributing!",
  "count": 1
}
```

Validation failures return `400 bad_request`; read-only servers return
`403 read_only`. Rate limited.

### `POST /api/donate-chat`

Request body:

```json
{
  "rating": "up",
  "transcript": [{"role": "user", "text": "..."}]
}
```

`rating` must be `up` or `down`; `transcript` is a non-empty list of at most
200 messages / 20000 characters. Success shape:

```json
{"success": true, "message": "Thank you for your feedback!", "id": 42}
```

Validation failures return `400 bad_request`; read-only servers return
`403 read_only`. Rate limited.

## Related

- [Database Module](db.md)
- [MCP Module](mcp.md)
- [Web Interface guide](../web_ui.md)
