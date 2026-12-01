# Web Interface

Abstracts Explorer includes a browser-based interface for searching, chatting, rating,
and visualizing conference abstracts.

A live demo is available at [abstracts.hzdr.de](https://abstracts.hzdr.de).

![Web UI overview](images/screenshot.png)

The interface has four tabs. A **header bar** at the top lets you switch conference
and year; the selected filters apply to every tab. Click the **Help** button in the
header to open this documentation page.

> **Prerequisites:** You need to have downloaded papers first
> (`abstracts-explorer data download`) and, for semantic search and AI Chat, created
> embeddings (`abstracts-explorer embeddings create`).

## Search Abstracts

![Search tab](images/web-ui-search.png)

The default tab. Type a query and press **Search** to find matching papers.

**How to search:**

- **Keyword or semantic search** — type any topic or phrase (e.g.
  `"uncertainty quantification"`) and press **Search**. Results are ranked by
  AI-powered similarity when embeddings are available.
- **Field search** — narrow results to a specific field using
  `field:"value"` syntax, e.g. `authors:"Jane Smith"` or `title:"transformer"`.
  Field searches work without an embedding model.
- **Advanced Search** — click the **sliders button** (⚙ icon with sliders) next to
  the search bar to open a form where you can fill in topic, authors, title,
  keywords, abstract, and award fields separately.
- **Settings** — click the gear button to choose how many results to show
  (10 / 25 / 50 / 100) and to filter by session or track.
- **Conference / Year filter** — use the header dropdowns to restrict results
  to a specific conference and year.
- **Location filter** — for conference years with multiple physical sites
  (for example NeurIPS 2025 San Diego / Mexico City or NeurIPS 2026 Sydney /
  Paris / Atlanta) a **Location** dropdown appears next to the year. Choose a
  site to restrict search, chat, statistics, and clustering to that location.
  The selection is kept in the URL (`?location=Paris`) and browser storage.
  Papers presented at multiple sites are shown once with a location badge.

**Rating papers:** Click the stars on any paper card to rate it (1–5 stars).
Rated papers are automatically saved to the *Interesting Papers* tab.

## AI Chat

![AI Chat tab](images/web-ui-chat.png)

An AI assistant that answers questions about the loaded abstracts using
Retrieval-Augmented Generation (RAG).

**How to use it:**

1. Type a question in the input box at the bottom and press Enter or click the
   send button.
2. The assistant retrieves relevant abstracts, uses them as context, and
   generates an answer.
3. The **Relevant Papers** panel on the right (or the *View Papers* button on
   mobile) shows which abstracts were used.
4. Ask follow-up questions — the assistant remembers the conversation.
5. Click **Reset** to start a fresh conversation.

Citation links such as `[Paper-3]` keep the same number for the whole
conversation, even when the assistant runs several searches in the background.
The Relevant Papers panel accumulates papers from all searches until you reset
the conversation.

Chat histories are kept in server memory, are not persisted, and expire after
24 hours of inactivity by default (`CHAT_HISTORY_TTL`).

**Settings** (gear icon): choose how many abstracts to include as context
(3–50) and filter by session/track.

**Specialized tools:** The assistant can automatically call built-in analysis
tools when you ask certain questions — you do not need to do anything special:

| Tool | What it does | Example prompt |
| ------ | ------------- | ---------------- |
| `analyze_topic_relevance` | Scores how prominent a topic is across conferences | *"How important is uncertainty quantification?"* |
| `get_topic_evolution` | Tracks year-over-year changes in a topic | *"How has research on diffusion models evolved?"* |
| `search_papers` | Finds the most relevant papers for a topic | *"Show me top papers on RLHF at NeurIPS"* |
| `get_paper_details` | Returns full metadata for a specific paper | *"Who are the authors of 'PICProp'?"* |
| `get_conference_topics` | Lists the main research clusters at a conference | *"What are the main topics at ICLR 2025?"* |
| `get_cluster_visualization` | Describes the 2-D cluster layout | *"Describe the cluster layout for NeurIPS 2024"* |
| `summarize_interesting_papers` | Summarizes the papers you starred | *"Summarize my interesting papers."* |
| `recommend_related_papers` | Suggests related papers from your starred papers | *"Recommend papers based on my interesting papers."* |
| `suggest_authors_to_meet` | Suggests authors to meet from your starred papers | *"Who should I meet at this conference?"* |
| `suggest_search_terms_from_orcid` | Suggests search terms from a public ORCID record | *"Find papers that are interesting to me based on my ORCID record 0000-0002-2315-9247."* |

See [Chat Example](chat_example.md) for a full worked example conversation and
the [MCP Server guide](mcp_server.md) for the canonical tool list and
parameters.

## Interesting Papers

![Interesting Papers tab](images/web-ui-interesting.png)

A personal reading list of papers you have starred.

**How it works:**

- Rate a paper with stars (in the Search tab) and it appears here automatically.
- Papers are grouped by session/track using sub-tabs.
- Use the **Sort by** dropdown to reorder by search term, rating, or poster number.

**Export and share:**

- **Export as Zip** — download a ZIP archive containing one Markdown file per
  paper with title, authors, abstract, and your notes.
- **Save JSON** — save your full list (including ratings) as a JSON file.
- **Load JSON** — import a previously saved JSON to restore your list on
  another device or browser.
- **Donate Data** — optionally share your anonymized ratings to help improve
  the service.

**Local storage and JSON format:**

Ratings are stored in the browser under the `localStorage` key
`paperPriorities`. The value is an object keyed by paper UID:

```json
{
  "paper-uid": {
    "priority": 5,
    "searchTerm": "transformers"
  }
}
```

`priority` is an integer from 1 to 5 and `searchTerm` is always a string
(`"Unknown"` when no search term was active). Removing a rating deletes its
entry.

The **Save JSON** file wraps that mapping in a versioned envelope:

```json
{
  "version": "1.0",
  "exportDate": "2026-01-01T12:00:00.000Z",
  "sortOrder": "search-rating-poster",
  "paperPriorities": {
    "paper-uid": { "priority": 5, "searchTerm": "transformers" }
  },
  "paperCount": 1
}
```

API requests use the snake_case field name `paper_priorities`; the
`paperPriorities` spelling is only used for browser storage and the JSON file.

## Conference Statistics

![Conference Statistics tab](images/web-ui-statistics.png)

An overview of the loaded conference data and an interactive visualization of
paper topics.

### Papers Per Year

A bar chart showing how many papers are in the database for each year of the
selected conference. Useful for a quick overview of the dataset.

### Custom Topic Search

Enter any topic (e.g. `"graph neural networks"`) and click **Search** to find
all papers within a specified embedding-space distance of that topic. The
results appear highlighted on the cluster plot and a **Topic Evolution** chart
shows how that topic's paper count changed year over year.

> **Requires embeddings** — this feature only works after running
> `abstracts-explorer embeddings create`.

### Embedding Clusters

An interactive 2-D scatter plot where each dot is a paper, colored by
automatically identified topic cluster.

- **Hover** over a dot to see the paper title.
- **Click** a dot to view full paper details below the plot.
- **Hierarchy level slider** — switch between BERTopic hierarchy levels. Every
  paper dot keeps its hover card; only the cluster colors and star centers
  change. Star positions use the per-axis median of their member papers, so
  outliers do not pull a cluster marker away from the main cluster mass. The
  view starts at the coarsest level (fewest clusters). Zooming into
  the plot automatically moves to finer levels, and zooming back out returns to
  the coarser overview; panning alone never changes the level.
- **Click** a cluster name in the legend to highlight that cluster.
- **Click** a cluster star to isolate that cluster and hide all others; click the
  star again to show every cluster.
- **Export Data** — download the raw clustering JSON for further analysis.

> **Requires pre-generated clusters** — run
> `abstracts-explorer clustering cache populate` before using this view.

## Starting the Web UI

### Quick Start

**1. Start the server:**

```bash
abstracts-explorer serve web
```

**2. Open your browser** at <http://127.0.0.1:5001>.

> **macOS note:** Port 5000 is often occupied by AirPlay Receiver
> (ControlCenter), which answers with HTTP 403 Forbidden. The web UI therefore
> defaults to port 5001. If a different port is already in use, choose another
> with `--port` or disable AirPlay Receiver in
> System Settings > General > AirDrop & Handoff.

### Command-line options

```bash
abstracts-explorer serve web [OPTIONS]
```

| Option | Description |
| -------- | ------------- |
| `--host TEXT` | Bind address (default: `127.0.0.1`) |
| `--port INTEGER` | Port number (default: `5001`) |
| `--dev` | Use Flask development server instead of Waitress |
| `--read-only` | Disable database/embedding writes; write APIs return HTTP 403 |
| `-v` / `-vv` | Increase log verbosity |

Set `READ_ONLY=true` (or pass `--read-only`) to run multiple read-only web
instances against the same data. See
[Read-Only Mode](configuration.md#read-only-mode) for details.

#### Features unavailable in read-only mode

These web UI features require database writes and are hidden when the server
runs in read-only mode:

| Feature | Behavior in read-only mode |
| --------- | ---------------------------- |
| **Donate Data** (Interesting Papers) | Button is not shown. |
| **Donation prompt before ZIP export** | Prompt is skipped; export works normally. |
| **Chat feedback (thumbs up/down)** | Feedback buttons are not shown on assistant messages. |

Direct calls to the write APIs `/api/donate-data` and `/api/donate-chat` return
HTTP `403`. Everything else remains available: search and filters, chat and MCP
tools, clustering views, statistics, locally stored Interesting Papers ratings,
Save/Load JSON, and ZIP export. Ratings stay in the browser's `localStorage`
and are never uploaded in read-only mode.

### Monitoring data collection

When `MONITORING_COLLECTION_ENABLED=true`, the chat window asks for consent the
first time it opens (stored in `localStorage`). After consent, completed turns
are stored with PII-redacted text, the Ollaya guard classification, and thumbs
up/down ratings. The shield button in the chat header opens privacy settings to
stop sharing and delete captured conversations. See the
[monitoring dataset guide](monitoring.md) for the GDPR checklist.

In read-only mode, collection is disabled and the consent endpoints report it
as unavailable.

### Docker / Podman

See the [Docker Guide](docker.md) for running the docker container.
