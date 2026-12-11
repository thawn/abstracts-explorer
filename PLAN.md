# Server Log Fixes — Implementation Plan

Status: **planned, not implemented**

Source: analysis of server logs from 2026-12-02 to 2026-12-11 (data/server.log). Four problems
were identified that need action, ordered below by impact.

All work follows TDD (failing test first), PEP 8 / 118-column lines /
Black, NumPy-style docstrings, and the existing `uv` workflow.

---

## Workstream 1 — Fix `get_paper_details(paper_id=...)`

**Goal:** stop the systematic `papers_found: 0` on `paper_id` lookups and the
immediate title retries that double tool calls and inflate context.

**Evidence:** dozens of `get_paper_details(keys=['conference', 'limit',
'paper_id', 'year'])` calls return `0`, followed seconds later by
`get_paper_details(keys=['conference', 'limit', 'title', 'year'])` calls that
succeed (e.g. 2026-12-02 20:50:37 → 20:50:39; 2026-12-03 08:20:30;
2026-12-09 13:42:00 → 13:42:02).

**Root cause:** the LLM only ever sees `Paper-N` labels
(`src/abstracts_explorer/mcp_tools.py:521-545`) and is instructed to use them
(`src/abstracts_explorer/rag/agent.py:254-258`), but `paper_id` only accepts a
real uid/original_id (`src/abstracts_explorer/mcp/tools/search.py:161-163`,
`src/abstracts_explorer/db/papers.py:784`). The model therefore passes
`Paper-N` (or a guess), which cannot match.

**Changes**

- `src/abstracts_explorer/rag/citations.py`
  - Add `PaperCitationRegistry.resolve_reference(reference: str) -> Optional[Dict[str, Any]]`.
  - Normalize case/whitespace, strip a leading `#`, match `paper[-_ ]?N` and
    bare integers to a stored paper by `citation_number`, then fall back to
    matching stored `uid`/`original_id`. Return a copy of the paper dict.
- `src/abstracts_explorer/rag/tools.py:405-461`
  - In `_tool_get_paper_details`, resolve `paper_id` through
    `ctx.deps.citations.resolve_reference(...)` before building kwargs; pass
    the resolved `uid` when found, otherwise pass the value through unchanged
    (preserves valid uid/original_id calls).
- `src/abstracts_explorer/mcp/tools/search.py:111-135`
  - Update the docstring: `paper_id` accepts a `Paper-N` citation label or a
    uid/original_id.
- `src/abstracts_explorer/rag/agent.py:234-261`
  - Add an instruction to pass the exact `Paper-N` label as `paper_id` and not
    re-search by title for a paper already returned.

**Tests**

- New `tests/test_citations.py`: parse `Paper-3`, `paper-3`, `#paper-3`, `3`;
  unknown label returns `None`; uid passthrough.
- `tests/test_rag.py`: `_tool_get_paper_details` resolves a label to uid;
  unknown id passes through; MCP is called once (no title retry).

**Decision:** accept `Paper-N` in `paper_id` (recommended, backwards
compatible) rather than exposing uids in the formatter.

---

## Workstream 2 — Token-limit failures in "summarize interesting papers"

**Goal:** make the multi-paper summary flow succeed, or fail gracefully with a
useful message.

**Evidence:** three `RAG streaming query failed: Model token limit (4000)
exceeded before any response was generated` errors on 2026-12-10 (03:33:12,
03:34:23, 03:40:08), all after `summarize_interesting_papers` reported 46
papers and the model fetched details for most of them.

**Root causes**

1. `summarize_interesting_papers` computes `abstract_snippet` per paper
   (`src/abstracts_explorer/interesting_papers/summary.py:47-50`) but
   `_format_summarize_interesting_papers_result` discards it
   (`src/abstracts_explorer/mcp_tools.py:667-679`). The model then fetches 46
   full `get_paper_details` blocks to recover abstracts, creating a huge prompt.
2. `CHAT_MAX_TOKENS=4000` (`src/abstracts_explorer/config.py:296`, `.env`) is
   exhausted by the final 46-paper summary; Pydantic AI raises
   `UnexpectedModelBehavior` and the raw message is surfaced to the user
   (`src/abstracts_explorer/rag/agent.py:645-647`).

**Changes**

- `src/abstracts_explorer/mcp_tools.py:612-680`
  - Include a one-line `abstract_snippet` for top-rated papers (e.g. top 10)
    so summaries do not require detail fan-out.
  - Cap the printed `Paper list` (e.g. 20) with a clear truncation note.
- `src/abstracts_explorer/rag/agent.py`
  - Prompt rule: "For summaries, use the summary output directly; fetch full
    details for at most ~5 papers unless the user asks."
  - Add a one-shot resilience path in `_query`/`_query_stream`: catch
    `UnexpectedModelBehavior` whose message contains `token limit`, retry once
    with compacted history and a "be concise" instruction; on a second failure
    emit a friendly error.
  - Add `_compact_message_history(...)` before
    `run_kwargs["message_history"]` (`agent.py:553-555`): keep recent turns,
    replace older `ToolReturnPart.content` with a short marker. Must preserve
    tool-call/return pairing and at least one `ModelRequest`
    (`src/abstracts_explorer/rag/conversation.py:21-34`).
- `src/abstracts_explorer/rag/errors.py` + `src/abstracts_explorer/rag/constants.py`
  - Add `RAGResponseTooLongError` and a user-facing message; map it in the
    streaming error branch.
- Configuration / deployment
  - Raise `CHAT_MAX_TOKENS` to `8000` in `.env`/`.env.docker`/compose and
    document in `docs/`.
  - Keep the built-in code default at 4000 unless decided otherwise.
  - Optional: reduce `MAX_SUMMARY_PAPERS`
    (`src/abstracts_explorer/interesting_papers/constants.py:8`) from 50 to
    ~20 for the LLM-facing formatter only.

**Tests**

- `tests/test_mcp_tools.py`: summarize formatter includes snippets and caps the
  list.
- `tests/test_rag.py`: token-limit error yields a friendly `error` event; retry
  path compacts history; normal long responses still work.
- `tests/test_rag.py`: history compaction preserves pairing and instructions.

**Decisions:** (a) raise `CHAT_MAX_TOKENS` to 8000 globally? (b) cap the summary
list at 20? Recommended: yes to both, subject to the model's context window.

---

## Workstream 3 — Guard timeout / fail-open

**Status: superseded.** Implemented in the Podman/Compose deployment instead:
Ollaya now has a `/v1/systemone` readiness check, Podman waits for it through
`abstracts-ollaya-ready.service`, and Compose uses `condition: service_healthy`.
No Python `warmup.py`/`guard.py`/`/ready` changes were made.

**Goal:** eliminate the startup race that produced
`Chat input guard unavailable; continuing without guard (fail-open): timed out`
(2026-12-02 12:24:24).

**Root cause:** `docker-compose.yml:108-109` starts the web service when Ollaya
is only `service_started`, not ready. The first request then exceeds
`GUARD_TIMEOUT=2.0` (`.env`) while Ollaya loads its model.

**Changes**

- `docker-compose.yml:108-109`
  - Change the `ollaya` dependency to `condition: service_healthy` (the
    healthcheck already exists at `docker-compose.yml:138-139`).
- `src/abstracts_explorer/web_ui/warmup.py:75-125`
  - Add `_warm_up_guard(config)` gated on `guard_enabled`: instantiate
    `InputGuard` and call a probe/warm-up with bounded retries (e.g. 3 with
    short backoff) and a longer warm-up timeout. Log INFO on success, WARNING
    on failure; never block startup fatally.
- `src/abstracts_explorer/rag/guard.py`
  - Add `probe()`/`warm_up()` (or reuse `check` with a warm-up timeout) and
    include the failure reason in the rate-limited warning.
- `src/abstracts_explorer/config.py`
  - Add `GUARD_WARMUP` (default true when the guard is enabled) and optional
    `GUARD_WARMUP_TIMEOUT`/retry settings; document alongside the existing
    guard variables.
- Health / readiness
  - Keep `/health` as liveness (DB only, `web_ui/app.py:381-400`).
  - Add `/ready` that includes guard status when enabled (503 if the guard is
    enabled but unreachable), or expose guard status as non-fatal info in
    `/health`. Recommended: a separate `/ready`.
- Optional: raise the `GUARD_TIMEOUT` default from 2.0 to 3.0. With warm-up,
  2.0 is likely sufficient.

**Tests**

- `tests/test_web_warmup.py`: guard warm-up called when enabled, skipped when
  disabled, failures swallowed.
- `tests/test_guard.py`: `probe`/`warm_up` success and timeout.
- `tests/test_web_ui.py`: `/ready` (or `/health` guard field) reflects
  availability without breaking liveness.

---

## Workstream 4 — Redundant parallel tool calls

**Goal:** reduce paraphrased duplicate searches and trend calls.

**Evidence:** near-duplicate searches in the same turn, e.g. 2026-12-02
20:53:14 (two GEOMAR queries), 2026-12-02 12:24:58 (six paraphrased
`get_topic_evolution` calls), 2026-12-03 16:26:17 (three similar ocean-climate
searches).

**Changes**

- `src/abstracts_explorer/rag/agent.py:234-261` base instructions:
  - "Plan tool calls before acting. Do not issue multiple searches with
    paraphrased or overlapping queries in the same turn; start with one focused
    search and refine only if results are insufficient or the user asks for
    more."
  - "For a paper already returned, use its `Paper-N` label with
    `get_paper_details`; do not search for it again."
- No dedup code change needed; `_run_rag_tool` already caches identical calls
  (`src/abstracts_explorer/rag/tools.py:127-147`). Paraphrased calls are
  addressed at the prompt level.

**Tests**

- Update `tests/test_rag.py::test_build_base_instructions_uses_markdown_citation_links`
  or add a new test asserting the new guidance is present.

---

## Verification

```bash
uv run black src/ tests/
uv run ruff check src/ tests/ --fix
uv run mypy src/ --ignore-missing-imports
uv run pytest tests/test_citations.py tests/test_rag.py tests/test_mcp_tools.py \
  tests/test_guard.py tests/test_web_warmup.py tests/test_web_ui.py
uv run pytest
```

No TypeScript changes are expected, so no `npm run build:js` unless the web
response schema changes.

## Suggested sequencing

1. Workstream 1 — isolated, biggest data-quality win.
2. Workstream 4 — tiny prompt change that amplifies 1 and 2.
3. Workstream 2 — largest; needs the token-budget decisions.
4. Workstream 3 — infra plus warm-up; independent.

## Open decisions

1. Token budget: raise `CHAT_MAX_TOKENS` to 8000 in deployment config and cap
   the LLM-facing summary list at 20?
2. Guard readiness: add a separate `/ready` (recommended) or extend `/health`
   with non-fatal guard status?
3. `paper_id`: accept `Paper-N` (recommended) or expose uids in the formatter
   instead?
4. Config defaults: change them in code (4000 → 8000, `GUARD_TIMEOUT` 2 → 3) or
   only override in `.env`/compose?
