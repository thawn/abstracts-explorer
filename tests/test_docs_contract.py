"""Contract tests that keep the documentation in sync with the public API."""

from __future__ import annotations

import re
from pathlib import Path

import abstracts_explorer
from abstracts_explorer.mcp_tools import TOOL_SPECS

DOCS = Path(__file__).resolve().parent.parent / "docs"


def _markdown_files() -> list[Path]:
    """Return documentation sources, excluding the built HTML tree."""
    return [path for path in DOCS.rglob("*.md") if "_build" not in path.parts]


def _read(relative_path: str) -> str:
    return (DOCS / relative_path).read_text(encoding="utf-8")


def test_docs_do_not_recommend_removed_facade_modules():
    """Removed facade modules must not be shown as import targets."""
    pattern = re.compile(
        r"(?:from\s+abstracts_explorer\.(?:database|export_utils|mcp_server)\s+import"
        r"|import\s+abstracts_explorer\.(?:database|export_utils|mcp_server)\b)"
    )

    offenders = [
        str(path.relative_to(DOCS)) for path in _markdown_files() if pattern.search(path.read_text(encoding="utf-8"))
    ]
    assert not offenders, f"docs reference removed facade modules: {offenders}"


def test_docs_do_not_use_removed_class_names():
    """Removed class aliases must not be instantiated in examples."""
    pattern = re.compile(r"\b(?:RAGChat|Evaluator)\s*\(")

    offenders = [
        str(path.relative_to(DOCS)) for path in _markdown_files() if pattern.search(path.read_text(encoding="utf-8"))
    ]
    assert not offenders, f"docs use removed class names: {offenders}"


def test_top_level_public_surface_is_documented():
    """Every top-level public export is listed on the public API surface page."""
    modules_doc = _read("api/modules.md")
    missing = [name for name in abstracts_explorer.__all__ if not re.search(rf"\b{re.escape(name)}\b", modules_doc)]

    assert not missing, f"public API surface page is missing exports: {missing}"


def test_mcp_tool_list_is_documented_everywhere():
    """The canonical MCP tool list is consistent across the user-facing docs."""
    pages = ["mcp_server.md", "api/rag.md", "web_ui.md"]
    expected = set(TOOL_SPECS)

    for page in pages:
        text = _read(page)
        missing = sorted(name for name in expected if not re.search(rf"\b{re.escape(name)}\b", text))
        assert not missing, f"{page} is missing MCP tools: {missing}"


def test_typed_option_classes_are_documented():
    """The stabilized typed option classes appear in the API reference."""
    db_doc = _read("api/db.md")
    rag_doc = _read("api/rag.md")

    for name in ("SearchOptions", "KeywordSearchOptions", "DistanceSearchOptions"):
        assert re.search(rf"\b{name}\b", db_doc), f"api/db.md must document {name}"
    assert re.search(r"\bRAGQueryOptions\b", rag_doc), "api/rag.md must document RAGQueryOptions"


def test_mcp_normalization_and_error_contracts_are_documented():
    """The MCP alias and error-envelope contracts are described."""
    mcp_tools_doc = _read("api/mcp_tools.md")

    for needle in ("Argument normalization", "Accepted aliases", "Error envelope", "ToolError"):
        assert needle in mcp_tools_doc, f"api/mcp_tools.md must document: {needle}"
