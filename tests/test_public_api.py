"""Contract tests for the public Python API surface."""

from __future__ import annotations

import importlib
import inspect
import os
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
_SRC = ROOT / "src"


def _run_python(code: str) -> subprocess.CompletedProcess[str]:
    env = os.environ.copy()
    env["PYTHONPATH"] = str(_SRC) + os.pathsep + env.get("PYTHONPATH", "")
    return subprocess.run(
        [sys.executable, "-c", code],
        cwd=ROOT,
        env=env,
        capture_output=True,
        text=True,
        timeout=120,
    )


@pytest.mark.parametrize(
    "module_name",
    ["abstracts_explorer.database", "abstracts_explorer.export_utils", "abstracts_explorer.mcp_server"],
)
def test_legacy_facade_modules_are_removed(module_name):
    """Legacy facade modules must not be importable."""
    result = _run_python(f"import {module_name}")

    assert result.returncode != 0
    assert "ModuleNotFoundError" in result.stderr


def test_canonical_import_paths_work():
    """Canonical public modules expose the stabilized import surface."""
    from abstracts_explorer.db import DatabaseManager
    from abstracts_explorer.export import export_papers_to_zip
    from abstracts_explorer.mcp import get_conference_topics, run_mcp_server

    assert DatabaseManager.__name__ == "DatabaseManager"
    assert callable(export_papers_to_zip)
    assert callable(get_conference_topics)
    assert callable(run_mcp_server)


_PUBLIC_MODULES = [
    "abstracts_explorer",
    "abstracts_explorer.db",
    "abstracts_explorer.export",
    "abstracts_explorer.mcp",
    "abstracts_explorer.rag",
    "abstracts_explorer.evaluation",
    "abstracts_explorer.clustering",
    "abstracts_explorer.embeddings",
]


@pytest.mark.parametrize("module_name", _PUBLIC_MODULES)
def test_public_all_names_resolve_and_are_public(module_name):
    """Every public ``__all__`` entry resolves and private names stay private."""
    module = importlib.import_module(module_name)
    exported = getattr(module, "__all__", None)

    assert exported is not None, f"{module_name} must define __all__"
    assert all(not name.startswith("_") for name in exported), f"{module_name} exports private names: {exported}"
    for name in exported:
        assert getattr(module, name) is not None


def test_top_level_exports_include_stabilized_symbols():
    """The top-level package exports the agreed public API symbols."""
    import abstracts_explorer as package

    expected = {
        "EvaluationManager",
        "RAGManager",
        "RAGQueryOptions",
        "RAGToolContext",
        "PaperCitationRegistry",
        "MetadataCache",
        "check_consistency",
        "ConsistencyReport",
        "LightweightPaper",
        "HTTPDownloaderPlugin",
        "EmbeddingModelMismatchError",
    }

    assert expected <= set(package.__all__)
    for name in expected:
        assert getattr(package, name) is not None


def test_legacy_class_names_are_absent():
    """Renamed classes must not linger as public or module attributes."""
    import abstracts_explorer as package
    from abstracts_explorer import evaluation, rag

    assert not hasattr(package, "RAGChat")
    assert not hasattr(package, "Evaluator")
    assert not hasattr(rag, "RAGChat")
    assert not hasattr(evaluation, "Evaluator")


def test_database_signature_uses_typed_options():
    """Database search methods use typed options and no paper_priorities parameter."""
    from abstracts_explorer.db import (
        DatabaseManager,
        DistanceSearchOptions,
        KeywordSearchOptions,
        SearchOptions,
    )

    search_sig = inspect.signature(DatabaseManager.search)
    keyword_sig = inspect.signature(DatabaseManager.keyword_search)
    distance_sig = inspect.signature(DatabaseManager.find_paper_ids_within_distance)

    assert "options" in search_sig.parameters
    assert "options" in keyword_sig.parameters
    assert "options" in distance_sig.parameters
    assert "paper_priorities" not in search_sig.parameters
    assert "paper_priorities" not in keyword_sig.parameters
    assert "paper_priorities" not in distance_sig.parameters

    assert SearchOptions.__name__ == "SearchOptions"
    assert KeywordSearchOptions.__name__ == "KeywordSearchOptions"
    assert DistanceSearchOptions.__name__ == "DistanceSearchOptions"


def test_rag_query_signature_uses_options():
    """RAG query methods accept RAGQueryOptions without direct UI-only parameters."""
    from abstracts_explorer.rag import RAGManager, RAGQueryOptions

    for method in (RAGManager.query, RAGManager.query_stream):
        parameters = inspect.signature(method).parameters
        assert "options" in parameters
        assert "paper_priorities" not in parameters

    assert RAGQueryOptions.__name__ == "RAGQueryOptions"


def test_find_papers_is_authoritative_lookup():
    """DatabaseManager.find_papers remains the public paper lookup method."""
    from abstracts_explorer.db import DatabaseManager

    assert callable(DatabaseManager.find_papers)


def test_top_level_import_is_lazy():
    """Importing the package must not eagerly import heavy submodules."""
    result = _run_python(
        "import sys\n"
        "import abstracts_explorer\n"
        "assert 'abstracts_explorer.clustering' not in sys.modules, 'clustering imported eagerly'\n"
        "assert 'abstracts_explorer.embeddings' not in sys.modules, 'embeddings imported eagerly'\n"
    )

    assert result.returncode == 0, result.stderr


def test_mcp_tool_modules_load_lazily():
    """Importing the MCP package must not eagerly import individual tools."""
    result = _run_python(
        "import sys\n"
        "import abstracts_explorer.mcp\n"
        "loaded = [name for name in sys.modules if name.startswith('abstracts_explorer.mcp.tools.')]\n"
        "assert not loaded, f'tool modules imported eagerly: {loaded}'\n"
        "abstracts_explorer.mcp.get_conference_topics\n"
        "assert 'abstracts_explorer.mcp.tools.topics' in sys.modules\n"
    )

    assert result.returncode == 0, result.stderr


def test_plugin_modules_load_lazily():
    """Importing the plugin package must not eagerly import built-in plugins."""
    result = _run_python(
        "import sys\n"
        "import abstracts_explorer.plugins\n"
        "loaded = [name for name in sys.modules if name.startswith('abstracts_explorer.plugins.') "
        "and name.endswith('_downloader')]\n"
        "assert not loaded, f'plugins imported eagerly: {loaded}'\n"
    )

    assert result.returncode == 0, result.stderr
