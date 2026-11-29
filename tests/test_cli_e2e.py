"""End-to-end tests for the abstracts-explorer command-line interface."""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pytest

from abstracts_explorer.config import Config, get_config
from abstracts_explorer.plugin import LightweightPaper
from tests.conftest import get_env_test_path

ROOT = Path(__file__).resolve().parent.parent
_SRC = ROOT / "src"

_TOPICS = ("alpha", "beta", "gamma")


def _iter_leaf_commands(parser: argparse.ArgumentParser):
    """Yield ``(command_path, handler_name)`` for every leaf command parser."""
    handler = parser._defaults.get("_handler")
    if handler is not None:
        path = tuple(parser._defaults.get("_command_path") or ())
        yield path, handler
        return
    for action in parser._actions:
        if isinstance(action, argparse._SubParsersAction):
            for choice in action.choices.values():
                yield from _iter_leaf_commands(choice)


def _build_parser():
    from abstracts_explorer.cli.parsers import build_parser

    return build_parser(Config())[0]


_LEAF_COMMANDS = list(_iter_leaf_commands(_build_parser()))
_LEAF_COMMAND_IDS = [" ".join(path) for path, _ in _LEAF_COMMANDS]


@pytest.mark.integration
@pytest.mark.parametrize(("path", "handler"), _LEAF_COMMANDS, ids=_LEAF_COMMAND_IDS)
def test_leaf_command_help(path, handler, capsys):
    """Every leaf command exposes argparse ``--help`` output."""
    with pytest.raises(SystemExit) as excinfo:
        _build_parser().parse_args([*path, "--help"])

    assert excinfo.value.code == 0
    assert "usage:" in capsys.readouterr().out.lower()


@pytest.mark.integration
def test_cli_entrypoint_help_smoke():
    """The real ``python -m`` entrypoint resolves a leaf command's help."""
    env = os.environ.copy()
    env["PYTHONPATH"] = str(_SRC) + os.pathsep + env.get("PYTHONPATH", "")

    result = subprocess.run(
        [sys.executable, "-m", "abstracts_explorer.cli.main", "db", "status", "--help"],
        cwd=ROOT,
        env=env,
        capture_output=True,
        text=True,
        timeout=60,
    )

    assert result.returncode == 0, result.stderr
    assert "usage:" in result.stdout.lower()


class _FakeOpenAI:
    """Deterministic OpenAI-compatible client for the mocked pipeline."""

    def __init__(self, *args, **kwargs):
        self.models = SimpleNamespace(list=lambda: SimpleNamespace(data=[]))
        self.embeddings = SimpleNamespace(create=self._create_embeddings)
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create_chat))

    @staticmethod
    def _vector(text: str) -> list[float]:
        import hashlib

        lowered = text.lower()
        vector = [0.0] * 8
        for index, topic in enumerate(_TOPICS):
            if topic in lowered:
                vector[index] = 1.0
                vector[index + len(_TOPICS)] = 0.5
        if not any(vector[: len(_TOPICS)]):
            vector[6] = 1.0
        digest = int(hashlib.sha256(lowered.encode()).hexdigest(), 16)
        vector[7] = (digest % 1000) / 100_000.0
        return vector

    def _create_embeddings(self, *, model, input, **kwargs):
        texts = [input] if isinstance(input, str) else list(input)
        data = [SimpleNamespace(embedding=self._vector(text), index=index) for index, text in enumerate(texts)]
        return SimpleNamespace(data=data)

    def _create_chat(self, *, model, messages, **kwargs):
        return SimpleNamespace(
            choices=[
                SimpleNamespace(
                    message=SimpleNamespace(
                        content="Label: Research Topic\nDescription: Papers about this research topic."
                    )
                )
            ]
        )


class _FakePlugin:
    """Downloader plugin returning a deterministic synthetic conference."""

    plugin_name = "demo"
    plugin_description = "Demo plugin"
    supported_years = [2025]
    requires_manual_input = False

    def download(self, *, year, output_path, force_download=False, **kwargs):
        papers = []
        for topic in _TOPICS:
            for index in range(20):
                papers.append(
                    LightweightPaper(
                        original_id=f"{topic}-{index}",
                        title=f"{topic.title()} Research Paper {index}",
                        abstract=f"This paper studies {topic} methods and results.",
                        authors=[f"{topic.title()} Author"],
                        keywords=[topic, "research"],
                        session=f"{topic.title()} Session",
                        poster_position=f"{topic[0].upper()}{index}",
                        year=year,
                        conference="DemoConf",
                    )
                )
        Path(output_path).write_text(
            json.dumps([paper.model_dump(mode="json") for paper in papers]),
            encoding="utf-8",
        )
        return papers


@pytest.fixture
def mocked_pipeline_env(tmp_path, monkeypatch):
    """Configure an isolated database/embedding store for the mocked pipeline."""
    (tmp_path / "data").mkdir()
    monkeypatch.setenv("DATA_DIR", str(tmp_path / "data"))
    monkeypatch.setenv("PAPER_DB", str(tmp_path / "papers.db"))
    monkeypatch.setenv("EMBEDDING_DB", str(tmp_path / "chroma"))
    monkeypatch.setenv("COLLECTION_NAME", "cli_e2e")
    monkeypatch.setenv("EMBEDDING_MODEL", "test-embed")
    monkeypatch.setenv("CHAT_MODEL", "test-chat")
    monkeypatch.setenv("LLM_BACKEND_URL", "http://localhost:1234")
    monkeypatch.setenv("REQUESTS_PER_MINUTE", "0")
    monkeypatch.setenv("READ_ONLY", "0")

    env_test = get_env_test_path()
    try:
        config = get_config(reload=True, env_path=env_test)
        yield config, tmp_path
    finally:
        get_config(reload=True, env_path=env_test)


@pytest.mark.e2e
def test_mocked_full_pipeline(mocked_pipeline_env, capsys):
    """Run download -> embeddings -> clustering -> search through ``main()``."""
    config, tmp_path = mocked_pipeline_env

    with (
        patch("abstracts_explorer.cli.download.get_plugin", return_value=_FakePlugin()),
        patch("abstracts_explorer.embeddings.models.OpenAI", _FakeOpenAI),
        patch.object(
            sys,
            "argv",
            [
                "abstracts-explorer",
                "pipeline",
                "run",
                "-c",
                "demo",
                "--year",
                "2025",
                "--collection",
                config.collection_name,
                "--embedding-model",
                config.embedding_model,
                "--embedding-backend-url",
                config.llm_backend_url,
                "--requests-per-minute",
                "0",
            ],
        ),
    ):
        from abstracts_explorer.cli import main

        exit_code = main()

    captured = capsys.readouterr()
    assert exit_code == 0, captured.out + captured.err
    assert "Pipeline completed successfully" in captured.out

    from abstracts_explorer.db import DatabaseManager
    from abstracts_explorer.embeddings import EmbeddingsManager

    with DatabaseManager() as database:
        assert database.get_paper_count() == 60
        assert database.list_clustering_cache_entries()

    with EmbeddingsManager(
        backend_url=config.llm_backend_url,
        model_name=config.embedding_model,
        collection_name=config.collection_name,
    ) as embeddings:
        assert embeddings.get_collection_stats()["count"] == 60

    with (
        patch("abstracts_explorer.embeddings.models.OpenAI", _FakeOpenAI),
        patch.object(
            sys,
            "argv",
            [
                "abstracts-explorer",
                "papers",
                "search",
                "alpha research",
                "--collection",
                config.collection_name,
                "--embedding-model",
                config.embedding_model,
                "--embedding-backend-url",
                config.llm_backend_url,
                "--limit",
                "3",
            ],
        ),
    ):
        search_code = main()

    search_output = capsys.readouterr().out
    assert search_code == 0, search_output
    assert "Alpha Research Paper" in search_output
    assert (tmp_path / "papers.db").exists()
