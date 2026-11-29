"""Tests for the autouse configuration environment isolation fixtures."""

import os
from pathlib import Path

import pytest

from abstracts_explorer.config import get_config
from abstracts_explorer.db import DatabaseManager
from abstracts_explorer.plugin import LightweightPaper
from tests.conftest import set_test_db

pytestmark = pytest.mark.xdist_group("conftest_env_isolation")


@pytest.fixture(scope="module")
def leak_db_path(tmp_path_factory) -> Path:
    """
    Provide a stable database path that persists across the two tests.

    Parameters
    ----------
    tmp_path_factory : pytest.TempPathFactory
        Pytest temporary path factory.

    Returns
    -------
    Path
        Path to a temporary SQLite database.
    """
    return tmp_path_factory.mktemp("env_isolation") / "leak.db"


def test_a_set_test_db_leaks_during_test(leak_db_path: Path) -> None:
    """set_test_db points the configuration at the temporary database."""
    set_test_db(leak_db_path)

    with DatabaseManager() as db:
        db.create_tables()
        db.add_papers(
            [
                LightweightPaper(
                    title="Paper One",
                    authors=["Author A"],
                    abstract="Abstract",
                    session="Session 1",
                    poster_position="A1",
                    year=2024,
                    conference="neurips",
                )
            ]
        )

    assert os.environ["PAPER_DB"] == str(leak_db_path)
    assert str(leak_db_path) in get_config().database_url


def test_b_env_is_restored_between_tests(leak_db_path: Path) -> None:
    """The autouse fixture restores the baseline config and database between tests."""
    assert os.environ.get("PAPER_DB") != str(leak_db_path)
    assert str(leak_db_path) not in get_config().database_url

    with DatabaseManager() as db:
        db.create_tables()
        assert db.resolve_conference_name("neurips") == "NeurIPS"
