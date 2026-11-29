"""
Shared test helper utilities.

This module contains common utility functions used across multiple test files
to reduce code duplication and ensure consistency.
"""

import copy
import functools
import ipaddress
import json
import socket
import threading
from collections.abc import Iterator
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

import pytest

import httpx2
import openai
from sqlalchemy import text

from abstracts_explorer.config import get_config
from abstracts_explorer.embeddings import EmbeddingsManager
from abstracts_explorer.db import DatabaseManager
from abstracts_explorer.utils.http_utils import is_llm_connection_error, is_llm_timeout

from tests.conftest import get_env_test_path


def parse_sse_payloads(text: str) -> list[tuple[str, Any]]:
    """Parse an SSE response body into (event, parsed data) pairs."""
    events: list[tuple[str, Any]] = []
    event_name = "message"
    data_lines: list[str] = []
    for line in text.replace("\r\n", "\n").split("\n"):
        if line == "":
            if data_lines:
                try:
                    payload = json.loads("\n".join(data_lines))
                except ValueError:
                    payload = "\n".join(data_lines)
                events.append((event_name, payload))
            event_name = "message"
            data_lines = []
            continue
        if line.startswith("event:"):
            event_name = line[6:].strip()
        elif line.startswith("data:"):
            data_lines.append(line[5:].lstrip())
    if data_lines:
        try:
            payload = json.loads("\n".join(data_lines))
        except ValueError:
            payload = "\n".join(data_lines)
        events.append((event_name, payload))
    return events


def sse_final_payload(text: str) -> dict[str, Any]:
    """Return the final event payload from an SSE response body."""
    events = parse_sse_payloads(text)
    for event_name, payload in reversed(events):
        if event_name == "final":
            assert isinstance(payload, dict)
            return payload
    raise AssertionError(f"No final SSE event in response: {events!r}")


# Cache for LM Studio availability check to avoid multiple API calls during test collection
_lm_studio_available_cache = None


def raw_query(db_manager: DatabaseManager, sql: str, parameters: tuple = ()) -> list[dict[str, Any]]:
    """
    Execute a raw SQL query against the database (test escape hatch).

    Test assertions sometimes need to inspect raw table contents instead of
    going through the ``DatabaseManager`` API.  This helper keeps that
    capability in the test suite only.

    Parameters
    ----------
    db_manager : DatabaseManager
        Manager providing the session to execute against.
    sql : str
        SQL query to execute (use ``?`` placeholders or named parameters).
    parameters : tuple, optional
        Query parameters for ``?`` placeholders.

    Returns
    -------
    list of dict
        Query results as list of dictionaries.
    """
    converted_sql = sql
    for i in range(sql.count("?")):
        converted_sql = converted_sql.replace("?", f":param{i}", 1)
    param_dict = {f"param{i}": parameters[i] for i in range(len(parameters))}
    result = db_manager.session.execute(text(converted_sql), param_dict)
    return [dict(row._mapping) for row in result]


class FakeTime:
    """
    Controllable clock for tests that avoids real sleeps.

    Parameters
    ----------
    start : float, optional
        Initial virtual time in seconds, by default 1000.0.

    Attributes
    ----------
    current : float
        Current virtual time in seconds.
    sleeps : list of float
        Recorded sleep durations.
    """

    def __init__(self, start: float = 1000.0) -> None:
        self.current = start
        self.sleeps: list[float] = []
        self._lock = threading.Lock()

    def monotonic(self) -> float:
        """Return the current virtual time."""
        return self.current

    def sleep(self, seconds: float) -> None:
        """Record a sleep and advance the virtual clock."""
        with self._lock:
            self.sleeps.append(seconds)
            self.current += max(seconds, 1e-6)


def install_fake_sleep(
    monkeypatch: pytest.MonkeyPatch,
    target: str = "abstracts_explorer.plugin.base.time.sleep",
) -> FakeTime:
    """
    Replace a ``time.sleep`` reference with a virtual clock.

    Parameters
    ----------
    monkeypatch : pytest.MonkeyPatch
        Pytest monkeypatch fixture used to install and restore the fake sleep.
    target : str, optional
        Dotted path to the ``time.sleep`` attribute to patch, by default
        ``"abstracts_explorer.plugin.base.time.sleep"``.

    Returns
    -------
    FakeTime
        Virtual clock recording the sleep durations that were requested.
    """
    clock = FakeTime()
    monkeypatch.setattr(target, clock.sleep)
    return clock


def reset_lm_studio_availability_cache():
    """Reset the cached result of LM Studio availability check."""
    global _lm_studio_available_cache
    _lm_studio_available_cache = None


ORCID_FIXTURE_ID = "0000-0002-2315-9247"
ORCID_FIXTURES_DIR = Path(__file__).parent / "fixtures" / "orcid"


def get_orcid_fixture_path(orcid_id: str = ORCID_FIXTURE_ID) -> Path:
    """
    Return the directory containing recorded ORCID fixtures for *orcid_id*.

    Parameters
    ----------
    orcid_id : str, optional
        Normalized ORCID iD (default: the shared test record).

    Returns
    -------
    Path
        Directory containing ``works.json``, ``keywords.json``, ``person.json``,
        and ``suggested_terms.json``.
    """
    return ORCID_FIXTURES_DIR / orcid_id


def load_orcid_fixture(name: str, orcid_id: str = ORCID_FIXTURE_ID) -> dict[str, Any]:
    """
    Load one recorded ORCID fixture payload.

    Parameters
    ----------
    name : str
        Fixture base name without ``.json`` (``works``, ``keywords``,
        ``person``, or ``suggested_terms``).
    orcid_id : str, optional
        Normalized ORCID iD (default: the shared test record).

    Returns
    -------
    dict
        Parsed JSON payload.
    """
    path = get_orcid_fixture_path(orcid_id) / f"{name}.json"
    return json.loads(path.read_text(encoding="utf-8"))


def load_orcid_fixture_payloads(orcid_id: str = ORCID_FIXTURE_ID) -> dict[str, dict[str, Any]]:
    """
    Load the recorded ORCID API payloads used by ``_get_json``.

    Parameters
    ----------
    orcid_id : str, optional
        Normalized ORCID iD (default: the shared test record).

    Returns
    -------
    dict
        Mapping of endpoint name (``works``, ``keywords``, ``person``) to its
        recorded JSON payload.
    """
    return {name: load_orcid_fixture(name, orcid_id) for name in ("works", "keywords", "person")}


def patch_orcid_get_json(monkeypatch: pytest.MonkeyPatch, orcid_id: str = ORCID_FIXTURE_ID) -> None:
    """
    Patch the ORCID client to read recorded payloads instead of the live API.

    Parameters
    ----------
    monkeypatch : pytest.MonkeyPatch
        Pytest monkeypatch fixture used to replace ``_get_json``.
    orcid_id : str, optional
        Normalized ORCID iD (default: the shared test record).
    """
    import abstracts_explorer.orcid as orcid_module

    payloads = load_orcid_fixture_payloads(orcid_id)

    def _fake_get_json(url: str, *, timeout: float) -> dict[str, Any]:
        for endpoint, payload in payloads.items():
            if url.rstrip("/").endswith(f"/{endpoint}"):
                return copy.deepcopy(payload)
        raise AssertionError(f"Unexpected ORCID fixture URL: {url}")

    monkeypatch.setattr(orcid_module, "_get_json", _fake_get_json)


def patch_orcid_chat_terms(monkeypatch: pytest.MonkeyPatch, orcid_id: str = ORCID_FIXTURE_ID) -> None:
    """
    Patch ORCID term generation to return the recorded LLM output.

    This affects only the ORCID module; RAG chat continues to use the real
    configured chat model.

    Parameters
    ----------
    monkeypatch : pytest.MonkeyPatch
        Pytest monkeypatch fixture used to replace ``chat_completion_text``.
    orcid_id : str, optional
        Normalized ORCID iD (default: the shared test record).
    """
    import abstracts_explorer.orcid as orcid_module

    raw = json.dumps(load_orcid_fixture("suggested_terms", orcid_id))
    monkeypatch.setattr(orcid_module, "chat_completion_text", lambda **kwargs: raw)


def build_orcid_fixture_record(orcid_id: str = ORCID_FIXTURE_ID) -> dict[str, Any]:
    """
    Build a parsed ORCID record from the recorded fixture payloads.

    Parameters
    ----------
    orcid_id : str, optional
        Normalized ORCID iD (default: the shared test record).

    Returns
    -------
    dict
        Parsed record in the shape returned by ``fetch_orcid_record``.
    """
    from abstracts_explorer.orcid import _parse_keywords, _parse_name, _parse_works

    payloads = load_orcid_fixture_payloads(orcid_id)
    return {
        "orcid": orcid_id,
        "name": _parse_name(payloads["person"]),
        "works": _parse_works(payloads["works"]),
        "keywords": _parse_keywords(payloads["keywords"]),
    }


def install_orcid_fixture_cache(
    orcid_id: str = ORCID_FIXTURE_ID,
    *,
    max_terms: int = 15,
    min_year: int | None = None,
    max_works: int = 100,
) -> tuple[dict[str, Any], list[dict[str, str]]]:
    """
    Prepopulate the process-global ORCID cache with recorded fixture data.

    The record is stored under the same key that ``fetch_orcid_record`` uses,
    and the recorded LLM terms are stored under the key that
    ``suggest_search_terms_from_orcid`` uses.  This keeps local tests offline.

    Parameters
    ----------
    orcid_id : str, optional
        Normalized ORCID iD (default: the shared test record).
    max_terms : int, optional
        Term limit for the cached recommendation (default: 15).
    min_year : int, optional
        Minimum publication year for the cached recommendation.
    max_works : int, optional
        Work limit for the cached recommendation (default: 100).

    Returns
    -------
    tuple of (dict, list of dict)
        Cached record and validated term records.
    """
    import abstracts_explorer.orcid as orcid_module

    record = build_orcid_fixture_record(orcid_id)
    terms: list[dict[str, str]] = []
    for item in load_orcid_fixture("suggested_terms", orcid_id).get("search_terms") or []:
        term = " ".join(str(item.get("term") or "").split()).strip("\"' ")
        if not term:
            continue
        reason = " ".join(str(item.get("reason") or "").split())
        terms.append({"term": term, "reason": reason, "source": "llm"})
        if len(terms) >= max_terms:
            break

    ttl = get_config().metadata_cache_ttl
    orcid_module._ORCID_CACHE.set(f"orcid:{orcid_id}", record, ttl)
    terms_key = f"orcid-terms:{orcid_id}:{max_terms}:{min_year}:{max_works}"
    orcid_module._ORCID_CACHE.set(terms_key, terms, ttl)
    return record, terms


def mock_plugin_current_year_probe(monkeypatch: pytest.MonkeyPatch) -> None:
    """
    Disable live current-year availability probes for all plugin classes.

    Plugin ``supported_years`` properties probe the conference website for the
    current year. Unit tests should not perform those requests, so this helper
    patches the probe on the base class and on plugins that override it.

    Parameters
    ----------
    monkeypatch : pytest.MonkeyPatch
        Pytest monkeypatch fixture used to replace the probe methods.
    """
    from abstracts_explorer.plugin import DownloaderPlugin
    from abstracts_explorer.plugins.aaai_downloader import AAAIDownloaderPlugin
    from abstracts_explorer.plugins.igarss_downloader import IGARSSDownloaderPlugin

    for plugin_class in (DownloaderPlugin, AAAIDownloaderPlugin, IGARSSDownloaderPlugin):
        monkeypatch.setattr(plugin_class, "_check_current_year_available", lambda self, year: True)


def create_test_db_with_paper(db_path, paper_data):
    """
    Create a test database with a single paper.

    Parameters
    ----------
    db_path : Path or str
        Path where the database should be created
    paper_data : dict
        Dictionary containing paper data with keys: uid, title, abstract, authors,
        session, poster_position, keywords, year, conference

    Returns
    -------
    DatabaseManager
        Connected database manager instance. Caller is responsible for closing it.

    Notes
    -----
    This helper reduces duplication in integration tests that need to manually
    create databases with specific paper data. Default values are provided for
    optional fields if not specified.

    This function temporarily sets the PAPER_DB environment variable to configure
    the DatabaseManager with the specified path.

    Examples
    --------
    >>> db = create_test_db_with_paper(
    ...     tmp_path / "test.db",
    ...     {
    ...         "uid": "1",
    ...         "title": "Test Paper",
    ...         "abstract": "Test abstract",
    ...         "authors": "Test Author",
    ...         "session": "Test Session",
    ...         "keywords": "test",
    ...         "year": 2025,
    ...         "conference": "NeurIPS"
    ...     }
    ... )
    >>> # Use db...
    >>> db.close()
    """
    from abstracts_explorer.plugin import LightweightPaper
    from tests.conftest import set_test_db

    # Set environment variable and reload config
    set_test_db(db_path)

    db = DatabaseManager()
    db.create_tables()

    # Create LightweightPaper from paper_data
    # Convert authors if needed
    authors = paper_data.get("authors", [])
    if isinstance(authors, str):
        authors = [authors]

    paper = LightweightPaper(
        original_id=paper_data.get("uid"),
        title=paper_data["title"],
        abstract=paper_data.get("abstract", ""),
        authors=authors,
        session=paper_data.get("session", "Session"),
        poster_position=paper_data.get("poster_position", ""),
        keywords=paper_data.get("keywords", "").split(", ") if paper_data.get("keywords") else None,
        year=paper_data.get("year", 2025),
        conference=paper_data.get("conference", "TestConf"),
    )

    db.add_paper(paper)

    return db


def check_lm_studio_available():
    """
    Check if OpenAI-compatible API is available with the configured models.

    Returns
    -------
    bool
        True if the API is available with required models, False otherwise.

    Notes
    -----
    This function checks:
    1. If the API server is running
    2. If any models are loaded
    3. If an embedding generation request works with the configured model

    Used to skip tests that require a running OpenAI-compatible API backend
    (such as LM Studio or blablador).

    The result is cached to avoid multiple API calls during test collection.
    """
    global _lm_studio_available_cache

    # Return cached result if available
    if _lm_studio_available_cache is not None:
        return _lm_studio_available_cache

    try:
        config = get_config(reload=True, env_path=get_env_test_path())
        em = EmbeddingsManager(
            backend_url=config.llm_backend_url,
            auth_token=config.llm_backend_auth_token,
            model_name=config.embedding_model,
        )

        try:
            # Connect and perform a lightweight liveness check via the embeddings API
            if not em.test_api_connection():
                _lm_studio_available_cache = False
                return False

            _lm_studio_available_cache = True
            return True
        finally:
            em.close()

    except (httpx2.HTTPError, openai.OpenAIError, OSError, ConnectionError):
        # Catch network and API errors: the openai client uses httpx2
        # internally, so network errors surface as httpx2/openai exceptions
        # rather than requests exceptions.
        _lm_studio_available_cache = False
        return False


def is_loopback_url(url: str) -> bool:
    """
    Return whether *url* points at a loopback host.

    Parameters
    ----------
    url : str
        URL to inspect.

    Returns
    -------
    bool
        ``True`` for ``localhost``, IPv4 loopback addresses, and ``::1``.
    """
    host = (urlparse(url).hostname or "").rstrip(".")
    if host == "localhost":
        return True
    try:
        return ipaddress.ip_address(host).is_loopback
    except ValueError:
        return False


def find_free_port():
    """
    Find a free port to use for testing.

    Returns
    -------
    int
        Available port number

    Notes
    -----
    Uses a temporary socket to find an available port on the system.
    Useful for starting test servers that need unique ports.
    """
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("", 0))
        s.listen(1)
        port = s.getsockname()[1]
    return port


def stop_test_server(server: Any, server_thread: threading.Thread, timeout: float = 30.0) -> None:
    """
    Stop a WSGI test server and wait for in-flight requests to finish.

    Parameters
    ----------
    server : Any
        WSGI server returned by ``werkzeug.serving.make_server``.
    server_thread : threading.Thread
        Thread running ``server.serve_forever()``.
    timeout : float, optional
        Maximum seconds to wait for the serve loop to stop (default: 30).

    Raises
    ------
    RuntimeError
        If the server thread does not stop within *timeout*.
    """
    server.shutdown()
    server_thread.join(timeout=timeout)
    if server_thread.is_alive():
        raise RuntimeError(f"Test server did not stop within {timeout:.0f}s")
    server.server_close()


def requires_lm_studio(func):
    """
    Mark a test as slow and requiring a reachable OpenAI-compatible API backend.

    The availability check is performed lazily at test setup time by the
    ``pytest_runtest_setup`` hook in ``tests/conftest.py``, so deselected slow
    tests never trigger a network request during collection.

    Usage
    -----
    @requires_lm_studio
    def test_something_with_api():
        ...
    """
    func = pytest.mark.slow(func)
    func = pytest.mark.requires_lm_studio(func)
    func = pytest.mark.xdist_group("llm")(func)
    return func


_TRANSIENT_MESSAGE_MARKERS = (
    "502",
    "503",
    "504",
    "bad gateway",
    "service unavailable",
    "gateway timeout",
    "timed out",
    "connection error",
    "connection reset",
    "temporary failure",
)


def _exception_chain(exc: BaseException) -> Iterator[BaseException]:
    """Yield *exc* and its chained causes without repeating exceptions."""
    seen: set[int] = set()
    current: Any = exc
    while current is not None and id(current) not in seen:
        seen.add(id(current))
        yield current
        current = current.__cause__ or current.__context__


def is_transient_backend_message(text: str) -> bool:
    """
    Return whether a backend error message indicates a transient outage.

    Parameters
    ----------
    text : str
        Warning or error text produced by the OpenAI-compatible backend.

    Returns
    -------
    bool
        True when the text looks like a transient server/network failure.
    """
    if not text:
        return False
    lowered = text.lower()
    return any(marker in lowered for marker in _TRANSIENT_MESSAGE_MARKERS)


def is_transient_backend_error(exc: BaseException) -> bool:
    """
    Return whether *exc* represents a transient backend outage.

    Traverses the exception chain so wrapped errors such as ``EmbeddingsError``
    caused by an ``openai.InternalServerError`` are recognised. Assertions are
    never treated as transient backend failures.

    Parameters
    ----------
    exc : BaseException
        Exception raised while talking to an OpenAI-compatible backend.

    Returns
    -------
    bool
        True for 5xx responses, connection failures, and timeouts.
    """
    if isinstance(exc, AssertionError):
        return False

    for item in _exception_chain(exc):
        status = getattr(item, "status_code", None)
        if isinstance(status, int) and status >= 500:
            return True
        if isinstance(item, (openai.APITimeoutError, openai.APIConnectionError)):
            return True
        if isinstance(item, httpx2.HTTPStatusError) and item.response.status_code >= 500:
            return True
        if is_llm_timeout(item) or is_llm_connection_error(item):
            return True
        if is_transient_backend_message(str(item)):
            return True
    return False


def skip_on_backend_unavailable(func):
    """
    Skip a test when the OpenAI-compatible backend becomes unavailable.

    The pre-test availability check can succeed while the backend fails later
    with a 5xx, timeout, or connection error. Those are infrastructure outages,
    not test failures, so the test is skipped instead.

    Usage
    -----
    @requires_lm_studio
    @skip_on_backend_unavailable
    def test_something_with_api():
        ...
    """

    @functools.wraps(func)
    def wrapper(*args, **kwargs):
        try:
            return func(*args, **kwargs)
        except Exception as exc:
            if not is_transient_backend_error(exc):
                raise
            pytest.skip(f"LLM backend unavailable during test: {exc}")

    return wrapper


def _response_json(response: Any) -> Any:
    """Return JSON from either a Flask or requests response object."""
    if hasattr(response, "get_json"):
        return response.get_json()
    return response.json()


def api_error_codes() -> set[str]:
    """
    Return the stable web API error codes.

    Returns
    -------
    set of str
        Values of the ``ERROR_*`` constants in ``web_ui.constants``.
    """
    from abstracts_explorer.web_ui import constants

    return {value for name, value in vars(constants).items() if name.startswith("ERROR_") and isinstance(value, str)}


def assert_error_envelope(response: Any) -> dict:
    """
    Assert that *response* follows the standard web API error envelope.

    Parameters
    ----------
    response : Any
        Flask test client response or ``requests.Response``.

    Returns
    -------
    dict
        The parsed error payload.
    """
    data = _response_json(response)
    assert response.status_code >= 400, f"Error payload returned with status {response.status_code}: {data!r}"
    assert isinstance(data, dict), f"Error payload must be an object, got {type(data).__name__}: {data!r}"
    assert isinstance(data.get("error"), str) and data["error"], f"Missing string error: {data!r}"
    assert data.get("code") in api_error_codes(), f"Missing or unknown error code: {data!r}"
    return data


def seed_clustering_cache(
    database: DatabaseManager,
    embeddings_manager: EmbeddingsManager,
    collection_name: str,
    conference_years: Iterator[tuple[str | None, int | None]] | None = None,
) -> None:
    """
    Seed realistic BERTopic-style clustering cache entries for tests.

    Parameters
    ----------
    database : DatabaseManager
        Connected database manager.
    embeddings_manager : EmbeddingsManager
        Embeddings manager whose collection is used for point metadata.
    collection_name : str
        ChromaDB collection name the cache entries belong to.
    conference_years : iterator of tuple, optional
        Conference/year scopes to cache. Defaults to all-years and
        ``("NeurIPS", 2025)``.
    """
    import numpy as np
    import pandas as pd

    from abstracts_explorer.clustering import (
        DEFAULT_CLUSTERING_METHOD,
        DEFAULT_CLUSTERING_PARAMS,
        DEFAULT_REDUCTION_METHOD,
        ClusteringManager,
    )
    from abstracts_explorer.clustering.results import build_clustering_results
    from abstracts_explorer.config import get_config

    config = get_config()
    database.create_tables()

    manager = ClusteringManager(embeddings_manager, database)
    manager.load_embeddings()

    paper_ids = list(manager.paper_ids or [])
    metadatas = list(manager.metadatas or [])
    topics = list(range(len(paper_ids)))
    reduced = np.array([[float(i), float(i % 3)] for i in range(len(paper_ids))])
    labels = {index: f"Topic {index}" for index in topics}
    keywords = {index: [f"keyword{index}"] for index in topics}

    flat_topics = [int(topic) for topic in topics if int(topic) >= 0]
    hierarchy_rows: list[dict] = []
    parent_labels: dict[int, str] = {}
    if flat_topics:
        cumulative = [flat_topics[0]]
        next_parent_id = max(flat_topics) + 1
        if len(flat_topics) == 1:
            hierarchy_rows.append(
                {
                    "Parent_ID": next_parent_id,
                    "Parent_Name": "All Topics",
                    "Topics": list(cumulative),
                    "Child_Left_ID": flat_topics[0],
                    "Child_Right_ID": -1,
                    "Distance": 0.1,
                }
            )
            parent_labels[next_parent_id] = "All Topics"
        else:
            for index, topic_id in enumerate(flat_topics[1:], start=1):
                child_left_id = cumulative[0] if index == 1 else next_parent_id - 1
                cumulative.append(topic_id)
                node_id = next_parent_id
                hierarchy_rows.append(
                    {
                        "Parent_ID": node_id,
                        "Parent_Name": f"Topic Group {node_id}",
                        "Topics": list(cumulative),
                        "Child_Left_ID": child_left_id,
                        "Child_Right_ID": topic_id,
                        "Distance": 0.1 * index,
                    }
                )
                parent_labels[node_id] = f"Topic Group {node_id}"
                next_parent_id += 1

    results = build_clustering_results(
        paper_ids=paper_ids,
        reduced_embeddings=reduced,
        metadatas=metadatas,
        topics=topics,
        flat_labels=labels,
        flat_keywords=keywords,
        hierarchical_topics=pd.DataFrame(hierarchy_rows),
        parent_labels=parent_labels,
    )

    scopes = conference_years or ((None, None), ("NeurIPS", 2025))
    for conference, year in scopes:
        database.save_clustering_cache(
            embedding_model=config.embedding_model,
            reduction_method=DEFAULT_REDUCTION_METHOD,
            n_components=2,
            clustering_method=DEFAULT_CLUSTERING_METHOD,
            results=results,
            n_clusters=None,
            clustering_params=dict(DEFAULT_CLUSTERING_PARAMS),
            conference=conference,
            year=year,
            collection_name=collection_name,
        )
