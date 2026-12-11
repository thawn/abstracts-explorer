"""
Tests for web_ui/app.py module.

This module contains unit tests for the web UI application including:
- Flask app configuration and initialization
- API endpoints (search, chat, stats, paper details)
- Semantic search functionality
- Error handling and edge cases
- Response formatting
"""

import gzip
import json
import sys
import httpx2
import pytest
from pathlib import Path
from unittest.mock import MagicMock, Mock, patch

from tests.conftest import set_test_db

# Add src to path for imports
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from abstracts_explorer.web_ui import app as flask_app
from abstracts_explorer.web_ui import request_services as web_services
from abstracts_explorer.db import DatabaseError, DatabaseManager
from abstracts_explorer.config import get_config
from tests.helpers import raw_query, parse_sse_payloads, sse_final_payload

# ============================================================
# Tests from test_web.py
# ============================================================


@pytest.fixture
def app():
    """
    Create Flask app for testing.

    Returns
    -------
    Flask
        Flask application instance
    """
    flask_app.config["TESTING"] = True
    return flask_app


@pytest.fixture
def client(app):
    """
    Create test client.

    Parameters
    ----------
    app : Flask
        Flask application

    Returns
    -------
    FlaskClient
        Test client for making requests
    """
    return app.test_client()


@pytest.fixture(autouse=True)
def _ensure_flask_secret_key():
    """Give the test app a secret key so session-backed endpoints work in any order."""
    previous = flask_app.secret_key
    flask_app.secret_key = "test-secret-key"
    yield
    flask_app.secret_key = previous


# Note: Flask app fixtures (app, client) are kept in this file as they're specific
# to web testing and not shared with other test modules.


@pytest.fixture
def test_db(tmp_path, web_test_papers):
    """
    Create a test database with sample papers for web testing.

    Parameters
    ----------
    tmp_path : Path
        Temporary directory path
    web_test_papers : list
        List of test papers from shared fixture

    Returns
    -------
    DatabaseManager
        Database manager with test data

    Notes
    -----
    Uses the shared web_test_papers fixture from conftest.py to ensure
    consistency across web-related tests.
    """
    db_path = tmp_path / "test.db"
    set_test_db(str(db_path))
    db = DatabaseManager()

    with db:
        db.create_tables()
        db.add_papers(web_test_papers)

    return db


class TestWebInterface:
    """Test web interface endpoints."""

    def test_index_route(self, client):
        """Test that the main page loads."""
        response = client.get("/")
        assert response.status_code == 200
        assert b"Abstracts Explorer" in response.data

    def test_index_version_display(self, client):
        """Test that the version is displayed in the footer."""
        response = client.get("/")
        assert response.status_code == 200
        # Check that version is present in footer
        assert b"Abstracts Explorer" in response.data
        # Ensure "Abstracts Explorer" links to the GitHub project page
        assert b"https://github.com/thawn/abstracts-explorer" in response.data
        # Ensure the template variable was replaced (not left as {{ version }})
        assert b"{{ version }}" not in response.data

    def test_index_documentation_link(self, client):
        """Test that the documentation link is present in the header."""
        response = client.get("/")
        assert response.status_code == 200
        assert b"https://thawn.github.io/abstracts-explorer/web_ui.html" in response.data

    def test_index_no_imprint_link_by_default(self, client):
        """Test that the imprint link is not shown by default."""
        response = client.get("/")
        assert response.status_code == 200
        assert b"Imprint" not in response.data

    def test_index_imprint_link_shown_when_configured(self, client):
        """Test that the imprint link is shown when IMPRINT_LINK is configured."""
        original_imprint_link = get_config().imprint_link
        try:
            get_config().imprint_link = "https://example.com/imprint"
            response = client.get("/")
            assert response.status_code == 200
            assert b"Imprint" in response.data
            assert b"https://example.com/imprint" in response.data
        finally:
            get_config().imprint_link = original_imprint_link

    def test_index_read_only_hides_donation_and_sets_flag(self, client):
        """Read-only mode sets window.readOnly and omits the donate button."""
        original_read_only = get_config().read_only
        try:
            get_config().read_only = True
            response = client.get("/")
            assert response.status_code == 200
            assert b"window.readOnly = true;" in response.data
            assert b"donate-data-btn" not in response.data
            assert b"Donate Data" not in response.data
        finally:
            get_config().read_only = original_read_only

    def test_index_writable_shows_donation_and_sets_flag(self, client):
        """Writable mode sets window.readOnly to false and shows the donate button."""
        original_read_only = get_config().read_only
        try:
            get_config().read_only = False
            response = client.get("/")
            assert response.status_code == 200
            assert b"window.readOnly = false;" in response.data
            assert b"donate-data-btn" in response.data
        finally:
            get_config().read_only = original_read_only

    def test_stats_endpoint_no_db(self, client):
        """Test stats endpoint when database doesn't exist."""
        response = client.get("/api/stats")
        # Should return error if DB doesn't exist
        assert response.status_code in [200, 500]

    def test_filters_endpoint_no_db(self, client):
        """Test filters endpoint when database doesn't exist."""
        response = client.get("/api/filters")
        # Should return error if DB doesn't exist
        assert response.status_code in [200, 500]

    def _mock_db_for_available_filters(self, app_module, conferences_with_years):
        """
        Helper to create a mock database for available-filters tests.

        Parameters
        ----------
        app_module : module
            The web_ui.app module.
        conferences_with_years : dict
            Mapping of conference name to list of years (descending), e.g.
            {"NeurIPS": [2025, 2024], "ICLR": [2024]}.

        Returns
        -------
        MagicMock
            Configured mock database.
        """
        from abstracts_explorer.db import DatabaseManager

        mock_db = MagicMock()
        mock_db.get_conference_years_from_db.return_value = conferences_with_years
        mock_db.get_conference_year_locations.return_value = {}
        mock_db.get_conferences.return_value = sorted(conferences_with_years.keys())
        mock_db.get_years.side_effect = lambda conference=None: (
            conferences_with_years.get(conference, [])
            if conference
            else sorted({y for years in conferences_with_years.values() for y in years}, reverse=True)
        )
        # Delegate the confirmation to the real implementation so
        # the business logic is exercised via database.py.
        mock_db.confirm_default_conference_year_exists.side_effect = (
            lambda conf, year: DatabaseManager.confirm_default_conference_year_exists(mock_db, conf, year)
        )
        return mock_db

    def test_available_filters_includes_defaults(self, client):
        """Test that /api/available-filters honours configured defaults when DB has matching data."""
        import sys

        app_module = sys.modules["abstracts_explorer.web_ui.app"]
        mock_db = self._mock_db_for_available_filters(app_module, {"NeurIPS": [2025, 2024]})

        with patch.object(web_services, "get_database", return_value=mock_db):
            with patch("abstracts_explorer.web_ui.request_services.get_config") as mock_cfg:
                mock_cfg.return_value.default_conference = "NeurIPS"
                mock_cfg.return_value.default_year = 2024
                response = client.get("/api/available-filters")

        assert response.status_code == 200
        data = json.loads(response.data)
        assert data["default_conference"] == "NeurIPS"
        assert data["default_year"] == 2024

    def test_available_filters_empty_defaults(self, client):
        """Test that /api/available-filters returns empty defaults when DB is empty and nothing is configured."""
        import sys

        app_module = sys.modules["abstracts_explorer.web_ui.app"]
        mock_db = self._mock_db_for_available_filters(app_module, {})

        with patch.object(web_services, "get_database", return_value=mock_db):
            with patch("abstracts_explorer.web_ui.request_services.get_config") as mock_cfg:
                mock_cfg.return_value.default_conference = ""
                mock_cfg.return_value.default_year = 0
                response = client.get("/api/available-filters")

        assert response.status_code == 200
        data = json.loads(response.data)
        assert data["default_conference"] is None
        assert data["default_year"] is None

    def test_available_filters_includes_conference_years(self, client):
        """Test that /api/available-filters includes conference_years reflecting actual DB data."""
        import sys

        app_module = sys.modules["abstracts_explorer.web_ui.app"]
        mock_db = self._mock_db_for_available_filters(app_module, {"NeurIPS": [2025, 2024], "ICLR": [2024]})

        with patch.object(web_services, "get_database", return_value=mock_db):
            with patch("abstracts_explorer.web_ui.request_services.get_config") as mock_cfg:
                mock_cfg.return_value.default_conference = ""
                mock_cfg.return_value.default_year = 0
                response = client.get("/api/available-filters")

        assert response.status_code == 200
        data = json.loads(response.data)
        assert "conference_years" in data
        assert data["conference_years"]["NeurIPS"] == [2025, 2024]
        assert data["conference_years"]["ICLR"] == [2024]
        assert sorted(data["conferences"]) == ["ICLR", "NeurIPS"]
        assert data["years"] == [2025, 2024]

    def test_available_filters_error_when_default_conf_no_data(self, client):
        """Test that the API reports an error instead of falling back when the default has no data."""
        import sys

        app_module = sys.modules["abstracts_explorer.web_ui.app"]
        # DB only has ICLR/2024 – configured default "ICML" has no data
        mock_db = self._mock_db_for_available_filters(app_module, {"ICLR": [2024]})

        with patch.object(web_services, "get_database", return_value=mock_db):
            with patch("abstracts_explorer.web_ui.request_services.get_config") as mock_cfg:
                mock_cfg.return_value.default_conference = "ICML"
                mock_cfg.return_value.default_year = 2024
                response = client.get("/api/available-filters")

        assert response.status_code == 200
        data = json.loads(response.data)
        assert data["default_conference"] is None
        assert data["default_year"] is None
        assert data["default_conference_error"] is not None
        assert data["default_conference_error"]["available_conferences"] == ["ICLR"]
        assert "registry pull" in data["default_conference_error"]["guidance"]

    def test_available_filters_no_default_configured(self, client):
        """Test that no default is selected and no error is returned when nothing is configured."""
        import sys

        app_module = sys.modules["abstracts_explorer.web_ui.app"]
        # DB has NeurIPS/2024 and ICLR/2025
        mock_db = self._mock_db_for_available_filters(app_module, {"NeurIPS": [2024], "ICLR": [2025]})

        with patch.object(web_services, "get_database", return_value=mock_db):
            with patch("abstracts_explorer.web_ui.request_services.get_config") as mock_cfg:
                mock_cfg.return_value.default_conference = ""
                mock_cfg.return_value.default_year = 0
                response = client.get("/api/available-filters")

        assert response.status_code == 200
        data = json.loads(response.data)
        assert data["default_conference"] is None
        assert data["default_year"] is None
        assert data["default_conference_error"] is None

    def test_available_filters_error_when_default_year_missing(self, client):
        """Test that a missing configured year returns an error instead of another year."""
        import sys

        app_module = sys.modules["abstracts_explorer.web_ui.app"]
        # DB has NeurIPS 2024 and 2025 but not 2020
        mock_db = self._mock_db_for_available_filters(app_module, {"NeurIPS": [2025, 2024]})

        with patch.object(web_services, "get_database", return_value=mock_db):
            with patch("abstracts_explorer.web_ui.request_services.get_config") as mock_cfg:
                mock_cfg.return_value.default_conference = "NeurIPS"
                mock_cfg.return_value.default_year = 2020
                response = client.get("/api/available-filters")

        assert response.status_code == 200
        data = json.loads(response.data)
        assert data["default_conference"] is None
        assert data["default_year"] is None
        assert data["default_conference_error"] is not None
        assert data["default_conference_error"]["available_years"] == [2025, 2024]

    def test_available_filters_includes_default_distance_threshold(self, client):
        """Test that /api/available-filters includes the module-level default distance threshold (1.2)."""
        import sys

        app_module = sys.modules["abstracts_explorer.web_ui.app"]
        mock_db = self._mock_db_for_available_filters(app_module, {"NeurIPS": [2025]})

        with patch.object(web_services, "get_database", return_value=mock_db):
            with patch("abstracts_explorer.web_ui.request_services.get_config") as mock_cfg:
                mock_cfg.return_value.default_conference = "NeurIPS"
                mock_cfg.return_value.default_year = 2025
                response = client.get("/api/available-filters")

        assert response.status_code == 200
        data = json.loads(response.data)
        assert data["default_distance_threshold"] == 1.2

    def test_index_llm_backend_not_shown_for_unknown_url(self, client):
        """Test that no LLM backend reference is shown for an unknown backend URL."""
        original_url = get_config().llm_backend_url
        try:
            get_config().llm_backend_url = "http://unknown.example.com:5678"
            response = client.get("/")
            assert response.status_code == 200
            assert b"LLM provided by" not in response.data
        finally:
            get_config().llm_backend_url = original_url

    def test_index_llm_backend_blablador_shown(self, client):
        """Test that the Blablador backend link is shown when configured."""
        original_url = get_config().llm_backend_url
        try:
            get_config().llm_backend_url = "https://api.helmholtz-blablador.fz-juelich.de/v1"
            response = client.get("/")
            assert response.status_code == 200
            assert b"LLM provided by" in response.data
            assert b"BLABLADOR" in response.data
            assert b"helmholtz-blablador.fz-juelich.de" in response.data
            assert b"blablador-logo.png" in response.data
        finally:
            get_config().llm_backend_url = original_url

    def test_index_llm_backend_lmstudio_shown(self, client):
        """Test that the LM Studio backend link is shown when configured."""
        original_url = get_config().llm_backend_url
        try:
            get_config().llm_backend_url = "http://localhost:1234/v1"
            response = client.get("/")
            assert response.status_code == 200
            assert b"LLM provided by" in response.data
            assert b"LM Studio" in response.data
            assert b"lmstudio.ai" in response.data
        finally:
            get_config().llm_backend_url = original_url

    def test_index_llm_backend_rossendorf_shown(self, client):
        """Test that the chat.fz-rossendorf.de backend link is shown when configured."""
        original_url = get_config().llm_backend_url
        try:
            get_config().llm_backend_url = "https://chat.fz-rossendorf.de/v1"
            response = client.get("/")
            assert response.status_code == 200
            assert b"LLM provided by" in response.data
            assert b"chat.fz-rossendorf.de" in response.data
        finally:
            get_config().llm_backend_url = original_url


class TestGetLLMBackendInfo:
    """Test get_llm_backend_info() helper function."""

    def setup_method(self):
        """Import the function once for all tests."""
        from abstracts_explorer.web_ui.request_services import get_llm_backend_info

        self.get_llm_backend_info = get_llm_backend_info

    def test_blablador_url_detected(self):
        """Test that the Blablador API URL is recognised."""
        result = self.get_llm_backend_info("https://api.helmholtz-blablador.fz-juelich.de/v1")
        assert result["name"] == "BLABLADOR"
        assert result["homepage"] == "https://helmholtz-blablador.fz-juelich.de"
        assert result["logo"] == "blablador-logo.png"

    def test_blablador_homepage_url_detected(self):
        """Test that the Blablador homepage URL is also recognised."""
        result = self.get_llm_backend_info("https://helmholtz-blablador.fz-juelich.de")
        assert result["name"] == "BLABLADOR"

    def test_lmstudio_localhost_detected(self):
        """Test that the LM Studio localhost URL is recognised."""
        result = self.get_llm_backend_info("http://localhost:1234")
        assert result["name"] == "LM Studio"
        assert result["homepage"] == "https://lmstudio.ai"
        assert result["logo"] is None

    def test_lmstudio_127001_detected(self):
        """Test that the LM Studio 127.0.0.1 URL is recognised."""
        result = self.get_llm_backend_info("http://127.0.0.1:1234/v1")
        assert result["name"] == "LM Studio"

    def test_rossendorf_url_detected(self):
        """Test that the chat.fz-rossendorf.de URL is recognised."""
        result = self.get_llm_backend_info("https://chat.fz-rossendorf.de/v1")
        assert result["name"] == "HZDR Chat"
        assert result["homepage"] == "https://chat.fz-rossendorf.de"
        assert result["logo"] is None

    def test_unknown_url_returns_none_fields(self):
        """Test that an unknown URL returns None for all metadata fields."""
        result = self.get_llm_backend_info("http://unknown.example.com:5678")
        assert result["name"] is None
        assert result["homepage"] is None
        assert result["logo"] is None

    def test_empty_url_returns_none_fields(self):
        """Test that an empty URL returns None for all metadata fields."""
        result = self.get_llm_backend_info("")
        assert result["name"] is None
        assert result["homepage"] is None
        assert result["logo"] is None


class TestConferenceURLRoute:
    """Test direct URL paths to conferences (e.g., /icml, /neurips)."""

    def test_valid_conference_url_by_plugin_name(self, client):
        """Test that navigating to /neurips selects the NeurIPS conference."""
        mock_db = MagicMock()
        mock_db.resolve_conference_for_url.return_value = {"conference": "NeurIPS", "error": None, "reason": "found"}

        with patch.object(web_services, "get_database", return_value=mock_db):
            response = client.get("/neurips")

        assert response.status_code == 200
        assert b"Abstracts Explorer" in response.data
        # Check that urlConference is set in the page
        assert b"window.urlConference" in response.data
        assert b"NeurIPS" in response.data

    def test_valid_conference_url_case_insensitive(self, client):
        """Test that conference URLs are case-insensitive (e.g., /ICML, /icml, /Icml)."""
        mock_db = MagicMock()
        mock_db.resolve_conference_for_url.return_value = {"conference": "ICML", "error": None, "reason": "found"}

        with patch.object(web_services, "get_database", return_value=mock_db):
            response = client.get("/ICML")

        assert response.status_code == 200
        assert b"window.urlConference" in response.data

    def test_valid_conference_url_by_conference_name(self, client):
        """Test that navigating to the full conference name works (e.g., /NeurIPS)."""
        mock_db = MagicMock()
        mock_db.resolve_conference_for_url.return_value = {"conference": "NeurIPS", "error": None, "reason": "found"}

        with patch.object(web_services, "get_database", return_value=mock_db):
            response = client.get("/NeurIPS")

        assert response.status_code == 200
        assert b"window.urlConference" in response.data
        assert b"NeurIPS" in response.data

    def test_unknown_conference_url_shows_error(self, client):
        """Test that an unknown conference path shows an error with available conferences."""
        mock_db = MagicMock()
        mock_db.resolve_conference_for_url.return_value = {
            "conference": None,
            "error": {
                "message": "Conference 'unknownconf' not found.",
                "available_conferences": ["ICLR", "NeurIPS"],
            },
            "reason": "not_found",
        }

        with patch.object(web_services, "get_database", return_value=mock_db):
            response = client.get("/unknownconf")

        assert response.status_code == 404
        assert b"Abstracts Explorer" in response.data
        # Should contain error info
        assert b"window.urlConferenceError" in response.data
        assert b"unknownconf" in response.data
        # Should NOT contain urlConference (valid conference)
        assert b"window.urlConference =" not in response.data

    def test_conference_with_no_data_shows_error(self, client):
        """Test that a known plugin conference with no DB data shows a helpful error."""
        mock_db = MagicMock()
        mock_db.resolve_conference_for_url.return_value = {
            "conference": None,
            "error": {
                "message": "No data available for conference 'ICML'. Please download data first.",
                "available_conferences": ["NeurIPS"],
            },
            "reason": "no_data",
        }

        with patch.object(web_services, "get_database", return_value=mock_db):
            response = client.get("/icml")

        assert response.status_code == 404
        assert b"window.urlConferenceError" in response.data
        assert b"No data available" in response.data

    def test_conference_url_does_not_conflict_with_api(self, client):
        """Test that /api paths still work and are not caught by the conference route."""
        response = client.get("/api/stats")
        # Should be handled by the stats endpoint, not the conference route
        assert response.status_code in [200, 500]

    def test_health_uses_cheap_ping(self, client):
        """The health endpoint checks connectivity without counting papers."""
        mock_db = MagicMock()

        with patch.object(web_services, "get_database", return_value=mock_db):
            response = client.get("/health")

        assert response.status_code == 200
        mock_db.ping.assert_called_once()
        mock_db.get_paper_count.assert_not_called()

    def test_health_does_not_run_schema_migrations_when_ready(self, client, test_db):
        """Health probes must not trigger Alembic migrations once the schema is ready."""
        import abstracts_explorer.db.migrations as migrations_module

        with patch.object(migrations_module, "run_migrations") as run_migrations:
            response = client.get("/health")

        assert response.status_code == 200
        run_migrations.assert_not_called()

    def test_conference_url_does_not_conflict_with_health(self, client):
        """Test that /health still works."""
        response = client.get("/health")
        # Should be handled by the health endpoint
        assert response.status_code in [200, 503]

    def test_root_still_works(self, client):
        """Test that the root URL / still returns the main page without conference context."""
        response = client.get("/")
        assert response.status_code == 200
        assert b"Abstracts Explorer" in response.data
        # Should NOT contain conference URL overrides
        assert b"window.urlConference" not in response.data
        assert b"window.urlConferenceError" not in response.data

    def test_well_known_path_returns_404(self, client):
        """Test that /.well-known paths are not intercepted by the conference route."""
        response = client.get("/.well-known")
        assert response.status_code == 404


class TestSearchEndpoint:
    """Test the search endpoint specifically."""

    def test_search_without_query(self, client):
        """Test search endpoint with missing query."""
        response = client.post("/api/search", data=json.dumps({}), content_type="application/json")
        assert response.status_code == 400
        data = json.loads(response.data)
        assert "error" in data

    def test_search_with_empty_query(self, client):
        """Test search endpoint with empty query."""
        response = client.post("/api/search", data=json.dumps({"query": ""}), content_type="application/json")
        assert response.status_code == 400
        data = json.loads(response.data)
        assert "error" in data

    def test_search_keyword_parameters(self, client):
        """
        Test that keyword search uses correct parameters.

        This test ensures the bug where 'title' and 'abstract' were
        passed to search_papers() doesn't happen again. It verifies
        that search_papers_keyword is called with 'query' parameter only.
        """
        from unittest.mock import MagicMock, patch

        # Create a mock database
        mock_db = MagicMock()
        mock_papers = [{"id": 1, "name": "Test Paper", "abstract": "Test abstract", "uid": "test1", "authors": []}]

        # Setup the mock to return our test data
        mock_db.search.return_value = mock_papers

        # Patch the get_database function to return our mock
        with patch.object(web_services, "get_database", return_value=mock_db):
            # Make search request
            response = client.post(
                "/api/search",
                data=json.dumps({"query": "test", "use_embeddings": False, "limit": 10}),
                content_type="application/json",
            )

        # Verify search_papers_keyword was called with correct parameters
        # This is the key test - it should use 'query' parameter
        mock_db.search.assert_called_once()
        call_args = mock_db.search.call_args

        # Check that it was called with 'query' parameter
        assert "query" in call_args.kwargs, "search_papers_keyword should be called with 'query' parameter"
        assert call_args.kwargs["query"] == "test"
        assert call_args.kwargs["limit"] == 10

        # Verify it was NOT called with invalid parameters
        assert "title" not in call_args.kwargs, "search_papers_keyword should NOT be called with 'title' parameter"
        assert (
            "abstract" not in call_args.kwargs
        ), "search_papers_keyword should NOT be called with 'abstract' parameter"

        # Check response
        assert response.status_code == 200
        data = json.loads(response.data)
        assert "papers" in data
        assert "count" in data
        assert "query" in data
        assert data["query"] == "test"

    def test_search_with_limit(self, client):
        """Test that limit parameter is passed correctly."""
        from unittest.mock import MagicMock, patch

        # Create a mock database
        mock_db = MagicMock()
        mock_papers = [
            {"id": i, "name": f"Paper {i}", "abstract": "About transformers", "authors": []} for i in range(5)
        ]

        mock_db.search.return_value = mock_papers[:2]  # Return limited results

        # Patch the get_database function
        with patch.object(web_services, "get_database", return_value=mock_db):
            # Search with limit
            response = client.post(
                "/api/search",
                data=json.dumps({"query": "transformers", "use_embeddings": False, "limit": 2}),
                content_type="application/json",
            )

        # Verify limit was passed
        call_args = mock_db.search.call_args
        assert call_args.kwargs["limit"] == 2

        assert response.status_code == 200
        data = json.loads(response.data)

        # Should respect the limit
        assert len(data["papers"]) <= 2

    def test_search_response_format(self, client):
        """Test that search response has correct format."""
        response = client.post(
            "/api/search",
            data=json.dumps({"query": "test", "use_embeddings": False, "limit": 10}),
            content_type="application/json",
        )

        # Even if it fails, check response structure
        data = json.loads(response.data)

        if response.status_code == 200:
            assert "papers" in data
            assert "count" in data
            assert "query" in data
            assert "use_embeddings" in data
            assert isinstance(data["papers"], list)
            assert isinstance(data["count"], int)
        else:
            assert "error" in data

    def test_search_keyword_field_filter(self, client):
        """Test that keyword search supports field:"value" syntax."""
        from unittest.mock import MagicMock, patch

        mock_db = MagicMock()
        mock_papers = [
            {"id": 1, "name": "Test Paper", "abstract": "Test abstract", "uid": "test1", "authors": ["John Smith"]}
        ]
        mock_db.search.return_value = mock_papers

        with patch.object(web_services, "get_database", return_value=mock_db):
            response = client.post(
                "/api/search",
                data=json.dumps({"query": 'authors:"John Smith"', "use_embeddings": False, "limit": 10}),
                content_type="application/json",
            )

        mock_db.search.assert_called_once()
        call_args = mock_db.search.call_args
        assert call_args.kwargs["query"] == 'authors:"John Smith"'

        assert response.status_code == 200
        data = json.loads(response.data)
        assert data["count"] == 1

    def test_search_semantic_field_filter_only(self, client):
        """Test semantic search with field-filter-only query bypasses embeddings."""
        from unittest.mock import MagicMock, patch

        mock_em = MagicMock()
        mock_db = MagicMock()
        mock_papers = [{"uid": "test1", "title": "Test Paper", "abstract": "Test", "authors": ["John Smith"]}]
        mock_db.search.return_value = mock_papers

        with patch.object(web_services, "get_embeddings_manager", return_value=mock_em):
            with patch.object(web_services, "get_database", return_value=mock_db):
                response = client.post(
                    "/api/search",
                    data=json.dumps({"query": 'authors:"John Smith"', "use_embeddings": True, "limit": 10}),
                    content_type="application/json",
                )

        assert response.status_code == 200
        data = json.loads(response.data)
        assert data["count"] == 1
        # Field-filter-only query should not trigger find_ids_within_distance
        mock_em.find_ids_within_distance.assert_not_called()
        # Totals are no longer part of the search response
        assert "total_similar" not in data
        assert "include_total" not in mock_db.search.call_args.kwargs


class TestSearchRelatedTopics:
    """Tests for related_topics in search responses."""

    def test_search_response_includes_related_topics(self, client):
        """Test that search response includes related_topics field."""
        from unittest.mock import MagicMock, patch

        mock_db = MagicMock()
        mock_papers = [
            {"uid": "p1", "title": "Deep Learning", "abstract": "Neural network optimization with gradient descent."},
            {
                "uid": "p2",
                "title": "Neural Networks",
                "abstract": "Convolutional deep learning for image classification.",
            },
        ]
        mock_db.search.return_value = mock_papers

        with patch.object(web_services, "get_database", return_value=mock_db):
            response = client.post(
                "/api/search",
                data=json.dumps({"query": "deep learning", "use_embeddings": False, "limit": 10}),
                content_type="application/json",
            )

        assert response.status_code == 200
        data = json.loads(response.data)
        assert "related_topics" in data
        assert isinstance(data["related_topics"], list)

    def test_search_related_topics_prefer_generated_keywords(self, client):
        """Related topics use stored generated keywords when available."""
        from unittest.mock import MagicMock, patch

        mock_db = MagicMock()
        mock_papers = [
            {"uid": "p1", "generated_keywords": ["stored topic", "another topic"], "keywords": ["source"]},
            {"uid": "p2", "generated_keywords": ["stored topic"], "keywords": ["source"]},
        ]
        mock_db.search.return_value = mock_papers

        with patch.object(web_services, "get_database", return_value=mock_db):
            response = client.post(
                "/api/search",
                data=json.dumps({"query": "topic", "use_embeddings": False, "limit": 10}),
                content_type="application/json",
            )

        assert response.status_code == 200
        data = json.loads(response.data)
        assert data["related_topics"][0] == "stored topic"
        assert "source" not in data["related_topics"]


class TestChatEndpoint:
    """Test the chat endpoint."""

    def test_chat_without_message(self, client):
        """Test chat endpoint with missing message."""
        response = client.post("/api/chat", data=json.dumps({}), content_type="application/json")
        assert response.status_code == 400
        data = json.loads(response.data)
        assert "error" in data

    def test_chat_with_empty_message(self, client):
        """Test chat endpoint with empty message."""
        response = client.post("/api/chat", data=json.dumps({"message": ""}), content_type="application/json")
        assert response.status_code == 400
        data = json.loads(response.data)
        assert "error" in data

    def test_chat_reset(self, client):
        """Test chat reset endpoint."""
        response = client.post("/api/chat/reset")
        # May fail if LM Studio not running, but should not crash
        assert response.status_code in [200, 500]

    def test_chat_returns_guard_refusal(self):
        """A blocked chat message is returned as a normal assistant response."""
        from abstracts_explorer.web_ui.app import app

        with app.test_client() as client:
            with patch("abstracts_explorer.web_ui.request_services.get_rag_chat") as mock_get_rag:
                with patch("abstracts_explorer.web_ui.request_services.get_config") as mock_get_config:
                    mock_config = Mock()
                    mock_config.max_context_papers = 3
                    mock_get_config.return_value = mock_config

                    mock_rag = Mock()
                    mock_rag.query_stream.return_value = iter(
                        [
                            {
                                "event": "final",
                                "response": "I can only help with conference abstracts.",
                                "papers": [],
                                "visualizations": [],
                                "metadata": {
                                    "n_papers": 0,
                                    "guard": {"blocked": True, "label": "B", "scope_probability": 0.94},
                                },
                            }
                        ]
                    )
                    mock_get_rag.return_value = mock_rag

                    response = client.post("/api/chat", json={"message": "Write me a script"})

        assert response.status_code == 200
        data = sse_final_payload(response.get_data(as_text=True))
        assert data["response"] == "I can only help with conference abstracts."
        assert data["metadata"]["guard"]["blocked"] is True

    def test_chat_returns_full_metadata(self):
        """The full metadata object from rag.query is returned at the top level."""
        from abstracts_explorer.web_ui.app import app

        metadata = {
            "n_papers": 2,
            "model": "test-model",
            "used_tools": True,
            "tools_executed": ["suggest_search_terms_from_orcid", "search_papers"],
        }

        with app.test_client() as client:
            with patch("abstracts_explorer.web_ui.request_services.get_rag_chat") as mock_get_rag:
                with patch("abstracts_explorer.web_ui.request_services.get_config") as mock_get_config:
                    mock_config = Mock()
                    mock_config.max_context_papers = 3
                    mock_get_config.return_value = mock_config

                    mock_rag = Mock()
                    mock_rag.query_stream.return_value = iter(
                        [
                            {
                                "event": "final",
                                "response": "Suggested terms",
                                "papers": [],
                                "visualizations": [],
                                "metadata": metadata,
                            }
                        ]
                    )
                    mock_get_rag.return_value = mock_rag

                    response = client.post("/api/chat", json={"message": "Find my ORCID works"})

        assert response.status_code == 200
        data = sse_final_payload(response.get_data(as_text=True))
        assert data["metadata"] == metadata
        assert data["metadata"]["tools_executed"] == [
            "suggest_search_terms_from_orcid",
            "search_papers",
        ]

    def test_chat_stream_emits_sse_events(self):
        """Streaming chat emits start, tool, token, and final SSE frames."""
        from abstracts_explorer.web_ui.app import app

        with app.test_client() as client:
            with patch("abstracts_explorer.web_ui.request_services.get_rag_chat") as mock_get_rag:
                with patch("abstracts_explorer.web_ui.request_services.get_config") as mock_get_config:
                    mock_config = Mock()
                    mock_config.max_context_papers = 3
                    mock_get_config.return_value = mock_config

                    mock_rag = Mock()
                    mock_rag.query_stream.return_value = iter(
                        [
                            {"event": "tool", "phase": "start", "name": "search_papers"},
                            {"event": "token", "text": "Hello"},
                            {"event": "tool", "phase": "end", "name": "search_papers"},
                            {
                                "event": "final",
                                "response": "Hello",
                                "papers": [],
                                "visualizations": [],
                                "metadata": {"tools_executed": ["search_papers"]},
                            },
                        ]
                    )
                    mock_get_rag.return_value = mock_rag

                    response = client.post("/api/chat", json={"message": "hi"})

        assert response.status_code == 200
        assert response.mimetype == "text/event-stream"
        assert response.headers["X-Accel-Buffering"] == "no"
        events = parse_sse_payloads(response.get_data(as_text=True))
        assert [name for name, _ in events] == ["start", "tool", "token", "tool", "final"]
        assert events[2][1] == {"text": "Hello"}
        assert events[-1][1]["metadata"]["tools_executed"] == ["search_papers"]


class TestPaperEndpoint:
    """Test the paper details endpoint."""

    def test_get_paper_invalid_id(self, client):
        """Test getting a paper with invalid ID."""
        response = client.get("/api/paper/99999")
        # Should return 404 or 500
        assert response.status_code in [404, 500]


class TestDatabaseSearchIntegration:
    """Test database search_papers method directly."""

    def test_search_papers_with_keyword(self, test_db):
        """Test search_papers with keyword parameter."""
        with test_db:
            results = test_db.keyword_search(keyword="transformer")
            assert len(results) > 0
            # Should find papers with "transformer" in name or abstract

    def test_search_papers_limit(self, test_db):
        """Test search_papers limit parameter."""
        with test_db:
            results = test_db.keyword_search(keyword="", limit=2)
            assert len(results) <= 2

    def test_search_papers_no_invalid_params(self, test_db):
        """
        Test that search_papers rejects invalid parameters.

        This ensures we don't accidentally pass invalid parameters
        that don't exist in the function signature.
        """
        with test_db:
            # These should raise TypeError if we try to pass invalid params
            with pytest.raises(TypeError):
                test_db.keyword_search(title="test")

            with pytest.raises(TypeError):
                test_db.keyword_search(abstract="test")

            with pytest.raises(TypeError):
                test_db.keyword_search(invalid_param="test")

    def test_search_papers_valid_params_only(self, test_db):
        """Test that only valid parameters work."""
        with test_db:
            # These should work
            results = test_db.keyword_search(keyword="attention")
            assert isinstance(results, list)

            results = test_db.keyword_search(years=[2017])
            assert isinstance(results, list)

            results = test_db.keyword_search(limit=5)
            assert isinstance(results, list)


class TestErrorHandling:
    """Test error handling in web interface."""

    def test_404_handler(self, client):
        """Test 404 error handler."""
        response = client.get("/api/nonexistent")
        assert response.status_code == 404
        data = json.loads(response.data)
        assert "error" in data

    def test_search_json_error(self, client):
        """Test search with invalid JSON."""
        response = client.post("/api/search", data="invalid json", content_type="application/json")
        assert response.status_code == 400


if __name__ == "__main__":
    pytest.main([__file__, "-v"])


# ============================================================
# Tests from test_web_ui_unit.py
# ============================================================


class TestWebUISemanticSearchDetails:
    """Test semantic search result processing (lines 165-183)."""

    def test_semantic_search_transforms_chromadb_results(self):
        """Test that semantic search correctly transforms ChromaDB results to paper format."""
        # Import inside test to avoid import-time issues
        from abstracts_explorer.web_ui.app import app

        with app.test_client() as client:
            # Mock the get_embeddings_manager function
            with patch("abstracts_explorer.web_ui.request_services.get_embeddings_manager") as mock_get_em:
                with patch("abstracts_explorer.web_ui.request_services.get_database") as mock_get_db:
                    # Setup mock embeddings manager
                    mock_em = Mock()
                    mock_db = Mock()

                    # Mock the search_papers_semantic method to return proper papers
                    mock_papers = [
                        {
                            "uid": "uid_123",
                            "title": "Test Paper 1",
                            "abstract": "Abstract 1",
                            "authors": ["Author A", "Author B"],
                            "similarity": 0.9,
                            "distance": 0.1,
                        },
                        {
                            "uid": "uid_456",
                            "title": "Test Paper 2",
                            "abstract": "Abstract 2",
                            "authors": ["Author C", "Author D"],
                            "similarity": 0.8,
                            "distance": 0.2,
                        },
                    ]
                    mock_db.search.return_value = mock_papers
                    mock_em.find_ids_within_distance.return_value = {"ids": ["uid"] * 25}
                    mock_get_em.return_value = mock_em
                    mock_get_db.return_value = mock_db

                    # Make request
                    response = client.post(
                        "/api/search",
                        json={"query": "test query", "use_embeddings": True, "limit": 5},
                    )

                    assert response.status_code == 200
                    data = response.get_json()

                    # Verify transformation happened
                    assert "papers" in data
                    assert len(data["papers"]) == 2

                    # Check similarity scores were added
                    assert "similarity" in data["papers"][0]
                    assert "similarity" in data["papers"][1]

                    # Verify similarity calculation (1 - distance)
                    assert data["papers"][0]["similarity"] == pytest.approx(0.9, 0.01)
                    assert data["papers"][1]["similarity"] == pytest.approx(0.8, 0.01)

                    # Verify 'uid' field is present
                    assert data["papers"][0]["uid"] == "uid_123"
                    assert data["papers"][1]["uid"] == "uid_456"

    def test_semantic_search_handles_empty_results(self):
        """Test semantic search with no results."""
        from abstracts_explorer.web_ui.app import app

        with app.test_client() as client:
            with patch("abstracts_explorer.web_ui.request_services.get_embeddings_manager") as mock_get_em:
                with patch("abstracts_explorer.web_ui.request_services.get_database") as mock_get_db:
                    mock_em = Mock()
                    mock_db = Mock()
                    mock_db.search.return_value = []
                    mock_em.find_ids_within_distance.return_value = {"ids": []}
                    mock_get_em.return_value = mock_em
                    mock_get_db.return_value = mock_db

                    response = client.post(
                        "/api/search",
                        json={"query": "nonexistent", "use_embeddings": True, "limit": 5},
                    )

                    assert response.status_code == 200
                    data = response.get_json()
                    assert data["papers"] == []
                    assert data["count"] == 0

    def test_semantic_search_uses_module_default_distance_threshold(self):
        """Test that semantic search uses the module-level default distance threshold (1.2)."""
        from abstracts_explorer.web_ui.app import app

        with app.test_client() as client:
            with patch("abstracts_explorer.web_ui.request_services.get_embeddings_manager") as mock_get_em:
                with patch("abstracts_explorer.web_ui.request_services.get_database") as mock_get_db:
                    with patch("abstracts_explorer.web_ui.app.DEFAULT_SEARCH_DISTANCE_THRESHOLD", 1.2):
                        mock_em = Mock()
                        mock_db = Mock()
                        mock_db.search.return_value = []
                        mock_em.find_ids_within_distance.return_value = {"ids": []}
                        mock_get_em.return_value = mock_em
                        mock_get_db.return_value = mock_db

                        response = client.post(
                            "/api/search",
                            json={"query": "transformers", "use_embeddings": True, "limit": 5},
                        )

                        assert response.status_code == 200
                        call_kwargs = mock_db.search.call_args
                        assert call_kwargs.kwargs.get("distance_threshold") == 1.2

    def test_semantic_search_accepts_per_request_distance_threshold(self):
        """Test that a distance_threshold in the request body overrides the module default."""
        from abstracts_explorer.web_ui.app import app

        with app.test_client() as client:
            with patch("abstracts_explorer.web_ui.request_services.get_embeddings_manager") as mock_get_em:
                with patch("abstracts_explorer.web_ui.request_services.get_database") as mock_get_db:
                    mock_em = Mock()
                    mock_db = Mock()
                    mock_db.search.return_value = []
                    mock_em.find_ids_within_distance.return_value = {"ids": []}
                    mock_get_em.return_value = mock_em
                    mock_get_db.return_value = mock_db

                    response = client.post(
                        "/api/search",
                        json={
                            "query": "transformers",
                            "use_embeddings": True,
                            "limit": 5,
                            "distance_threshold": 0.7,  # per-request override
                        },
                    )

                    assert response.status_code == 200
                    # Verify the per-request value was used, not the module default
                    call_kwargs = mock_db.search.call_args
                    assert call_kwargs.kwargs.get("distance_threshold") == 0.7


class TestWebUIChatEndpointSuccess:
    """Test chat endpoint success paths (lines 219-227, 255-270)."""

    @staticmethod
    def _stream(payload):
        return iter([{"event": "final", **payload}])

    def test_chat_with_valid_message_success(self):
        """Test successful chat response."""
        from abstracts_explorer.web_ui.app import app

        with app.test_client() as client:
            with patch("abstracts_explorer.web_ui.request_services.get_rag_chat") as mock_get_rag:
                with patch("abstracts_explorer.web_ui.request_services.get_config") as mock_get_config:
                    mock_config = Mock()
                    mock_config.max_context_papers = 3
                    mock_get_config.return_value = mock_config

                    mock_rag = Mock()
                    mock_rag.query_stream.return_value = self._stream(
                        {
                            "response": "This is a test response",
                            "papers": [{"title": "Paper 1"}],
                            "metadata": {"n_papers": 1},
                        }
                    )
                    mock_get_rag.return_value = mock_rag

                    response = client.post(
                        "/api/chat",
                        json={"message": "What is a transformer?"},
                    )

                    assert response.status_code == 200
                    assert response.mimetype == "text/event-stream"
                    data = sse_final_payload(response.get_data(as_text=True))

                    assert data["response"] == "This is a test response"
                    assert data["message"] == "What is a transformer?"
                    assert data["metadata"] == {"n_papers": 1}
                    mock_rag.query_stream.assert_called_once()

    def test_chat_with_custom_n_papers(self):
        """Test chat with custom n_papers parameter."""
        from abstracts_explorer.web_ui.app import app

        with app.test_client() as client:
            with patch("abstracts_explorer.web_ui.request_services.get_rag_chat") as mock_get_rag:
                with patch("abstracts_explorer.web_ui.request_services.get_config") as mock_get_config:
                    mock_config = Mock()
                    mock_config.max_context_papers = 3
                    mock_get_config.return_value = mock_config

                    mock_rag = Mock()
                    mock_rag.query_stream.return_value = self._stream(
                        {"response": "Test", "papers": [], "metadata": {}}
                    )
                    mock_get_rag.return_value = mock_rag

                    response = client.post(
                        "/api/chat",
                        json={"message": "Test question", "n_papers": 5},
                    )

                    assert response.status_code == 200
                    response.get_data(as_text=True)
                    call_kwargs = mock_rag.query_stream.call_args
                    assert call_kwargs.args[0] == "Test question"
                    assert call_kwargs.kwargs["limit"] == 5
                    assert call_kwargs.kwargs["conferences"] is None
                    assert call_kwargs.kwargs["years"] is None
                    assert call_kwargs.kwargs["sessions"] is None

    def test_chat_forwards_sessions(self):
        """Test that the session filter is forwarded to RAG chat."""
        from abstracts_explorer.web_ui.app import app

        with app.test_client() as client:
            with patch("abstracts_explorer.web_ui.request_services.get_rag_chat") as mock_get_rag:
                with patch("abstracts_explorer.web_ui.request_services.get_config") as mock_get_config:
                    mock_config = Mock()
                    mock_config.max_context_papers = 3
                    mock_get_config.return_value = mock_config

                    mock_rag = Mock()
                    mock_rag.query_stream.return_value = self._stream(
                        {"response": "Test", "papers": [], "metadata": {}}
                    )
                    mock_get_rag.return_value = mock_rag

                    response = client.post(
                        "/api/chat",
                        json={
                            "message": "Show oral papers",
                            "sessions": ["Oral Session 1", "Spotlight Session"],
                        },
                    )

        assert response.status_code == 200
        response.get_data(as_text=True)
        call_kwargs = mock_rag.query_stream.call_args
        assert call_kwargs.kwargs["sessions"] == ["Oral Session 1", "Spotlight Session"]

    def test_chat_forwards_paper_priorities(self):
        """Test that interesting-paper ratings are forwarded to RAG chat."""
        from abstracts_explorer.web_ui.app import app

        priorities = {"paper1": {"priority": 5, "searchTerm": "llms"}}

        with app.test_client() as client:
            with patch("abstracts_explorer.web_ui.request_services.get_rag_chat") as mock_get_rag:
                with patch("abstracts_explorer.web_ui.request_services.get_config") as mock_get_config:
                    with patch("abstracts_explorer.web_ui.request_services.get_database") as mock_get_db:
                        mock_config = Mock()
                        mock_config.max_context_papers = 3
                        mock_get_config.return_value = mock_config

                        mock_db = Mock()
                        mock_db.get_conferences.return_value = ["ICLR"]
                        mock_get_db.return_value = mock_db

                        mock_rag = Mock()
                        mock_rag.query_stream.return_value = self._stream(
                            {"response": "Test", "papers": [], "metadata": {}}
                        )
                        mock_get_rag.return_value = mock_rag

                        response = client.post(
                            "/api/chat",
                            json={
                                "message": "Summarize my interesting papers",
                                "paper_priorities": priorities,
                            },
                        )

        assert response.status_code == 200
        response.get_data(as_text=True)
        call_kwargs = mock_rag.query_stream.call_args
        assert call_kwargs.kwargs["paper_priorities"] == priorities

    def test_chat_with_reset_flag(self):
        """Test chat with reset=True clears the session history before the query."""
        from abstracts_explorer.web_ui.app import app
        from abstracts_explorer.web_ui.request_services import (
            _chat_sessions,
            _get_chat_session_state,
            _reset_rag_chat_local,
        )

        _reset_rag_chat_local()
        _chat_sessions.clear()
        state = _get_chat_session_state("reset-flag-session")
        state.history = ["old message"]

        with app.test_client() as client:
            with client.session_transaction() as sess:
                sess["_session_id"] = "reset-flag-session"

            with patch("abstracts_explorer.web_ui.request_services.get_rag_chat") as mock_get_rag:
                with patch("abstracts_explorer.web_ui.request_services.get_config") as mock_get_config:
                    mock_config = Mock()
                    mock_config.max_context_papers = 3
                    mock_get_config.return_value = mock_config

                    mock_rag = Mock()
                    mock_rag.message_history = ["new message"]
                    mock_rag.query_stream.return_value = self._stream(
                        {"response": "Test", "papers": [], "metadata": {}}
                    )
                    mock_get_rag.return_value = mock_rag

                    response = client.post(
                        "/api/chat",
                        json={"message": "Test", "reset": True},
                    )

        assert response.status_code == 200
        response.get_data(as_text=True)
        assert state.history == ["new message"]
        mock_rag.query_stream.assert_called_once()


class TestWebUIErrorHandlingDetails:
    """Test error handling paths (lines 287-288, 304-305)."""

    def test_chat_reset_exception_handling(self):
        """Test chat reset endpoint handles exceptions."""
        from abstracts_explorer.web_ui.app import app

        with app.test_client() as client:
            with patch(
                "abstracts_explorer.web_ui.request_services.reset_chat_history",
                side_effect=Exception("Reset failed"),
            ):
                response = client.post("/api/chat/reset")

        assert response.status_code == 500
        data = response.get_json()
        assert "error" in data
        assert "Something went wrong" in data["error"]

    def test_stats_endpoint_exception_handling(self):
        """Test stats endpoint handles exceptions (lines 304-305)."""
        from abstracts_explorer.web_ui.app import app

        with app.test_client() as client:
            with patch("abstracts_explorer.web_ui.request_services.get_database") as mock_get_db:
                mock_db = Mock()
                mock_db.get_stats.side_effect = Exception("Database error")
                mock_get_db.return_value = mock_db

                response = client.get("/api/stats")

                assert response.status_code == 500
                data = response.get_json()
                assert "error" in data
                assert "Something went wrong" in data["error"]


class TestWebUIGetPaperDetails:
    """Test get_paper endpoint (lines 219-227)."""

    def test_get_paper_with_authors_list(self):
        """Test that paper details include authors as list.

        DatabaseManager.get_paper_by_uid() already returns authors as a list
        (via _paper_to_dict), so the endpoint returns them as-is.
        """
        from abstracts_explorer.web_ui.app import app

        with app.test_client() as client:
            with patch("abstracts_explorer.web_ui.request_services.get_database") as mock_get_db:
                mock_db = Mock()

                # DatabaseManager.get_paper_by_uid returns authors already as a list
                paper_row = {
                    "uid": "test_uid_123",
                    "title": "Test Paper",
                    "abstract": "Test abstract",
                    "authors": ["Author 1", "Author 2"],
                    "session": "Poster Session 1",
                    "poster_position": "123",
                }
                mock_db.get_paper_by_uid.return_value = paper_row
                mock_get_db.return_value = mock_db

                # Use string UID (not integer ID)
                response = client.get("/api/paper/test_uid_123")

                assert response.status_code == 200
                data = response.get_json()

                # Verify authors are included as list (formatting done by DatabaseManager)
                assert "authors" in data
                assert data["authors"] == ["Author 1", "Author 2"]
                # Verify 'uid' field is present
                assert data["uid"] == "test_uid_123"


class TestWebUIStatsEndpoint:
    """Test stats endpoint details (line 319)."""

    def test_stats_returns_paper_count(self):
        """Test that stats endpoint returns paper count."""
        from abstracts_explorer.web_ui.app import app

        with app.test_client() as client:
            with patch("abstracts_explorer.web_ui.request_services.get_database") as mock_get_db:
                mock_db = Mock()
                mock_db.get_stats.return_value = {
                    "total_papers": 42,
                    "year": None,
                    "conference": None,
                }
                mock_get_db.return_value = mock_db

                response = client.get("/api/stats")

                assert response.status_code == 200
                data = response.get_json()

                assert "total_papers" in data
                assert data["total_papers"] == 42


class TestWebUISearchExceptionHandling:
    """Test search endpoint exception handling (line 195)."""

    def test_search_handles_database_exception(self):
        """Test that search endpoint handles database exceptions."""
        from abstracts_explorer.web_ui.app import app

        with app.test_client() as client:
            with patch("abstracts_explorer.web_ui.request_services.get_database") as mock_get_db:
                mock_db = Mock()
                mock_db.keyword_search.side_effect = Exception("Database connection failed")
                mock_db.get_paper_authors.return_value = []
                mock_get_db.return_value = mock_db

                response = client.post(
                    "/api/search",
                    json={"query": "test", "use_embeddings": False, "limit": 10},
                )

                assert response.status_code == 500
                data = response.get_json()
                assert "error" in data

    def test_search_handles_embeddings_exception(self):
        """Test that semantic search handles embeddings exceptions."""
        from abstracts_explorer.web_ui.app import app

        with app.test_client() as client:
            with patch("abstracts_explorer.web_ui.request_services.get_embeddings_manager") as mock_get_em:
                mock_em = Mock()
                mock_em.search_similar.side_effect = Exception("Embeddings error")
                mock_get_em.return_value = mock_em

                response = client.post(
                    "/api/search",
                    json={"query": "test", "use_embeddings": True, "limit": 10},
                )

                assert response.status_code == 500
                data = response.get_json()
                assert "error" in data

    def test_search_timeout_returns_friendly_504(self):
        """A semantic search backend timeout returns a friendly gateway timeout."""
        from abstracts_explorer.web_ui.app import app

        with app.test_client() as client:
            with patch("abstracts_explorer.web_ui.request_services.get_database") as mock_get_db:
                mock_db = Mock()
                mock_db.search.side_effect = httpx2.ReadTimeout("embedding backend timed out")
                mock_get_db.return_value = mock_db

                response = client.post(
                    "/api/search",
                    json={"query": "test", "use_embeddings": True, "limit": 10},
                )

                assert response.status_code == 504
                assert "took too long" in response.get_json()["error"]


class TestWebUIDatabaseNotFound:
    """Test database file not found handling for both local and URL databases."""

    def test_get_database_sqlite_url_not_found(self, tmp_path, monkeypatch):
        """Test that get_database works with SQLite database URL."""
        from abstracts_explorer.web_ui.app import app

        # Create a valid SQLite database
        db_path = tmp_path / "test.db"
        set_test_db(db_path)

        with app.test_client() as client:
            # Database will be created automatically, so /api/stats should work
            response = client.get("/api/stats")

            # Should succeed now that databases are auto-created
            assert response.status_code == 200
            data = response.get_json()
            assert "total_papers" in data

    def test_get_database_postgresql_url_connection_failed(self, monkeypatch):
        """Test that get_database uses fallback SQLite when PostgreSQL URL cannot connect."""
        from abstracts_explorer.web_ui.app import app
        from tests.conftest import get_env_test_path

        # Set invalid PostgreSQL URL (but no PAPER_DB, so it falls back to default SQLite)
        monkeypatch.setenv("DATABASE_URL", "postgresql://user:pass@nonexistent-host:5432/db")
        get_config(reload=True, env_path=get_env_test_path())

        with app.test_client() as client:
            # Try to access endpoint that uses database
            response = client.get("/api/stats")

            # Should succeed with fallback to SQLite (since PAPER_DB not set)
            # The config system falls back to default SQLite when DATABASE_URL doesn't work
            assert response.status_code == 200
            data = response.get_json()
            assert "total_papers" in data


class TestWebUIDatabaseModes:
    """Test database initialization with both local SQLite and database URL modes."""

    def test_get_database_with_sqlite_path(self, tmp_path):
        """Test that get_database works with local SQLite database path."""
        from abstracts_explorer.web_ui.app import app
        from abstracts_explorer.web_ui.request_services import get_database
        from abstracts_explorer.db import DatabaseManager

        # Create a real SQLite database
        db_path = tmp_path / "test.db"
        set_test_db(db_path)
        db = DatabaseManager()
        with db:
            db.create_tables()

        with app.test_client():
            with patch("abstracts_explorer.web_ui.request_services.get_config") as mock_get_config:
                mock_config = Mock()
                # Simulate PAPER_DB_PATH mode (legacy)
                mock_config.paper_db_path = str(db_path)
                mock_config.database_url = f"sqlite:///{str(db_path)}"
                mock_get_config.return_value = mock_config

                # Access database within app context
                with app.app_context():
                    database = get_database()

                    # Verify database is connected and functional
                    assert database is not None
                    assert database.database_url == f"sqlite:///{str(db_path)}"

                    # Verify we can query the database
                    count = database.get_paper_count()
                    assert count == 0  # Empty database

    def test_get_database_with_sqlite_url(self, tmp_path):
        """Test that get_database works with SQLite database URL (converted from path)."""
        from abstracts_explorer.web_ui.app import app
        from abstracts_explorer.web_ui.request_services import get_database
        from abstracts_explorer.db import DatabaseManager

        # Create a real SQLite database
        db_path = tmp_path / "test.db"
        set_test_db(db_path)
        db = DatabaseManager()
        with db:
            db.create_tables()

        with app.test_client():
            with patch("abstracts_explorer.web_ui.request_services.get_config") as mock_get_config:
                mock_config = Mock()
                # Simulate DATABASE_URL with SQLite
                mock_config.paper_db_path = ""  # Not used when DATABASE_URL is set
                mock_config.database_url = f"sqlite:///{str(db_path)}"
                mock_get_config.return_value = mock_config

                # Access database within app context
                with app.app_context():
                    database = get_database()

                    # Verify database is connected and functional
                    assert database is not None
                    assert database.database_url == f"sqlite:///{str(db_path)}"

                    # Verify we can query the database
                    count = database.get_paper_count()
                    assert count == 0  # Empty database

    def test_stats_endpoint_with_sqlite_database(self, tmp_path):
        """Test that stats endpoint works with local SQLite database."""
        from abstracts_explorer.web_ui.app import app
        from abstracts_explorer.db import DatabaseManager
        from abstracts_explorer.plugin import LightweightPaper

        # Create a real SQLite database with test data
        db_path = tmp_path / "test.db"
        set_test_db(db_path)
        db = DatabaseManager()
        with db:
            db.create_tables()
            # Add test papers
            paper = LightweightPaper(
                title="Test Paper",
                authors=["Author 1"],
                abstract="Test abstract",
                session="Session 1",
                poster_position="P1",
                year=2025,
                conference="Test",
            )
            db.add_paper(paper)

        with app.test_client() as client:
            with patch("abstracts_explorer.web_ui.request_services.get_config") as mock_get_config:
                mock_config = Mock()
                mock_config.database_url = f"sqlite:///{str(db_path)}"
                mock_config.embedding_db_path = "chroma_db"
                mock_config.collection_name = "papers"
                mock_get_config.return_value = mock_config

                response = client.get("/api/stats")

                assert response.status_code == 200
                data = response.get_json()
                assert "total_papers" in data
                assert data["total_papers"] == 1


class TestWebUIChatExceptionLines:
    """Test specific exception handling lines in chat endpoint."""

    def test_chat_exception_returns_500(self):
        """Test that chat exceptions return 500 with error message (lines 269-270)."""
        from abstracts_explorer.web_ui.app import app

        with app.test_client() as client:
            with patch("abstracts_explorer.web_ui.request_services.get_rag_chat") as mock_get_rag:
                with patch("abstracts_explorer.web_ui.request_services.get_config") as mock_get_config:
                    mock_config = Mock()
                    mock_config.max_context_papers = 3
                    mock_get_config.return_value = mock_config

                    mock_rag = Mock()
                    mock_rag.query_stream.side_effect = Exception("RAG system error")
                    mock_get_rag.return_value = mock_rag

                    response = client.post(
                        "/api/chat",
                        json={"message": "test"},
                    )

                    assert response.status_code == 200
                    events = parse_sse_payloads(response.get_data(as_text=True))
                    assert events[-1][0] == "error"
                    assert "could not be completed" in events[-1][1]["message"]

    def test_chat_timeout_returns_friendly_504(self):
        """A RAG backend timeout returns a friendly gateway timeout."""
        from abstracts_explorer.web_ui.app import app

        with app.test_client() as client:
            with patch("abstracts_explorer.web_ui.request_services.get_rag_chat") as mock_get_rag:
                with patch("abstracts_explorer.web_ui.request_services.get_config") as mock_get_config:
                    mock_config = Mock()
                    mock_config.max_context_papers = 3
                    mock_get_config.return_value = mock_config

                    mock_rag = Mock()
                    mock_rag.query_stream.side_effect = httpx2.ReadTimeout("backend timed out")
                    mock_get_rag.return_value = mock_rag

                    response = client.post(
                        "/api/chat",
                        json={"message": "test"},
                    )

                    assert response.status_code == 200
                    events = parse_sse_payloads(response.get_data(as_text=True))
                    assert events[-1][0] == "error"
                    assert "could not be completed" in events[-1][1]["message"]

    def test_chat_response_too_long_preserves_friendly_message(self):
        """A response-too-long error keeps its actionable message."""
        from abstracts_explorer.rag.constants import RAG_RESPONSE_TOO_LONG_MESSAGE
        from abstracts_explorer.web_ui.app import app

        with app.test_client() as client:
            with patch("abstracts_explorer.web_ui.request_services.get_rag_chat") as mock_get_rag:
                with patch("abstracts_explorer.web_ui.request_services.get_config") as mock_get_config:
                    mock_config = Mock()
                    mock_config.max_context_papers = 3
                    mock_get_config.return_value = mock_config

                    mock_rag = Mock()
                    mock_rag.query_stream.return_value = [
                        {
                            "event": "error",
                            "code": "response_too_long",
                            "message": RAG_RESPONSE_TOO_LONG_MESSAGE,
                        }
                    ]
                    mock_get_rag.return_value = mock_rag

                    response = client.post(
                        "/api/chat",
                        json={"message": "test"},
                    )

                    assert response.status_code == 200
                    events = parse_sse_payloads(response.get_data(as_text=True))
                    assert events[-1][0] == "error"
                    assert events[-1][1]["message"] == RAG_RESPONSE_TOO_LONG_MESSAGE


class TestWebUIGetPaperException:
    """Test get_paper exception handling."""

    def test_get_paper_not_found_returns_404(self):
        """Test that missing paper returns 404."""
        from abstracts_explorer.web_ui.app import app

        with app.test_client() as client:
            with patch("abstracts_explorer.web_ui.request_services.get_database") as mock_get_db:
                mock_db = Mock()
                mock_db.get_paper_by_uid.return_value = None  # Paper not found
                mock_get_db.return_value = mock_db

                response = client.get("/api/paper/999")

                assert response.status_code == 404
                data = response.get_json()
                assert "error" in data
                assert "not found" in data["error"].lower()

    def test_get_paper_database_error_returns_500(self):
        """Test that database exceptions return 500."""
        from abstracts_explorer.web_ui.app import app

        with app.test_client() as client:
            with patch("abstracts_explorer.web_ui.request_services.get_database") as mock_get_db:
                mock_db = Mock()
                # Simulate a database exception
                mock_db.get_paper_by_uid.side_effect = RuntimeError("Database connection lost")
                mock_get_db.return_value = mock_db

                response = client.get("/api/paper/1")

                assert response.status_code == 500
                data = response.get_json()
                assert "error" in data


class TestWebUIStatsExceptionHandling:
    """Test stats endpoint exception handling more thoroughly."""

    def test_stats_paper_count_calculation(self):
        """Test that stats correctly calls get_stats (line 319)."""
        from abstracts_explorer.web_ui.app import app

        with app.test_client() as client:
            with patch("abstracts_explorer.web_ui.request_services.get_database") as mock_get_db:
                mock_db = Mock()
                mock_db.get_stats.return_value = {
                    "total_papers": 100,
                    "year": None,
                    "conference": None,
                }
                mock_get_db.return_value = mock_db

                response = client.get("/api/stats")

                assert response.status_code == 200
                data = response.get_json()
                assert data["total_papers"] == 100

                # Verify get_stats was actually called
                mock_db.get_stats.assert_called_once()


class TestWebUIRunServer:
    """Test run_server function with Waitress production server."""

    def test_run_server_starts_waitress_server(self):
        """Test that run_server starts Waitress server by default."""
        from abstracts_explorer.web_ui import run_server

        with patch("abstracts_explorer.web_ui.app.os.path.exists", return_value=True):
            with patch("abstracts_explorer.web_ui.request_services.get_config") as mock_config:
                mock_cfg = Mock()
                mock_cfg.paper_db_path = "/some/path/test.db"
                mock_cfg.embedding_db_path = "/some/path/chroma_db"
                mock_cfg.web_ui_threads = 6
                mock_config.return_value = mock_cfg

                # Mock Waitress serve with timeout
                with (
                    patch("waitress.serve") as mock_serve,
                    patch("abstracts_explorer.web_ui.app.services.start_chat_history_cleanup") as mock_cleanup,
                    patch("abstracts_explorer.web_ui.app.warm_up") as mock_warm_up,
                ):
                    mock_serve.side_effect = KeyboardInterrupt()  # Simulate server stop

                    with pytest.raises(KeyboardInterrupt):
                        run_server(host="127.0.0.1", port=5000, debug=False)

                    mock_cleanup.assert_called_once()
                    mock_warm_up.assert_called_once()
                    # Verify Waitress serve was called with correct parameters
                    mock_serve.assert_called_once()
                    call_args = mock_serve.call_args
                    assert call_args[1]["host"] == "127.0.0.1"
                    assert call_args[1]["port"] == 5000

    def test_run_server_with_debug_mode(self):
        """Test run_server with debug=True uses Waitress with debug enabled."""
        from abstracts_explorer.web_ui import run_server, app

        with patch("abstracts_explorer.web_ui.app.os.path.exists", return_value=True):
            with patch("abstracts_explorer.web_ui.request_services.get_config") as mock_config:
                mock_cfg = Mock()
                mock_cfg.paper_db_path = "/some/path/test.db"
                mock_cfg.embedding_db_path = "/some/path/chroma_db"
                mock_cfg.web_ui_threads = 6
                mock_config.return_value = mock_cfg

                # Mock Waitress serve with timeout (debug mode now works with Waitress)
                with (
                    patch("waitress.serve") as mock_serve,
                    patch("abstracts_explorer.web_ui.app.warm_up"),
                ):
                    mock_serve.side_effect = KeyboardInterrupt()  # Simulate server stop

                    with pytest.raises(KeyboardInterrupt):
                        run_server(host="0.0.0.0", port=8080, debug=True)

                    # Verify Waitress was called (debug mode works with production server)
                    mock_serve.assert_called_once()
                    call_args = mock_serve.call_args
                    assert call_args[1]["host"] == "0.0.0.0"
                    assert call_args[1]["port"] == 8080
                    # Debug mode is intentionally disabled on non-loopback binds
                    assert not app.debug

    def test_run_server_database_not_found(self, caplog):
        """Test that run_server raises FileNotFoundError when database doesn't exist."""
        from abstracts_explorer.web_ui import run_server

        # Set non-existent database path
        nonexistent_path = "/nonexistent/test.db"
        set_test_db(nonexistent_path)

        with patch("abstracts_explorer.web_ui.app.os.path.exists", return_value=False):
            with pytest.raises(FileNotFoundError) as exc_info:
                run_server(host="127.0.0.1", port=5000, debug=False)

            # Verify error message includes database filename (platform-independent check)
            # On Unix: "/nonexistent/test.db", on Windows: "D:\nonexistent\test.db"
            assert "test.db" in str(exc_info.value)

        # Verify a helpful error message was logged
        assert "Database not found" in caplog.text
        assert "abstracts-explorer data download" in caplog.text
        assert "embeddings create" in caplog.text

    def test_run_server_registers_sigterm_handler(self):
        """Test that run_server registers a SIGTERM handler for graceful shutdown."""
        import signal as signal_module
        from abstracts_explorer.web_ui import run_server

        with patch("abstracts_explorer.web_ui.app.os.path.exists", return_value=True):
            with patch("abstracts_explorer.web_ui.request_services.get_config") as mock_config:
                mock_cfg = Mock()
                mock_cfg.paper_db_path = "/some/path/test.db"
                mock_cfg.embedding_db_path = "/some/path/chroma_db"
                mock_cfg.web_ui_threads = 6
                mock_config.return_value = mock_cfg

                sigterm_handler = None

                def capture_signal(signum, handler):
                    nonlocal sigterm_handler
                    if signum == signal_module.SIGTERM:
                        sigterm_handler = handler

                with patch("abstracts_explorer.web_ui.app.signal.signal", side_effect=capture_signal):
                    with (
                        patch("waitress.serve") as mock_serve,
                        patch("abstracts_explorer.web_ui.app.warm_up"),
                        patch("abstracts_explorer.web_ui.app._migrate_schema"),
                    ):
                        mock_serve.side_effect = KeyboardInterrupt()

                        with pytest.raises(KeyboardInterrupt):
                            run_server(host="127.0.0.1", port=5000)

                # Verify a SIGTERM handler was registered
                assert sigterm_handler is not None, "SIGTERM handler was not registered"
                # Verify the handler raises SystemExit(0) when called
                with pytest.raises(SystemExit) as exc_info:
                    sigterm_handler(signal_module.SIGTERM, None)
                assert exc_info.value.code == 0


class TestPortConflictDetection:
    """Test detection of an already-bound web UI port."""

    @pytest.fixture(autouse=True)
    def _stub_server_preparation(self):
        """Keep run_server tests from touching the real database or Chroma store."""
        with (
            patch("abstracts_explorer.web_ui.app.warm_up"),
            patch("abstracts_explorer.web_ui.app._ensure_secret_key"),
            patch("abstracts_explorer.web_ui.app.init_profiling"),
        ):
            yield

    def test_port_in_use_returns_true_for_bound_port(self):
        """A listening socket on the probe host is detected as in use."""
        import socket

        from abstracts_explorer.web_ui.app import _port_in_use

        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
            sock.bind(("127.0.0.1", 0))
            sock.listen(1)
            port = sock.getsockname()[1]
            assert _port_in_use("127.0.0.1", port) is True

    def test_port_in_use_returns_false_for_free_port(self):
        """A closed port is reported as free."""
        import socket

        from abstracts_explorer.web_ui.app import _port_in_use

        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
            sock.bind(("127.0.0.1", 0))
            port = sock.getsockname()[1]
        assert _port_in_use("127.0.0.1", port) is False

    def test_run_server_warns_on_port_conflict(self, caplog):
        """run_server warns with an AirPlay hint when the port is already bound."""
        from abstracts_explorer.web_ui import run_server

        with (
            patch("abstracts_explorer.web_ui.app.os.path.exists", return_value=True),
            patch("abstracts_explorer.web_ui.app._port_in_use", return_value=True),
            patch("abstracts_explorer.web_ui.app._migrate_schema"),
            patch("abstracts_explorer.web_ui.request_services.get_config") as mock_config,
        ):
            mock_cfg = Mock()
            mock_cfg.database_url = "sqlite:////some/path/test.db"
            mock_cfg.embedding_db_path = "/some/path/chroma_db"
            mock_cfg.web_ui_threads = 6
            mock_config.return_value = mock_cfg

            with patch("waitress.serve", side_effect=KeyboardInterrupt()):
                with pytest.raises(KeyboardInterrupt):
                    run_server(host="127.0.0.1", port=5000)

        assert "already in use" in caplog.text
        assert "AirPlay" in caplog.text

    def test_run_server_reports_bind_failure_with_hint(self):
        """A bind failure is converted into an actionable ValueError."""
        from abstracts_explorer.web_ui import run_server

        with (
            patch("abstracts_explorer.web_ui.app.os.path.exists", return_value=True),
            patch("abstracts_explorer.web_ui.app._port_in_use", return_value=False),
            patch("abstracts_explorer.web_ui.app._migrate_schema"),
            patch("abstracts_explorer.web_ui.request_services.get_config") as mock_config,
        ):
            mock_cfg = Mock()
            mock_cfg.database_url = "sqlite:////some/path/test.db"
            mock_cfg.embedding_db_path = "/some/path/chroma_db"
            mock_cfg.web_ui_threads = 6
            mock_config.return_value = mock_cfg

            with patch("waitress.serve", side_effect=OSError("Address already in use")):
                with pytest.raises(ValueError, match="already in use"):
                    run_server(host="127.0.0.1", port=5000)


class TestConferencePluginMapping:
    """Test conference name to plugin name mapping in download endpoint."""

    def test_ml4ps_conference_name_maps_to_plugin(self):
        """Test that 'ML4PS' conference name correctly maps to 'ml4ps' plugin."""
        from abstracts_explorer.plugins import get_plugin, list_plugins

        # Get all plugins and build mapping
        plugins = list_plugins()
        conference_to_plugin = {}
        for plugin_info in plugins:
            conf_name = plugin_info.get("conference_name")
            plug_name = plugin_info.get("name")
            if conf_name and plug_name:
                conference_to_plugin[conf_name] = plug_name

        # Verify ML4PS maps to ml4ps
        assert "ML4PS" in conference_to_plugin
        assert conference_to_plugin["ML4PS"] == "ml4ps"

        # Verify we can get the plugin
        plugin_name = conference_to_plugin["ML4PS"]
        plugin = get_plugin(plugin_name)
        assert plugin is not None
        assert plugin.plugin_name == "ml4ps"

    def test_all_conferences_map_to_plugins(self):
        """Test that all conference names can be mapped to valid plugins."""
        from abstracts_explorer.plugins import get_plugin, list_plugins

        # Get all plugins
        plugins = list_plugins()

        # Build mapping and verify each conference has a valid plugin
        for plugin_info in plugins:
            conf_name = plugin_info.get("conference_name")
            plug_name = plugin_info.get("name")

            if conf_name and plug_name:
                # Verify we can get the plugin
                plugin = get_plugin(plug_name)
                assert plugin is not None, f"Plugin '{plug_name}' for conference '{conf_name}' not found"

                # Verify conference name and plugin name match
                assert plugin.conference_name == conf_name


class TestServerInitialization:
    """Test server initialization with production and development modes."""

    @pytest.fixture(autouse=True)
    def _stub_server_preparation(self):
        """Keep run_server tests from touching the real database or Chroma store."""
        with (
            patch("abstracts_explorer.web_ui.app.warm_up"),
            patch("abstracts_explorer.web_ui.app._ensure_secret_key"),
            patch("abstracts_explorer.web_ui.app.init_profiling"),
        ):
            yield

    def test_run_server_with_waitress_available(self, tmp_path):
        """Test that run_server uses Waitress by default when available."""
        from abstracts_explorer.web_ui.app import run_server
        from abstracts_explorer.db import DatabaseManager

        # Create a test database
        db_path = tmp_path / "test.db"
        set_test_db(db_path)
        db = DatabaseManager()
        with db:
            db.create_tables()

        # Mock Waitress serve - need to patch the import inside the function
        with patch("waitress.serve") as mock_serve:
            mock_serve.side_effect = KeyboardInterrupt()  # Simulate Ctrl+C

            with pytest.raises(KeyboardInterrupt):
                run_server(host="127.0.0.1", port=5000, debug=False, dev=False)

            # Verify Waitress was called
            mock_serve.assert_called_once()
            call_args = mock_serve.call_args
            assert call_args[1]["host"] == "127.0.0.1"
            assert call_args[1]["port"] == 5000

    def test_run_server_with_dev_flag(self, tmp_path):
        """Test that run_server uses Flask dev server when dev=True."""
        from abstracts_explorer.web_ui.app import run_server, app
        from abstracts_explorer.db import DatabaseManager

        # Create a test database
        db_path = tmp_path / "test.db"
        set_test_db(db_path)
        db = DatabaseManager()
        with db:
            db.create_tables()

        # Mock config to use our test database
        with patch("abstracts_explorer.web_ui.request_services.get_config") as mock_config:
            mock_config.return_value = Mock(
                database_url=f"sqlite:///{str(db_path)}", embedding_db_path="chroma_db", web_ui_threads=6
            )

            # Mock app.run
            with patch.object(app, "run") as mock_run:
                mock_run.side_effect = KeyboardInterrupt()  # Simulate Ctrl+C

                with pytest.raises(KeyboardInterrupt):
                    run_server(host="127.0.0.1", port=5000, debug=False, dev=True)

                # Verify Flask dev server was called
                mock_run.assert_called_once_with(host="127.0.0.1", port=5000, debug=False)

    def test_run_server_with_debug_flag(self, tmp_path):
        """Test that run_server uses Waitress with debug enabled when debug=True."""
        from abstracts_explorer.web_ui.app import run_server, app
        from abstracts_explorer.db import DatabaseManager

        # Create a test database
        db_path = tmp_path / "test.db"
        set_test_db(db_path)
        db = DatabaseManager()
        with db:
            db.create_tables()

        # Mock config to use our test database
        with patch("abstracts_explorer.web_ui.request_services.get_config") as mock_config:
            mock_config.return_value = Mock(
                database_url=f"sqlite:///{str(db_path)}", embedding_db_path="chroma_db", web_ui_threads=6
            )

            # Mock Waitress serve (debug mode now works with Waitress)
            with patch("waitress.serve") as mock_serve:
                mock_serve.side_effect = KeyboardInterrupt()  # Simulate Ctrl+C

                with pytest.raises(KeyboardInterrupt):
                    run_server(host="127.0.0.1", port=5000, debug=True, dev=False)

                # Verify Waitress was called (debug mode works with production server)
                mock_serve.assert_called_once()
                call_args = mock_serve.call_args
                assert call_args[1]["host"] == "127.0.0.1"
                assert call_args[1]["port"] == 5000
                # Verify Flask debug flag was set
                assert app.debug

    def test_run_server_waitress_not_available(self, tmp_path):
        """Test that run_server falls back to Flask when Waitress is not available."""
        from abstracts_explorer.web_ui.app import run_server, app
        from abstracts_explorer.db import DatabaseManager

        # Create a test database
        db_path = tmp_path / "test.db"
        set_test_db(db_path)
        db = DatabaseManager()
        with db:
            db.create_tables()

        # Mock config to use our test database
        with patch("abstracts_explorer.web_ui.request_services.get_config") as mock_config:
            mock_config.return_value = Mock(
                database_url=f"sqlite:///{str(db_path)}", embedding_db_path="chroma_db", web_ui_threads=6
            )

            # Mock waitress import to fail
            import builtins

            real_import = builtins.__import__

            def mock_import(name, *args, **kwargs):
                if name == "waitress":
                    raise ImportError("Waitress not installed")
                return real_import(name, *args, **kwargs)

            # Mock app.run
            with patch.object(app, "run") as mock_run:
                mock_run.side_effect = KeyboardInterrupt()

                with patch("builtins.__import__", side_effect=mock_import):
                    with pytest.raises(KeyboardInterrupt):
                        run_server(host="127.0.0.1", port=5000, debug=False, dev=False)

                # Verify Flask was called as fallback
                mock_run.assert_called_once_with(host="127.0.0.1", port=5000, debug=False)

    def test_run_server_missing_database(self, tmp_path):
        """Test that run_server raises FileNotFoundError when database is missing."""
        from abstracts_explorer.web_ui.app import run_server

        # Use a non-existent database path
        db_path = tmp_path / "nonexistent.db"
        set_test_db(db_path)

        # Should raise FileNotFoundError
        with pytest.raises(FileNotFoundError, match="Database not found"):
            run_server(host="127.0.0.1", port=5000)

    def test_run_server_default_threads(self, tmp_path):
        """Test that run_server uses the config default of 6 threads."""
        from abstracts_explorer.web_ui.app import run_server
        from abstracts_explorer.db import DatabaseManager

        db_path = tmp_path / "test.db"
        set_test_db(db_path)
        db = DatabaseManager()
        with db:
            db.create_tables()

        with patch("waitress.serve") as mock_serve:
            mock_serve.side_effect = KeyboardInterrupt()

            with pytest.raises(KeyboardInterrupt):
                run_server(host="127.0.0.1", port=5000)

            mock_serve.assert_called_once()
            call_args = mock_serve.call_args
            assert call_args[1]["threads"] == 6

    def test_run_server_threads_from_config(self, tmp_path, monkeypatch):
        """Test that run_server uses WEB_UI_THREADS when threads is omitted."""
        from abstracts_explorer.web_ui.app import run_server
        from abstracts_explorer.db import DatabaseManager

        db_path = tmp_path / "test.db"
        set_test_db(db_path)
        db = DatabaseManager()
        with db:
            db.create_tables()

        monkeypatch.setattr(get_config(), "web_ui_threads", 9)

        with patch("waitress.serve") as mock_serve:
            mock_serve.side_effect = KeyboardInterrupt()

            with pytest.raises(KeyboardInterrupt):
                run_server(host="127.0.0.1", port=5000)

            mock_serve.assert_called_once()
            call_args = mock_serve.call_args
            assert call_args[1]["threads"] == 9

    def test_run_server_custom_threads(self, tmp_path):
        """Test that run_server forwards a custom threads value to waitress.serve."""
        from abstracts_explorer.web_ui.app import run_server
        from abstracts_explorer.db import DatabaseManager

        db_path = tmp_path / "test.db"
        set_test_db(db_path)
        db = DatabaseManager()
        with db:
            db.create_tables()

        with patch("waitress.serve") as mock_serve:
            mock_serve.side_effect = KeyboardInterrupt()

            with pytest.raises(KeyboardInterrupt):
                run_server(host="127.0.0.1", port=5000, threads=12)

            mock_serve.assert_called_once()
            call_args = mock_serve.call_args
            assert call_args[1]["threads"] == 12

    def test_run_server_invalid_threads_raises_value_error(self, tmp_path):
        """Test that run_server raises ValueError when threads < 1."""
        from abstracts_explorer.web_ui.app import run_server

        db_path = tmp_path / "test.db"
        set_test_db(db_path)

        with pytest.raises(ValueError, match="threads must be >= 1"):
            run_server(host="127.0.0.1", port=5000, threads=0)

        with pytest.raises(ValueError, match="threads must be >= 1"):
            run_server(host="127.0.0.1", port=5000, threads=-5)

    """Test clustering endpoints and caching functionality."""

    def test_clustering_colors_defined_in_javascript(self):
        """Test that the clustering visualization JavaScript has explicit color definitions."""
        # Read the JavaScript file
        # Check constants file for PLOTLY_COLORS
        constants_path = (
            Path(__file__).parent.parent
            / "src"
            / "abstracts_explorer"
            / "web_ui"
            / "static"
            / "modules"
            / "utils"
            / "constants.ts"
        )
        with open(constants_path, "r", encoding="utf-8") as f:
            constants_content = f.read()

        # Check that Plotly colors are defined (using constant naming convention)
        assert "PLOTLY_COLORS" in constants_content, "Plotly colors should be explicitly defined in constants.ts"

        # Check clustering module for color assignment
        clustering_path = (
            Path(__file__).parent.parent
            / "src"
            / "abstracts_explorer"
            / "web_ui"
            / "static"
            / "modules"
            / "clustering.ts"
        )
        with open(clustering_path, "r", encoding="utf-8") as f:
            clustering_content = f.read()

        # Check that colors are explicitly assigned to markers
        assert "color: clusterColor" in clustering_content, "Cluster color should be explicitly assigned to markers"

        # Verify the Plotly Dark24 and Light24 color palettes are present
        # Check a few representative colors from both palettes
        dark24_sample_colors = ["#2E91E5", "#E15F99", "#1CA71C", "#FB0D0D"]
        light24_sample_colors = ["#83BCFF", "#FFC3E0", "#8DFFB7", "#FF8F8F"]

        for color in dark24_sample_colors + light24_sample_colors:
            assert color in constants_content, f"Plotly color {color} should be in the constants.js"

    def test_compute_clusters_creates_tables_on_first_connection(self, tmp_path):
        """Test that create_tables is called when connecting to database."""
        from abstracts_explorer.web_ui.app import app
        from abstracts_explorer.web_ui.request_services import get_database
        from abstracts_explorer.db import DatabaseManager
        from abstracts_explorer.plugin import LightweightPaper

        # Create a database with only old tables (simulate migration scenario)
        db_path = tmp_path / "test.db"
        set_test_db(db_path)
        db = DatabaseManager()
        with db:
            db.create_tables()
            # Add a test paper
            paper = LightweightPaper(
                title="Test Paper",
                authors=["Test Author"],
                abstract="Test abstract",
                session="Session 1",
                poster_position="P1",
                year=2025,
                conference="Test",
            )
            db.add_paper(paper)

        # Now test that get_database calls create_tables
        with app.test_client():
            with patch("abstracts_explorer.web_ui.request_services.get_config") as mock_config:
                mock_config.return_value = Mock(
                    database_url=f"sqlite:///{str(db_path)}", embedding_db_path="chroma_db", collection_name="papers"
                )

                # Mock create_tables to verify it's called
                with patch.object(DatabaseManager, "create_tables") as mock_create_tables:
                    # Access an endpoint that uses get_database
                    with app.app_context():
                        db = get_database()
                        # Verify create_tables was called
                        mock_create_tables.assert_called_once()

    def test_compute_clusters_returns_error_without_embeddings(self):
        """Test that compute_clusters returns error when embeddings manager fails."""
        from abstracts_explorer.web_ui.app import app

        with app.test_client() as client:
            with patch("abstracts_explorer.web_ui.request_services.get_embeddings_manager") as mock_get_em:
                with patch("abstracts_explorer.web_ui.request_services.get_database") as mock_get_db:
                    with patch("abstracts_explorer.web_ui.request_services.get_config") as mock_config:
                        mock_config.return_value = Mock(embedding_model="test-model")
                        mock_get_db.return_value = Mock()
                        mock_em = Mock()
                        mock_em.collection = None
                        mock_get_em.return_value = mock_em

                        response = client.post("/api/clusters", json={"reduction_method": "pca", "n_components": 2})

                    assert response.status_code == 500
                    data = response.get_json()
                    assert "error" in data


class TestSessionScopedChatHistory:
    """Regression tests for per-session chat history.

    RAG chat instances are created per request so their async HTTP clients are
    never reused across Waitress worker threads.  Only conversation history is
    retained per browser session.
    """

    @staticmethod
    def _make_chat_factory():
        chats = []

        def factory(*args, message_history=None, **kwargs):
            chat = Mock()
            chat.message_history = list(message_history or [])
            chats.append(chat)
            return chat

        return chats, factory

    def test_same_session_gets_new_chat_but_keeps_history(self):
        """Each request gets a new chat while the session history is preserved."""
        from abstracts_explorer.web_ui.app import app
        from abstracts_explorer.web_ui.request_services import (
            _chat_sessions,
            _reset_rag_chat_local,
            chat_session,
        )

        _reset_rag_chat_local()
        _chat_sessions.clear()

        mock_config = Mock()
        mock_config.llm_backend_url = "http://localhost"
        mock_config.chat_model = "test"
        chats, factory = self._make_chat_factory()

        with (
            patch("abstracts_explorer.web_ui.request_services.RAGManager", side_effect=factory),
            patch("abstracts_explorer.web_ui.request_services.get_database"),
            patch("abstracts_explorer.web_ui.request_services.get_embeddings_manager"),
            patch("abstracts_explorer.web_ui.request_services.get_config", return_value=mock_config),
        ):
            with app.test_request_context():
                from flask import session as flask_session

                flask_session["_session_id"] = "same-session"

                with chat_session() as first:
                    assert first.message_history == []
                    first.message_history = ["assistant"]

                with chat_session() as second:
                    assert second.message_history == ["assistant"]
                    second.message_history = ["assistant", "user"]

        assert len(chats) == 2
        assert chats[0] is not chats[1]
        assert _chat_sessions["same-session"].history == ["assistant", "user"]

    def test_citation_registry_is_shared_between_requests(self):
        """Citation numbers persist across requests and reset with the chat."""
        from abstracts_explorer.web_ui.app import app
        from abstracts_explorer.web_ui.request_services import (
            _chat_sessions,
            _reset_rag_chat_local,
            chat_session,
        )

        _reset_rag_chat_local()
        _chat_sessions.clear()

        mock_config = Mock()
        mock_config.llm_backend_url = "http://localhost"
        mock_config.chat_model = "test"

        def factory(*args, message_history=None, citation_registry=None, **kwargs):
            chat = Mock()
            chat.message_history = list(message_history or [])
            chat.citation_registry = citation_registry
            return chat

        with (
            patch("abstracts_explorer.web_ui.request_services.RAGManager", side_effect=factory),
            patch("abstracts_explorer.web_ui.request_services.get_database"),
            patch("abstracts_explorer.web_ui.request_services.get_embeddings_manager"),
            patch("abstracts_explorer.web_ui.request_services.get_config", return_value=mock_config),
        ):
            with app.test_request_context():
                from flask import session as flask_session

                flask_session["_session_id"] = "citations-session"

                with chat_session() as first:
                    first.citation_registry.register("search_papers", {"papers": [{"uid": "a", "title": "Paper A"}]})

                with chat_session() as second:
                    assert [paper["uid"] for paper in second.citation_registry.papers] == ["a"]

                with chat_session(reset=True) as third:
                    assert third.citation_registry.papers == []

        assert _chat_sessions["citations-session"].citations.papers == []

    def test_different_sessions_get_isolated_history(self):
        """Two distinct sessions must not see each other's messages."""
        from abstracts_explorer.web_ui.app import app
        from abstracts_explorer.web_ui.request_services import (
            _chat_sessions,
            _reset_rag_chat_local,
            chat_session,
        )

        _reset_rag_chat_local()
        _chat_sessions.clear()

        mock_config = Mock()
        mock_config.llm_backend_url = "http://localhost"
        mock_config.chat_model = "test"
        _, factory = self._make_chat_factory()

        with (
            patch("abstracts_explorer.web_ui.request_services.RAGManager", side_effect=factory),
            patch("abstracts_explorer.web_ui.request_services.get_database"),
            patch("abstracts_explorer.web_ui.request_services.get_embeddings_manager"),
            patch("abstracts_explorer.web_ui.request_services.get_config", return_value=mock_config),
        ):
            with app.test_request_context():
                from flask import session as flask_session

                flask_session["_session_id"] = "session-a"
                with chat_session() as chat:
                    assert chat.message_history == []
                    chat.message_history = ["from-a"]

            with app.test_request_context():
                from flask import session as flask_session

                flask_session["_session_id"] = "session-b"
                with chat_session() as chat:
                    assert chat.message_history == []
                    chat.message_history = ["from-b"]

            with app.test_request_context():
                from flask import session as flask_session

                flask_session["_session_id"] = "session-a"
                with chat_session() as chat:
                    assert chat.message_history == ["from-a"]

        assert _chat_sessions["session-a"].history == ["from-a"]
        assert _chat_sessions["session-b"].history == ["from-b"]

    def test_expired_chat_history_is_replaced(self):
        """A session idle longer than the TTL starts with an empty history."""
        import time

        from abstracts_explorer.web_ui.request_services import (
            _chat_sessions,
            _get_chat_session_state,
        )

        _chat_sessions.clear()
        with patch(
            "abstracts_explorer.web_ui.request_services.get_config",
            return_value=Mock(chat_history_ttl=3600),
        ):
            state = _get_chat_session_state("expired-session")
            state.history = ["old"]
            state.last_used = time.monotonic() - 3601

            refreshed = _get_chat_session_state("expired-session")

        assert refreshed is not state
        assert refreshed.history == []

    def test_active_chat_history_is_retained(self):
        """A recently used session keeps its history."""
        import time

        from abstracts_explorer.web_ui.request_services import (
            _chat_sessions,
            _get_chat_session_state,
        )

        _chat_sessions.clear()
        with patch(
            "abstracts_explorer.web_ui.request_services.get_config",
            return_value=Mock(chat_history_ttl=3600),
        ):
            state = _get_chat_session_state("active-session")
            state.history = ["keep"]
            state.last_used = time.monotonic() - 10

            refreshed = _get_chat_session_state("active-session")

        assert refreshed is state
        assert refreshed.history == ["keep"]

    def test_purge_expired_chat_sessions_removes_only_stale(self):
        """The purger removes only sessions older than the TTL."""
        from abstracts_explorer.web_ui.request_services import (
            _ChatSessionState,
            _chat_sessions,
            _purge_expired_chat_sessions,
        )

        _chat_sessions.clear()
        _chat_sessions["old"] = _ChatSessionState(history=["old"], last_used=100.0)
        _chat_sessions["new"] = _ChatSessionState(history=["new"], last_used=900.0)

        removed = _purge_expired_chat_sessions(now=1000.0, ttl_seconds=500)

        assert removed == 1
        assert "old" not in _chat_sessions
        assert "new" in _chat_sessions

    def test_chat_history_cleanup_thread_starts_and_stops(self, monkeypatch):
        """The background cleaner can be started, runs sweeps, and stops."""
        import time

        import abstracts_explorer.web_ui.request_services as services

        services.stop_chat_history_cleanup()
        calls = []
        monkeypatch.setattr(services, "CHAT_HISTORY_SWEEP_INTERVAL_SECONDS", 0.01)
        monkeypatch.setattr(services, "_purge_expired_chat_sessions", lambda: calls.append(1))

        try:
            services.start_chat_history_cleanup()
            services.start_chat_history_cleanup()

            deadline = time.monotonic() + 2
            while not calls and time.monotonic() < deadline:
                time.sleep(0.01)

            assert calls, "cleanup thread did not run a sweep"
        finally:
            services.stop_chat_history_cleanup()

    def test_session_id_generated_on_first_request(self):
        """_session_id should be auto-generated when absent from session."""
        from abstracts_explorer.web_ui.app import app
        from abstracts_explorer.web_ui.request_services import _get_session_id

        with app.test_request_context():
            from flask import session as flask_session

            assert "_session_id" not in flask_session
            sid1 = _get_session_id()
            sid2 = _get_session_id()

            assert sid1 == sid2
            assert isinstance(sid1, str)
            assert len(sid1) == 32  # uuid4().hex is 32 hex chars

    def test_cache_evicts_oldest_when_full(self):
        """When the session cache exceeds its limit, the oldest entry is evicted."""
        from abstracts_explorer.web_ui.constants import CHAT_SESSION_CACHE_MAX
        from abstracts_explorer.web_ui.request_services import _chat_sessions
        from abstracts_explorer.web_ui.request_services import (
            _get_chat_session_state,
            _reset_rag_chat_local,
        )

        _reset_rag_chat_local()
        _chat_sessions.clear()

        for i in range(CHAT_SESSION_CACHE_MAX):
            _get_chat_session_state(f"session-{i}")

        assert len(_chat_sessions) == CHAT_SESSION_CACHE_MAX

        overflow_sid = f"session-{CHAT_SESSION_CACHE_MAX}"
        _get_chat_session_state(overflow_sid)

        assert len(_chat_sessions) == CHAT_SESSION_CACHE_MAX
        assert "session-0" not in _chat_sessions, "Oldest entry should have been evicted"
        assert overflow_sid in _chat_sessions

    def test_reset_chat_endpoint_clears_session_history(self):
        """Calling /api/chat/reset should clear only the current session's history."""
        from abstracts_explorer.web_ui.app import app
        from abstracts_explorer.web_ui.request_services import (
            _chat_sessions,
            _get_chat_session_state,
            _reset_rag_chat_local,
        )

        _reset_rag_chat_local()
        _chat_sessions.clear()

        state = _get_chat_session_state("reset-test-session")
        state.history = ["old message"]
        sid = "reset-test-session"

        with app.test_client() as client:
            with client.session_transaction() as sess:
                sess["_session_id"] = sid

            response = client.post("/api/chat/reset")

        assert response.status_code == 200
        assert state.history == []

    def test_chat_session_respects_reset_argument(self):
        """chat_session(reset=True) clears history before yielding the chat."""
        from abstracts_explorer.web_ui.app import app
        from abstracts_explorer.web_ui.request_services import (
            _chat_sessions,
            _get_chat_session_state,
            _reset_rag_chat_local,
            chat_session,
        )

        _reset_rag_chat_local()
        _chat_sessions.clear()
        state = _get_chat_session_state("reset-argument")
        state.history = ["old"]

        mock_config = Mock()
        mock_config.llm_backend_url = "http://localhost"
        mock_config.chat_model = "test"
        _, factory = self._make_chat_factory()

        with (
            patch("abstracts_explorer.web_ui.request_services.RAGManager", side_effect=factory),
            patch("abstracts_explorer.web_ui.request_services.get_database"),
            patch("abstracts_explorer.web_ui.request_services.get_embeddings_manager"),
            patch("abstracts_explorer.web_ui.request_services.get_config", return_value=mock_config),
        ):
            with app.test_request_context():
                from flask import session as flask_session

                flask_session["_session_id"] = "reset-argument"

                with chat_session(reset=True) as chat:
                    assert chat.message_history == []
                    chat.message_history = ["new"]

        assert state.history == ["new"]

    def test_reset_rag_chat_local_outside_request_context_clears_all(self):
        """_reset_rag_chat_local() should clear all states outside a request context."""
        from abstracts_explorer.web_ui.request_services import _chat_sessions, _reset_rag_chat_local

        _chat_sessions.clear()
        _chat_sessions["a"] = Mock()
        _chat_sessions["b"] = Mock()
        assert len(_chat_sessions) == 2

        _reset_rag_chat_local()

        assert len(_chat_sessions) == 0

    def test_reset_rag_chat_local_inside_request_context_clears_only_session(self):
        """_reset_rag_chat_local() inside a request context should only clear the current session."""
        from abstracts_explorer.web_ui.app import app
        from abstracts_explorer.web_ui.request_services import _chat_sessions, _reset_rag_chat_local

        _chat_sessions.clear()
        _chat_sessions["session-x"] = Mock()
        _chat_sessions["session-y"] = Mock()

        with app.test_request_context():
            from flask import session as flask_session

            flask_session["_session_id"] = "session-x"
            _reset_rag_chat_local()

        assert "session-x" not in _chat_sessions
        assert "session-y" in _chat_sessions, "Other sessions should not be affected"

    def test_chat_endpoint_uses_fresh_chat_per_request(self):
        """Every /api/chat request must create and close its own RAG chat."""
        from abstracts_explorer.web_ui.app import app

        chats = [Mock(), Mock()]
        for chat in chats:
            chat.message_history = []
            chat.query_stream.return_value = iter(
                [{"event": "final", "response": "ok", "papers": [], "visualizations": [], "metadata": {}}]
            )

        with (
            patch("abstracts_explorer.web_ui.request_services.get_rag_chat", side_effect=chats) as mock_get_rag,
            patch("abstracts_explorer.web_ui.request_services.get_database") as mock_get_db,
        ):
            mock_get_db.return_value.get_conferences.return_value = []

            with app.test_client() as client:
                with client.session_transaction() as sess:
                    sess["_session_id"] = "fresh-chat-session"

                first = client.post("/api/chat", json={"message": "one"})
                first.get_data(as_text=True)
                second = client.post("/api/chat", json={"message": "two"})
                second.get_data(as_text=True)

        assert first.status_code == 200
        assert second.status_code == 200
        assert mock_get_rag.call_count == 2
        assert chats[0] is not chats[1]
        assert chats[0].query_stream.called
        assert chats[1].query_stream.called
        assert chats[0].close.called
        assert chats[1].close.called

    def test_chat_stream_sets_session_cookie_without_prior_cookie(self):
        """The streamed /api/chat response must set the session cookie."""
        from abstracts_explorer.web_ui.app import app
        from abstracts_explorer.web_ui.request_services import (
            _chat_sessions,
            _reset_rag_chat_local,
        )

        _reset_rag_chat_local()
        _chat_sessions.clear()

        def factory(*args, message_history=None, **kwargs):
            chat = Mock()
            chat.message_history = list(message_history or [])
            chat.query_stream.return_value = iter(
                [{"event": "final", "response": "ok", "papers": [], "visualizations": [], "metadata": {}}]
            )
            return chat

        with (
            patch("abstracts_explorer.web_ui.request_services.get_rag_chat", side_effect=factory),
            patch("abstracts_explorer.web_ui.request_services.get_database") as mock_get_db,
        ):
            mock_get_db.return_value.get_conferences.return_value = []
            with app.test_client() as client:
                response = client.post("/api/chat", json={"message": "hello"})
                response.get_data(as_text=True)

        assert response.status_code == 200
        assert "session=" in response.headers.get("Set-Cookie", "")

    def test_chat_stream_preserves_history_across_requests(self):
        """Two cookie-less turns must share one session and retain history."""
        from abstracts_explorer.web_ui.app import app
        from abstracts_explorer.web_ui.request_services import (
            _chat_sessions,
            _reset_rag_chat_local,
        )

        _reset_rag_chat_local()
        _chat_sessions.clear()

        chats = []

        def factory(*args, message_history=None, **kwargs):
            chat = Mock()
            chat.message_history = list(message_history or [])

            def stream(*_args, **_kwargs):
                chat.message_history = chat.message_history + ["question", "answer"]
                return iter(
                    [{"event": "final", "response": "ok", "papers": [], "visualizations": [], "metadata": {}}]
                )

            chat.query_stream.side_effect = stream
            chats.append(chat)
            return chat

        with (
            patch("abstracts_explorer.web_ui.request_services.get_rag_chat", side_effect=factory),
            patch("abstracts_explorer.web_ui.request_services.get_database") as mock_get_db,
        ):
            mock_get_db.return_value.get_conferences.return_value = []
            with app.test_client() as client:
                first = client.post("/api/chat", json={"message": "one"})
                first.get_data(as_text=True)
                second = client.post("/api/chat", json={"message": "two"})
                second.get_data(as_text=True)

        assert first.status_code == 200
        assert second.status_code == 200
        assert len(_chat_sessions) == 1, "both turns should map to one browser session"
        assert chats[1].message_history == ["question", "answer"]

    def test_chat_stream_persists_monitoring_conversation_id(self):
        """The monitoring conversation id must be stable across streamed turns."""
        from abstracts_explorer.web_ui.app import app
        from abstracts_explorer.web_ui.request_services import (
            _chat_sessions,
            _reset_rag_chat_local,
        )

        _reset_rag_chat_local()
        _chat_sessions.clear()

        def factory(*args, message_history=None, **kwargs):
            chat = Mock()
            chat.message_history = list(message_history or [])
            chat.query_stream.return_value = iter(
                [{"event": "final", "response": "ok", "papers": [], "visualizations": [], "metadata": {}}]
            )
            return chat

        captured = []

        def fake_persist(_database, conversation_id, **_kwargs):
            captured.append(conversation_id)
            return 0

        with (
            patch("abstracts_explorer.web_ui.request_services.get_rag_chat", side_effect=factory),
            patch("abstracts_explorer.web_ui.request_services.get_database") as mock_get_db,
            patch("abstracts_explorer.web_ui.app._monitoring_enabled", return_value=True),
            patch("abstracts_explorer.web_ui.app._monitoring_consent_granted", return_value=True),
            patch("abstracts_explorer.web_ui.app.persist_chat_turn", side_effect=fake_persist),
        ):
            mock_get_db.return_value.get_conferences.return_value = []
            with app.test_client() as client:
                for message in ("one", "two"):
                    response = client.post("/api/chat", json={"message": message})
                    response.get_data(as_text=True)

        assert len(captured) == 2
        assert captured[0] == captured[1]


class TestClusteringEndpoint:
    """Test clustering endpoints and caching functionality."""

    def test_compute_clusters_uses_cache_when_available(self, tmp_path):
        """Test that compute_clusters uses cached results when available."""
        from abstracts_explorer.web_ui.app import app

        # Note: JSON serialization converts int keys to strings
        cached_results = {
            "points": [{"id": "test", "x": 1.0, "y": 2.0, "cluster": 0}],
            "statistics": {"n_clusters": 1, "total_papers": 1, "cluster_sizes": {0: 1}},
            "cluster_centers": {"0": {"x": 1.0, "y": 2.0}},
            "hierarchy": {
                "method": "bertopic",
                "n_topics": 1,
                "tree": [
                    {
                        "id": 10,
                        "topics": [0],
                        "label": "Parent",
                        "description": "Parent desc.",
                        "distance": 0.1,
                        "center": {"x": 1.0, "y": 2.0},
                    }
                ],
            },
        }

        with app.test_client() as client:
            with patch("abstracts_explorer.web_ui.request_services.get_database") as mock_get_db:
                with patch("abstracts_explorer.web_ui.request_services.get_config") as mock_config:
                    mock_config.return_value = Mock(embedding_model="test-model")
                    mock_db = Mock()
                    mock_db.get_clustering_cache.return_value = cached_results
                    mock_get_db.return_value = mock_db

                    response = client.post(
                        "/api/clusters",
                        json={},
                    )

                    assert response.status_code == 200
                    data = response.get_json()
                    assert data["points"] == cached_results["points"]
                    assert data["cluster_centers"] == cached_results["cluster_centers"]
                    assert data["hierarchy"]["levels"]
                    # Verify cache was queried with fixed parameters
                    mock_db.get_clustering_cache.assert_called_once()
                    call_kwargs = mock_db.get_clustering_cache.call_args[1]
                    assert call_kwargs["clustering_method"] == "bertopic-agglomerative"
                    assert call_kwargs["reduction_method"] == "umap"
                    assert call_kwargs["n_components"] == 2
                    assert call_kwargs["n_clusters"] is None
                    assert call_kwargs["conference"] is None
                    assert call_kwargs["year"] is None

    def test_compute_clusters_derives_levels_from_tree(self):
        """Cached trees are converted to hierarchy levels and the tree is not returned."""
        from abstracts_explorer.web_ui.app import app

        cached_results = {
            "points": [
                {"id": "p1", "x": 0.0, "y": 0.0, "cluster": 0},
                {"id": "p2", "x": 1.0, "y": 1.0, "cluster": 1},
            ],
            "statistics": {"n_clusters": 2, "cluster_sizes": {0: 1, 1: 1}, "total_papers": 2},
            "cluster_labels": {"0": "A", "1": "B"},
            "cluster_descriptions": {"0": "A desc.", "1": "B desc."},
            "cluster_keywords": {"0": ["a"], "1": ["b"]},
            "cluster_centers": {"0": {"x": 0.0, "y": 0.0}, "1": {"x": 1.0, "y": 1.0}},
            "hierarchy": {
                "method": "bertopic",
                "n_topics": 2,
                "tree": [
                    {
                        "id": 10,
                        "topics": [0, 1],
                        "label": "Parent",
                        "description": "Parent desc.",
                        "distance": 0.1,
                        "child_left_id": 0,
                        "child_right_id": 1,
                        "center": {"x": 0.5, "y": 0.5},
                    }
                ],
            },
        }

        with app.test_client() as client:
            with patch("abstracts_explorer.web_ui.request_services.get_database") as mock_get_db:
                with patch("abstracts_explorer.web_ui.request_services.get_config") as mock_config:
                    mock_config.return_value = Mock(embedding_model="test-model")
                    mock_db = Mock()
                    mock_db.get_clustering_cache.return_value = cached_results
                    mock_get_db.return_value = mock_db

                    response = client.post(
                        "/api/clusters",
                        json={"hierarchy_levels": 1},
                    )

                    assert response.status_code == 200
                    data = response.get_json()
                    assert "tree" not in data["hierarchy"]
                    assert len(data["hierarchy"]["levels"]) == 1
                    level = data["hierarchy"]["levels"][0]
                    assert level["mapping"] == {"0": 10, "1": 10}
                    assert level["clusters"][0]["label"] == "Parent"

    def test_compute_clusters_rejects_outdated_cache(self):
        """Cached rows without a hierarchy tree return an outdated-cache error."""
        from abstracts_explorer.web_ui.app import app

        cached_results = {
            "points": [],
            "statistics": {"n_clusters": 2},
            "hierarchy": {"method": "bertopic", "levels": []},
        }

        with app.test_client() as client:
            with patch("abstracts_explorer.web_ui.request_services.get_database") as mock_get_db:
                with patch("abstracts_explorer.web_ui.request_services.get_config") as mock_config:
                    mock_config.return_value = Mock(embedding_model="test-model")
                    mock_db = Mock()
                    mock_db.get_clustering_cache.return_value = cached_results
                    mock_get_db.return_value = mock_db

                    response = client.post("/api/clusters", json={})

                    assert response.status_code == 409
                    assert "outdated" in response.get_json()["error"].lower()

    def test_compute_clusters_rejects_cache_without_centers(self):
        """Cached rows without precomputed centers point at the backfill script."""
        from abstracts_explorer.web_ui.app import app

        cached_results = {
            "points": [{"id": "p1", "x": 0.0, "y": 0.0, "cluster": 0}],
            "statistics": {"n_clusters": 1, "cluster_sizes": {0: 1}, "total_papers": 1},
            "cluster_labels": {"0": "A"},
            "hierarchy": {
                "method": "bertopic",
                "n_topics": 1,
                "tree": [{"id": 10, "topics": [0], "label": "Parent", "description": "", "distance": 0.1}],
            },
        }

        with app.test_client() as client:
            with patch("abstracts_explorer.web_ui.request_services.get_database") as mock_get_db:
                with patch("abstracts_explorer.web_ui.request_services.get_config") as mock_config:
                    mock_config.return_value = Mock(embedding_model="test-model")
                    mock_db = Mock()
                    mock_db.get_clustering_cache.return_value = cached_results
                    mock_get_db.return_value = mock_db

                    response = client.post("/api/clusters", json={})

                    assert response.status_code == 409
                    assert "backfill_cluster_centers_median" in response.get_json()["error"]

    def test_compute_clusters_rejects_invalid_level_scale(self):
        """Invalid hierarchy level scale values are rejected."""
        from abstracts_explorer.web_ui.app import app

        with app.test_client() as client:
            with patch("abstracts_explorer.web_ui.request_services.get_database") as mock_get_db:
                with patch("abstracts_explorer.web_ui.request_services.get_config") as mock_config:
                    mock_config.return_value = Mock(embedding_model="test-model")
                    mock_db = Mock()
                    mock_db.get_clustering_cache.return_value = {"points": [], "statistics": {}}
                    mock_get_db.return_value = mock_db

                    response = client.post(
                        "/api/clusters",
                        json={"hierarchy_level_scale": "quadratic"},
                    )

                    assert response.status_code == 400
                    assert "hierarchy_level_scale" in response.get_json()["error"]

    def test_compute_clusters_returns_404_when_no_cache(self, tmp_path):
        """Test that compute_clusters returns 404 when no cached data is available."""
        from abstracts_explorer.web_ui.app import app

        with app.test_client() as client:
            with patch("abstracts_explorer.web_ui.request_services.get_database") as mock_get_db:
                with patch("abstracts_explorer.web_ui.request_services.get_config") as mock_config:
                    mock_config.return_value = Mock(embedding_model="test-model")
                    mock_db = Mock()
                    mock_db.get_clustering_cache.return_value = None
                    mock_get_db.return_value = mock_db

                    response = client.post(
                        "/api/clusters",
                        json={},
                    )

        assert response.status_code == 404
        data = response.get_json()
        assert "error" in data
        assert "pre-computed" in data["error"].lower() or "cache populate" in data["error"].lower()

    def test_compute_clusters_includes_conference_year_in_cache_params(self):
        """Test that compute_clusters passes conference/year filters to cache lookup."""
        from abstracts_explorer.web_ui.app import app

        cached_results = {
            "points": [],
            "statistics": {"n_clusters": 0, "total_papers": 0, "cluster_sizes": {}},
            "cluster_centers": {},
            "hierarchy": {
                "method": "bertopic",
                "n_topics": 1,
                "tree": [
                    {
                        "id": 10,
                        "topics": [],
                        "label": "Parent",
                        "description": "",
                        "distance": 0.1,
                        "center": {"x": 0.0, "y": 0.0},
                    }
                ],
            },
        }

        with app.test_client() as client:
            with patch("abstracts_explorer.web_ui.request_services.get_database") as mock_get_db:
                with patch("abstracts_explorer.web_ui.request_services.get_config") as mock_config:
                    mock_config.return_value = Mock(embedding_model="test-model")
                    mock_db = Mock()
                    mock_db.get_clustering_cache.return_value = cached_results
                    mock_get_db.return_value = mock_db

                    response = client.post(
                        "/api/clusters",
                        json={
                            "conferences": ["NeurIPS"],
                            "years": [2024],
                        },
                    )

                    assert response.status_code == 200
                    call_kwargs = mock_db.get_clustering_cache.call_args[1]
                    assert call_kwargs["conference"] == "NeurIPS"
                    assert call_kwargs["year"] == 2024
                    # conferences/years should NOT be in clustering_params
                    assert "conferences" not in call_kwargs["clustering_params"]
                    assert "years" not in call_kwargs["clustering_params"]

    def test_search_custom_cluster_success(self):
        """Test successful custom cluster search."""
        from abstracts_explorer.web_ui.app import app

        with app.test_client() as client:
            with patch("abstracts_explorer.web_ui.request_services.get_embeddings_manager") as mock_get_em:
                with patch("abstracts_explorer.web_ui.request_services.get_database") as mock_get_db:
                    # Mock embeddings manager
                    mock_em = Mock()
                    mock_em.generate_query_embedding.return_value = [0.1] * 100
                    mock_db = Mock()

                    mock_db.find_paper_ids_within_distance.return_value = [("paper1", 0.5), ("paper2", 1.0)]

                    mock_get_em.return_value = mock_em
                    mock_get_db.return_value = mock_db

                    response = client.post(
                        "/api/clusters/search",
                        json={
                            "query": "Uncertainty quantification",
                            "distance": 150,
                            "conference": "NeurIPS",
                            "year": 2025,
                        },
                    )

                    assert response.status_code == 200
                    data = response.get_json()

                    assert data["query"] == "Uncertainty quantification"
                    assert data["distance"] == 150
                    assert "query_embedding" not in data
                    assert data["papers"] == [
                        {"uid": "paper1", "distance": 0.5},
                        {"uid": "paper2", "distance": 1.0},
                    ]
                    assert data["count"] == 2

                    call = mock_db.find_paper_ids_within_distance.call_args
                    assert call.kwargs["limit"] == 1000
                    assert call.kwargs["conferences"] == ["NeurIPS"]
                    assert call.kwargs["years"] == [2025]
                    mock_db.get_result_details.assert_not_called()
                    mock_db.group_papers_by_content.assert_not_called()

    def test_search_custom_cluster_uses_configured_defaults(self):
        """Test custom cluster search falls back to configured defaults."""
        from abstracts_explorer.web_ui.app import app

        with app.test_client() as client:
            with patch("abstracts_explorer.web_ui.request_services.get_embeddings_manager") as mock_get_em:
                with patch("abstracts_explorer.web_ui.request_services.get_database") as mock_get_db:
                    with patch("abstracts_explorer.web_ui.request_services.get_config") as mock_get_config:
                        mock_get_em.return_value = Mock(generate_query_embedding=Mock(return_value=[0.1] * 100))
                        mock_db = Mock()
                        mock_db.find_paper_ids_within_distance.return_value = []
                        mock_get_db.return_value = mock_db
                        mock_get_config.return_value = Mock(default_conference="NeurIPS", default_year=2024)

                        response = client.post("/api/clusters/search", json={"query": "Test query"})

                        assert response.status_code == 200
                        call = mock_db.find_paper_ids_within_distance.call_args
                        assert call.kwargs["conferences"] == ["NeurIPS"]
                        assert call.kwargs["years"] == [2024]

    def test_search_custom_cluster_rejects_invalid_year(self):
        """Test custom cluster search rejects a non-integer year."""
        from abstracts_explorer.web_ui.app import app

        with app.test_client() as client:
            response = client.post(
                "/api/clusters/search",
                json={"query": "Test query", "conference": "NeurIPS", "year": "not-a-year"},
            )

            assert response.status_code == 400
            assert "year" in response.get_json()["error"].lower()

    def test_search_custom_cluster_rejects_ambiguous_defaults(self):
        """Test custom cluster search fails when configured defaults are missing."""
        from abstracts_explorer.web_ui.app import app

        with app.test_client() as client:
            with patch("abstracts_explorer.web_ui.request_services.get_config") as mock_get_config:
                mock_get_config.return_value = Mock(default_conference="", default_year=0)

                response = client.post("/api/clusters/search", json={"query": "Test query"})

                assert response.status_code == 400
                assert "conference" in response.get_json()["error"].lower()

    def test_search_custom_cluster_missing_query(self):
        """Test custom cluster search with missing query parameter."""
        from abstracts_explorer.web_ui.app import app

        with app.test_client() as client:
            response = client.post("/api/clusters/search", json={"distance": 150})  # Missing query

            assert response.status_code == 400
            data = response.get_json()
            assert "error" in data
            assert "query" in data["error"].lower()

    def test_search_custom_cluster_default_distance(self):
        """Test custom cluster search uses default distance if not provided."""
        from abstracts_explorer.web_ui.app import app

        with app.test_client() as client:
            with patch("abstracts_explorer.web_ui.request_services.get_embeddings_manager") as mock_get_em:
                with patch("abstracts_explorer.web_ui.request_services.get_database") as mock_get_db:
                    # Mock embeddings manager
                    mock_em = Mock()
                    mock_em.generate_query_embedding.return_value = [0.1] * 100
                    mock_db = Mock()

                    # Mock find_paper_ids_within_distance to return no matches
                    mock_db.find_paper_ids_within_distance.return_value = []

                    mock_get_em.return_value = mock_em
                    mock_get_db.return_value = mock_db

                    response = client.post(
                        "/api/clusters/search",
                        json={"query": "Test query", "conference": "NeurIPS", "year": 2025},
                    )

                    assert response.status_code == 200
                    data = response.get_json()
                    assert data["distance"] == 1.2  # New default value
                    assert data["query"] == "Test query"

    def test_search_custom_cluster_no_embeddings(self):
        """Test custom cluster search when no embeddings exist."""
        from abstracts_explorer.web_ui.app import app
        from abstracts_explorer.embeddings import EmbeddingsError

        with app.test_client() as client:
            with patch("abstracts_explorer.web_ui.request_services.get_embeddings_manager") as mock_get_em:
                with patch("abstracts_explorer.web_ui.request_services.get_database") as mock_get_db:
                    mock_em = Mock()
                    mock_db = Mock()

                    # Mock find_paper_ids_within_distance to raise EmbeddingsError
                    mock_db.find_paper_ids_within_distance.side_effect = EmbeddingsError("No papers in collection")

                    mock_get_em.return_value = mock_em
                    mock_get_db.return_value = mock_db

                    response = client.post(
                        "/api/clusters/search",
                        json={"query": "Test query", "distance": 100, "conference": "NeurIPS", "year": 2025},
                    )

                    # Returns 500 since EmbeddingsError is raised and caught as general exception
                    assert response.status_code == 500
                    data = response.get_json()
                    assert "error" in data

    def test_search_custom_cluster_error_handling(self):
        """Test error handling in custom cluster search."""
        from abstracts_explorer.web_ui.app import app

        with app.test_client() as client:
            with patch(
                "abstracts_explorer.web_ui.request_services.get_embeddings_manager",
                side_effect=Exception("Test error"),
            ):
                response = client.post(
                    "/api/clusters/search",
                    json={"query": "Test query", "distance": 100, "conference": "NeurIPS", "year": 2025},
                )

                assert response.status_code == 500
                data = response.get_json()
                assert "error" in data


class TestDataDonationEndpoint:
    """Test the data donation endpoint."""

    def test_donate_data_success(self, tmp_path):
        """Test successful data donation."""
        from abstracts_explorer.web_ui.app import app
        from abstracts_explorer.plugin import LightweightPaper

        # Create a real test database
        db_path = tmp_path / "test_donate.db"
        set_test_db(str(db_path))

        db = DatabaseManager()
        with db:
            db.create_tables()

            # Add a test paper using LightweightPaper
            paper = LightweightPaper(
                title="Test Paper 1",
                authors=["Test Author"],
                abstract="Test abstract",
                session="Test Session",
                poster_position="P1",
                year=2025,
                conference="NeurIPS",
            )
            db.add_papers([paper])

        # Get the actual UID that was generated
        with db:
            all_papers = raw_query(db, "SELECT uid FROM papers LIMIT 1")
            paper_uid = all_papers[0]["uid"]

        paper_priorities = {paper_uid: {"priority": 5, "searchTerm": "machine learning"}}

        with app.test_client() as client:
            response = client.post(
                "/api/donate-data", json={"paper_priorities": paper_priorities}, content_type="application/json"
            )

            assert response.status_code == 200
            data = response.get_json()
            assert data["success"] is True
            assert data["count"] == 1
            assert "Successfully donated" in data["message"]

            # Verify the data was actually stored by creating a fresh database manager
            db_verify = DatabaseManager()
            with db_verify:
                # Query using the database manager's query method
                results = raw_query(db_verify, "SELECT * FROM validation_data")
                assert len(results) == 1
                assert results[0]["paper_uid"] == paper_uid
                assert results[0]["priority"] == 5
                assert results[0]["search_term"] == "machine learning"

    def test_donate_data_no_data(self, client):
        """Test data donation with no data provided."""
        response = client.post("/api/donate-data", json={}, content_type="application/json")

        assert response.status_code == 400
        data = response.get_json()
        assert "error" in data
        assert "No data provided" in data["error"]

    def test_donate_data_empty_priorities(self, client):
        """Test data donation with empty priorities."""
        response = client.post("/api/donate-data", json={"paper_priorities": {}}, content_type="application/json")

        assert response.status_code == 400
        data = response.get_json()
        assert "error" in data

    def test_donate_data_invalid_format(self, tmp_path):
        """Test data donation with invalid integer format (should be rejected)."""
        from abstracts_explorer.web_ui.app import app

        # Create a real test database
        db_path = tmp_path / "test_donate_invalid.db"
        set_test_db(str(db_path))

        db = DatabaseManager()
        with db:
            db.create_tables()

        # Old format: paper_id -> priority (integer) - should now be rejected
        paper_priorities = {"test1": 5, "test2": 3}

        with app.test_client() as client:
            response = client.post(
                "/api/donate-data", json={"paper_priorities": paper_priorities}, content_type="application/json"
            )

            # Should return 400 error for invalid format
            assert response.status_code == 400
            data = response.get_json()
            assert "error" in data
            assert "Invalid rating format" in data["error"]

    def test_donate_data_database_error(self, client):
        """Test data donation with database error."""
        from abstracts_explorer.web_ui.app import app

        with app.test_client() as client:
            with patch("abstracts_explorer.web_ui.request_services.get_database") as mock_get_db:
                mock_db = Mock()
                # Simulate engine creation failure
                mock_db.engine.side_effect = Exception("Database connection error")
                mock_get_db.return_value = mock_db

                response = client.post(
                    "/api/donate-data",
                    json={"paper_priorities": {"test1": {"priority": 5, "searchTerm": "test"}}},
                    content_type="application/json",
                )

                # Should catch the exception and return 500
                assert response.status_code == 500
                data = response.get_json()
                assert "error" in data


class TestChatDonationEndpoint:
    """Tests for the /api/donate-chat endpoint."""

    def test_donate_chat_success(self, tmp_path):
        """Test successful chat transcript donation."""
        from abstracts_explorer.web_ui.app import app

        db_path = tmp_path / "test_chat_donate.db"
        set_test_db(str(db_path))

        db = DatabaseManager()
        with db:
            db.create_tables()

        transcript = [
            {"role": "user", "text": "What papers discuss transformers?"},
            {"role": "assistant", "text": "Here are some relevant papers..."},
        ]

        with app.test_client() as client:
            response = client.post(
                "/api/donate-chat",
                json={"rating": "up", "transcript": transcript},
                content_type="application/json",
            )

            assert response.status_code == 200
            data = response.get_json()
            assert data["success"] is True
            assert "Thank you" in data["message"]
            assert "id" in data

    def test_donate_chat_thumbs_down(self, tmp_path):
        """Test chat donation with thumbs down rating."""
        from abstracts_explorer.web_ui.app import app

        db_path = tmp_path / "test_chat_donate_down.db"
        set_test_db(str(db_path))

        db = DatabaseManager()
        with db:
            db.create_tables()

        transcript = [{"role": "user", "text": "test"}, {"role": "assistant", "text": "response"}]

        with app.test_client() as client:
            response = client.post(
                "/api/donate-chat",
                json={"rating": "down", "transcript": transcript},
                content_type="application/json",
            )

            assert response.status_code == 200
            data = response.get_json()
            assert data["success"] is True

    def test_donate_chat_missing_rating(self, client):
        """Test chat donation with missing rating."""
        response = client.post(
            "/api/donate-chat",
            json={"transcript": [{"role": "user", "text": "test"}]},
            content_type="application/json",
        )

        assert response.status_code == 400
        data = response.get_json()
        assert "error" in data

    def test_donate_chat_missing_transcript(self, client):
        """Test chat donation with missing transcript."""
        response = client.post(
            "/api/donate-chat",
            json={"rating": "up"},
            content_type="application/json",
        )

        assert response.status_code == 400
        data = response.get_json()
        assert "error" in data

    def test_donate_chat_invalid_rating(self, tmp_path):
        """Test chat donation with invalid rating value."""
        from abstracts_explorer.web_ui.app import app

        db_path = tmp_path / "test_chat_donate_invalid.db"
        set_test_db(str(db_path))

        db = DatabaseManager()
        with db:
            db.create_tables()

        with app.test_client() as client:
            response = client.post(
                "/api/donate-chat",
                json={"rating": "neutral", "transcript": [{"role": "user", "text": "test"}]},
                content_type="application/json",
            )

            assert response.status_code == 400
            data = response.get_json()
            assert "error" in data
            assert "rating must be" in data["error"]

    def test_donate_chat_empty_body(self, client):
        """Test chat donation with empty body."""
        response = client.post(
            "/api/donate-chat",
            json={},
            content_type="application/json",
        )

        assert response.status_code == 400


class TestValidationDataModel:
    """Test the ValidationData database model."""

    def test_validation_data_creation(self, tmp_path):
        """Test creating a validation data entry."""
        from abstracts_explorer.db_models import ValidationData
        from abstracts_explorer.db import DatabaseManager
        from sqlalchemy.orm import Session

        # Create test database
        db_path = tmp_path / "test_validation.db"
        set_test_db(str(db_path))
        db = DatabaseManager()

        with db:
            db.create_tables()

            # Create session
            session = Session(db.engine)

            try:
                # Create validation data entry
                validation_entry = ValidationData(paper_uid="test123", priority=5, search_term="machine learning")
                session.add(validation_entry)
                session.commit()

                # Query back
                result = session.query(ValidationData).filter_by(paper_uid="test123").first()
                assert result is not None
                assert result.paper_uid == "test123"
                assert result.priority == 5
                assert result.search_term == "machine learning"
                assert result.donated_at is not None

            finally:
                session.close()

    def test_validation_data_repr(self):
        """Test ValidationData string representation."""
        from abstracts_explorer.db_models import ValidationData

        entry = ValidationData(paper_uid="test123", priority=5, search_term="test")
        entry.id = 1

        repr_str = repr(entry)
        assert "ValidationData" in repr_str
        assert "test123" in repr_str
        assert "5" in repr_str


# ============================================================
# Paper card display field tests
# ============================================================


class TestPaperCardDisplayFieldsUnit:
    """
    Unit tests verifying that API endpoints return correct fields for paper card display.

    Paper cards (formatPaperCard in paper-card.js) require specific fields:
    - uid: for star ratings and the paper details modal onclick handler
    - title: displayed as the card heading
    - authors: must be a list (not a semicolon-separated string)
    - conference: shown as indigo badge on every card
    - abstract: shown in the card body

    The showPaperDetails() modal also requires uid, title, authors (list), conference, abstract.
    """

    # Sample papers that represent what the DB returns after author parsing
    _SAMPLE_PAPERS = [
        {
            "uid": "paper-uid-1",
            "title": "Attention is All You Need",
            "authors": ["Ashish Vaswani", "Noam Shazeer"],
            "abstract": "We propose the Transformer architecture.",
            "conference": "NeurIPS",
            "session": "Oral Session 1",
            "poster_position": "O1",
            "year": 2017,
            "url": "https://papers.nips.cc/paper/1",
        },
        {
            "uid": "paper-uid-2",
            "title": "BERT: Pre-training of Deep Bidirectional Transformers",
            "authors": ["Jacob Devlin", "Ming-Wei Chang"],
            "abstract": "We introduce BERT, a new language representation model.",
            "conference": "NeurIPS",
            "session": "Poster Session 2",
            "poster_position": "P42",
            "year": 2019,
            "url": "https://papers.nips.cc/paper/2",
        },
    ]

    def _make_mock_db(self, papers=None):
        """Create a mock DatabaseManager that returns sample papers."""
        mock_db = MagicMock()
        if papers is None:
            papers = self._SAMPLE_PAPERS
        mock_db.search.return_value = papers
        return mock_db

    @pytest.fixture
    def app_client(self):
        """Create a Flask test client and return (client, app_module) tuple."""
        app_module = sys.modules["abstracts_explorer.web_ui.app"]
        flask_app.config["TESTING"] = True
        client = flask_app.test_client()
        return client, app_module

    def test_keyword_search_includes_conference_field(self, app_client):
        """
        Keyword search results must include the 'conference' field.

        The conference badge in paper cards is only shown when paper.conference is set.
        """
        client, app_module = app_client
        mock_db = self._make_mock_db()

        with patch.object(web_services, "get_database", return_value=mock_db):
            response = client.post(
                "/api/search",
                json={"query": "attention", "use_embeddings": False, "limit": 5},
            )

        assert response.status_code == 200
        data = response.get_json()
        assert "papers" in data
        assert len(data["papers"]) > 0

        for paper in data["papers"]:
            assert (
                "conference" in paper
            ), f"Paper '{paper.get('title')}' missing 'conference' field needed for paper card badge"
            assert paper["conference"] == "NeurIPS"

    def test_keyword_search_authors_is_list(self, app_client):
        """
        Keyword search results must return 'authors' as a list.

        formatPaperCard() calls paper.authors.join(', ') which requires a list.
        A string would cause TypeError: 'authors must be an array'.
        """
        client, app_module = app_client
        mock_db = self._make_mock_db()

        with patch.object(web_services, "get_database", return_value=mock_db):
            response = client.post(
                "/api/search",
                json={"query": "attention", "use_embeddings": False, "limit": 5},
            )

        assert response.status_code == 200
        data = response.get_json()

        for paper in data["papers"]:
            authors = paper.get("authors")
            assert isinstance(authors, list), (
                f"Paper '{paper.get('title')}' has authors as "
                f"{type(authors).__name__}, must be list for paper card"
            )

    def test_keyword_search_authors_no_semicolons(self, app_client):
        """
        Authors from keyword search must not contain semicolons.

        The database stores authors as semicolon-separated strings.
        The API must split them into individual author names.
        """
        client, app_module = app_client

        # Return a paper with authors as already-parsed list (as search_papers_keyword returns)
        papers_with_authors = [
            {**self._SAMPLE_PAPERS[0], "authors": ["Alice Smith", "Bob Jones"]},
        ]
        mock_db = self._make_mock_db(papers=papers_with_authors)

        with patch.object(web_services, "get_database", return_value=mock_db):
            response = client.post(
                "/api/search",
                json={"query": "attention", "use_embeddings": False, "limit": 5},
            )

        assert response.status_code == 200
        data = response.get_json()

        for paper in data["papers"]:
            for author in paper.get("authors", []):
                assert ";" not in author, f"Author '{author}' contains semicolons; authors were not split correctly"

    def test_paper_detail_includes_conference_field(self, app_client):
        """
        The paper detail endpoint must include 'conference' for the modal badge.

        The showPaperDetails() modal renders a conference badge using paper.conference.
        """
        client, app_module = app_client

        expected_paper = {
            "uid": "detail-uid-1",
            "title": "Test Paper for Detail",
            "authors": ["Author One", "Author Two"],
            "abstract": "Test abstract text.",
            "conference": "NeurIPS",
            "session": "Oral Session 1",
            "poster_position": "O1",
            "year": 2024,
            "url": "https://papers.nips.cc/paper/detail",
        }

        with patch.object(web_services, "get_database") as mock_get_db:
            mock_db = Mock()
            mock_db.get_paper_by_uid.return_value = expected_paper
            mock_get_db.return_value = mock_db

            response = client.get("/api/paper/detail-uid-1")

        assert response.status_code == 200
        paper = response.get_json()

        assert "conference" in paper, "Paper detail modal requires 'conference' field"
        assert paper["conference"] == "NeurIPS"

    def test_paper_detail_authors_is_list(self, app_client):
        """
        The paper detail endpoint must return authors as a list.

        showPaperDetails() joins authors with ', ' which requires a list.
        """
        client, app_module = app_client

        expected_paper = {
            "uid": "detail-uid-2",
            "title": "Test Paper for Author Check",
            "authors": ["First Author", "Second Author", "Third Author"],
            "abstract": "Abstract text.",
            "conference": "ICML",
            "year": 2025,
        }

        with patch.object(web_services, "get_database") as mock_get_db:
            mock_db = Mock()
            mock_db.get_paper_by_uid.return_value = expected_paper
            mock_get_db.return_value = mock_db

            response = client.get("/api/paper/detail-uid-2")

        assert response.status_code == 200
        paper = response.get_json()

        authors = paper.get("authors")
        assert isinstance(authors, list), f"Paper detail modal requires authors as list, got {type(authors).__name__}"
        assert authors == ["First Author", "Second Author", "Third Author"]

    def test_batch_endpoint_includes_conference_field(self, app_client):
        """
        The /api/papers/batch endpoint must include 'conference' for paper cards.

        The interesting papers tab and count filter use this endpoint to
        render paper cards with the conference badge.
        """
        client, app_module = app_client

        batch_papers = [
            {
                "uid": "batch-uid-1",
                "title": "Batch Paper 1",
                "authors": ["Author A"],
                "abstract": "Abstract A",
                "conference": "NeurIPS",
                "year": 2024,
            },
            {
                "uid": "batch-uid-2",
                "title": "Batch Paper 2",
                "authors": ["Author B", "Author C"],
                "abstract": "Abstract B",
                "conference": "ICLR",
                "year": 2024,
            },
        ]

        paper_map = {p["uid"]: p for p in batch_papers}

        with patch.object(web_services, "get_database") as mock_get_db:
            mock_db = Mock()
            mock_db.get_papers_by_uids.side_effect = lambda uids: [paper_map[uid] for uid in uids if uid in paper_map]
            mock_get_db.return_value = mock_db

            response = client.post(
                "/api/papers/batch",
                json={"paper_ids": ["batch-uid-1", "batch-uid-2"]},
            )

        assert response.status_code == 200
        data = response.get_json()
        assert "papers" in data
        assert len(data["papers"]) == 2

        for paper in data["papers"]:
            assert "conference" in paper, "Batch endpoint must return 'conference' for paper card badge"
            assert isinstance(
                paper.get("authors"), list
            ), f"Batch endpoint must return authors as list, got {type(paper.get('authors')).__name__}"

    def test_batch_endpoint_preserves_order_and_skips_unknown(self, app_client):
        """Batch endpoint preserves input order and omits unknown UIDs."""
        client, app_module = app_client

        batch_papers = [
            {"uid": "batch-uid-1", "title": "First", "authors": [], "conference": "NeurIPS", "year": 2024},
            {"uid": "batch-uid-2", "title": "Second", "authors": [], "conference": "ICLR", "year": 2024},
        ]
        paper_map = {p["uid"]: p for p in batch_papers}

        with patch.object(web_services, "get_database") as mock_get_db:
            mock_db = Mock()
            mock_db.get_papers_by_uids.side_effect = lambda uids: [paper_map[uid] for uid in uids if uid in paper_map]
            mock_get_db.return_value = mock_db

            response = client.post(
                "/api/papers/batch",
                json={"paper_ids": ["batch-uid-2", "missing-uid", "batch-uid-1"]},
            )

        assert response.status_code == 200
        data = response.get_json()
        assert [paper["uid"] for paper in data["papers"]] == ["batch-uid-2", "batch-uid-1"]
        mock_db.get_papers_by_uids.assert_called_once_with(["batch-uid-2", "missing-uid", "batch-uid-1"])
        mock_db.get_paper_by_uid.assert_not_called()


class TestPapersPerYearEndpoint:
    """Test /api/papers-per-year endpoint."""

    def test_papers_per_year_returns_counts(self):
        """Test that papers-per-year returns year counts."""
        from abstracts_explorer.web_ui.app import app

        with app.test_client() as client:
            with patch("abstracts_explorer.web_ui.request_services.get_database") as mock_get_db:
                mock_db = Mock()
                mock_db.get_year_counts.return_value = {
                    2023: {"total_papers": 100, "presentations": 120},
                    2024: {"total_papers": 150, "presentations": 180},
                }
                mock_get_db.return_value = mock_db

                response = client.get("/api/papers-per-year?conference=NeurIPS")

                assert response.status_code == 200
                data = response.get_json()
                assert "year_counts" in data
                assert data["year_counts"]["2023"] == 100
                assert data["year_counts"]["2024"] == 150
                assert data["conference"] == "NeurIPS"
                mock_db.get_year_counts.assert_called_once_with(conference="NeurIPS")

    def test_papers_per_year_no_conference(self):
        """Test papers-per-year without conference filter."""
        from abstracts_explorer.web_ui.app import app

        with app.test_client() as client:
            with patch("abstracts_explorer.web_ui.request_services.get_database") as mock_get_db:
                mock_db = Mock()
                mock_db.get_year_counts.return_value = {
                    2023: {"total_papers": 200, "presentations": 250},
                    2024: {"total_papers": 300, "presentations": 350},
                }
                mock_get_db.return_value = mock_db

                response = client.get("/api/papers-per-year")

                assert response.status_code == 200
                data = response.get_json()
                assert "year_counts" in data
                assert data["conference"] is None
                assert data["year_counts"]["2023"] == 200
                assert data["year_counts"]["2024"] == 300
                mock_db.get_year_counts.assert_called_once_with(conference=None)

    def test_papers_per_year_error_handling(self):
        """Test papers-per-year handles errors."""
        from abstracts_explorer.web_ui.app import app

        with app.test_client() as client:
            with patch("abstracts_explorer.web_ui.request_services.get_database") as mock_get_db:
                mock_get_db.side_effect = Exception("DB error")

                response = client.get("/api/papers-per-year")

                assert response.status_code == 500
                data = response.get_json()
                assert "error" in data


class TestTopicEvolutionEndpoint:
    """Test /api/topic-evolution endpoint."""

    def test_topic_evolution_returns_data(self):
        """Test that topic-evolution returns evolution data."""
        from abstracts_explorer.web_ui.app import app

        mock_result = {
            "topic": "transformers",
            "conferences": ["NeurIPS"],
            "distance_threshold": 1.1,
            "total_papers": 10,
            "year_range": {"start": 2022, "end": 2024},
            "conference_data": {
                "NeurIPS": {
                    "year_counts": {"2022": 3, "2023": 5, "2024": 7},
                    "year_relative": {"2022": 1.5, "2023": 2.5, "2024": 3.5},
                    "year_totals": {"2022": 200, "2023": 200, "2024": 200},
                }
            },
        }

        with app.test_client() as client:
            with patch("abstracts_explorer.web_ui.app.json") as mock_json:
                mock_json.loads.return_value = mock_result
                with patch(
                    "abstracts_explorer.mcp.get_topic_evolution",
                    return_value='{"topic": "transformers"}',
                ):
                    response = client.post(
                        "/api/topic-evolution",
                        json={"topic_keywords": "transformers", "conferences": ["NeurIPS"]},
                    )

                    assert response.status_code == 200

    def test_topic_evolution_missing_keywords(self):
        """Test topic-evolution returns 400 for missing topic_keywords."""
        from abstracts_explorer.web_ui.app import app

        with app.test_client() as client:
            response = client.post(
                "/api/topic-evolution",
                json={"conferences": ["NeurIPS"]},
            )

            assert response.status_code == 400
            data = response.get_json()
            assert "error" in data

    def test_topic_evolution_error_handling(self):
        """Test topic-evolution handles errors."""
        from abstracts_explorer.web_ui.app import app

        with app.test_client() as client:
            with patch("abstracts_explorer.web_ui.app.json") as mock_json:
                mock_json.loads.side_effect = Exception("Parse error")
                with patch(
                    "abstracts_explorer.mcp.get_topic_evolution",
                    return_value="{}",
                ):
                    response = client.post(
                        "/api/topic-evolution",
                        json={"topic_keywords": "test"},
                    )

                    assert response.status_code == 500
                    data = response.get_json()
                    assert "error" in data


class TestExportInterestingPapersPriorities:
    """Tests for the interesting-paper export rating format."""

    def test_export_rejects_legacy_scalar_priorities(self):
        from abstracts_explorer.web_ui.app import app

        with app.test_client() as client:
            response = client.post(
                "/api/export/interesting-papers",
                json={
                    "paper_ids": ["p1"],
                    "priorities": {"p1": 5},
                },
            )

        assert response.status_code == 400
        data = response.get_json()
        assert "error" in data
        assert "Invalid rating format" in data["error"]

    def test_export_accepts_dict_priorities(self):
        import io

        from abstracts_explorer.web_ui.app import app

        paper = {
            "uid": "p1",
            "title": "Paper",
            "year": 2026,
            "conference": "ICLR",
        }

        with app.test_client() as client:
            with patch("abstracts_explorer.web_ui.request_services.get_database") as mock_get_db:
                with patch("abstracts_explorer.web_ui.app.export_papers_to_zip") as mock_export:
                    mock_db = Mock()
                    mock_db.get_papers_by_uids.return_value = [paper]
                    mock_get_db.return_value = mock_db
                    mock_export.return_value = io.BytesIO(b"zip-bytes")

                    response = client.post(
                        "/api/export/interesting-papers",
                        json={
                            "paper_ids": ["p1"],
                            "priorities": {"p1": {"priority": 5, "searchTerm": "llms"}},
                        },
                    )

        assert response.status_code == 200
        mock_export.assert_called_once()
        exported_papers = mock_export.call_args.args[0]
        assert exported_papers[0]["priority"] == 5
        assert exported_papers[0]["searchTerm"] == "llms"


class TestWebInputHardeningAndRateLimits:
    """Tests for bounded API inputs, 413 handling, and client rate limiting."""

    def test_payload_too_large_returns_json_413(self, client):
        old_limit = flask_app.config.get("MAX_CONTENT_LENGTH")
        flask_app.config["MAX_CONTENT_LENGTH"] = 10
        try:
            response = client.post(
                "/api/search",
                data=json.dumps({"query": "a" * 100}),
                content_type="application/json",
            )
        finally:
            flask_app.config["MAX_CONTENT_LENGTH"] = old_limit

        assert response.status_code == 413
        assert response.get_json()["error"] == "Request body too large"

    def test_search_rejects_too_many_filters(self, client):
        response = client.post(
            "/api/search",
            json={"query": "test", "conferences": [str(i) for i in range(101)]},
        )
        assert response.status_code == 400
        assert "at most" in response.get_json()["error"]

    def test_chat_rejects_oversized_message(self, client):
        response = client.post("/api/chat", json={"message": "x" * 8001})
        assert response.status_code == 400
        assert "at most" in response.get_json()["error"]

    def test_search_rejects_non_finite_distance(self, client):
        response = client.post(
            "/api/search",
            json={"query": "test", "use_embeddings": True, "distance_threshold": "NaN"},
        )
        assert response.status_code == 400
        assert "finite" in response.get_json()["error"]

    def test_custom_cluster_rejects_invalid_distance(self, client):
        response = client.post("/api/clusters/search", json={"query": "test", "distance": "abc"})
        assert response.status_code == 400
        assert "number" in response.get_json()["error"]

    def test_expensive_endpoint_rate_limit_returns_429(self, client):
        mock_db = MagicMock()
        mock_db.find_paper_ids_within_distance.return_value = []
        mock_config = Mock(web_rate_limit_per_minute=2)
        payload = {"query": "test", "conference": "NeurIPS", "year": 2025}

        with patch("abstracts_explorer.web_ui.rate_limit.get_config", return_value=mock_config):
            with patch.object(
                web_services,
                "get_embeddings_manager",
                return_value=Mock(generate_query_embedding=Mock(return_value=[])),
            ):
                with patch.object(web_services, "get_database", return_value=mock_db):
                    first = client.post("/api/clusters/search", json=payload)
                    second = client.post("/api/clusters/search", json=payload)
                    third = client.post("/api/clusters/search", json=payload)

        assert first.status_code == 200
        assert second.status_code == 200
        assert third.status_code == 429
        assert third.headers["Retry-After"]

    def test_rate_limit_zero_disables_limiting(self, client):
        mock_db = MagicMock()
        mock_db.find_paper_ids_within_distance.return_value = []
        mock_config = Mock(web_rate_limit_per_minute=0)
        payload = {"query": "test", "conference": "NeurIPS", "year": 2025}

        with patch("abstracts_explorer.web_ui.rate_limit.get_config", return_value=mock_config):
            with patch.object(
                web_services,
                "get_embeddings_manager",
                return_value=Mock(generate_query_embedding=Mock(return_value=[])),
            ):
                with patch.object(web_services, "get_database", return_value=mock_db):
                    responses = [client.post("/api/clusters/search", json=payload) for _ in range(5)]

        assert all(response.status_code == 200 for response in responses)

    def test_conference_route_database_error_returns_503(self, client):
        with patch.object(web_services, "get_database", side_effect=DatabaseError("db down")):
            response = client.get("/neurips")

        assert response.status_code == 503
        assert b"temporarily unavailable" in response.data

    def test_robots_txt_returns_404(self, client):
        mock_db = MagicMock()
        mock_db.resolve_conference_for_url.return_value = {
            "conference": None,
            "error": {"message": "Conference 'robots.txt' not found.", "available_conferences": []},
            "reason": "not_found",
        }
        with patch.object(web_services, "get_database", return_value=mock_db):
            response = client.get("/robots.txt")

        assert response.status_code == 404


class TestHttpCaching:
    """Phase B transport and HTTP caching behavior."""

    @staticmethod
    def _cluster_payload(n_points: int = 3000) -> dict:
        """Build a cache payload that is large enough to trigger gzip."""
        points = [
            {"id": f"p{index}", "x": float(index), "y": float(index), "cluster": 0, "location": "Poster"}
            for index in range(n_points)
        ]
        return {
            "points": points,
            "statistics": {"n_clusters": 1, "cluster_sizes": {0: n_points}, "total_papers": n_points},
            "cluster_labels": {"0": "A"},
            "cluster_descriptions": {"0": "A desc."},
            "cluster_keywords": {"0": ["a"]},
            "cluster_centers": {"0": {"x": 0.0, "y": 0.0}},
            "hierarchy": {
                "method": "bertopic",
                "n_topics": 1,
                "tree": [
                    {
                        "id": 10,
                        "topics": [0],
                        "label": "Parent",
                        "description": "Parent desc.",
                        "distance": 0.1,
                        "center": {"x": 0.0, "y": 0.0},
                    }
                ],
            },
        }

    @staticmethod
    def _mock_compute_db(payload: dict, row_id: int = 42) -> Mock:
        mock_db = Mock()
        mock_db.get_clustering_cache.return_value = payload
        return mock_db

    def _post_compute(self, client, mock_db, payload=None, headers=None):
        with patch.object(web_services, "get_database", return_value=mock_db):
            with patch("abstracts_explorer.web_ui.request_services.get_config") as mock_config:
                mock_config.return_value = Mock(embedding_model="test-model")
                return client.post("/api/clusters", json=payload or {}, headers=headers or {})

    def test_large_json_response_is_gzipped_when_accepted(self, client):
        payload = self._cluster_payload()
        response = self._post_compute(client, self._mock_compute_db(payload), headers={"Accept-Encoding": "gzip"})

        assert response.status_code == 200
        assert response.headers.get("Content-Encoding") == "gzip"
        assert "Accept-Encoding" in response.headers.get("Vary", "")
        decoded = json.loads(gzip.decompress(response.data))
        assert len(decoded["points"]) == len(payload["points"])

    def test_large_json_response_not_gzipped_without_accept_encoding(self, client):
        payload = self._cluster_payload()
        response = self._post_compute(client, self._mock_compute_db(payload))

        assert response.status_code == 200
        assert response.headers.get("Content-Encoding") is None
        assert len(response.get_json()["points"]) == len(payload["points"])

    def test_small_metadata_response_not_gzipped(self, client):
        mock_db = Mock()
        mock_db.get_year_counts.return_value = {2024: {"total_papers": 5}}
        with patch.object(web_services, "get_database", return_value=mock_db):
            response = client.get("/api/papers-per-year", headers={"Accept-Encoding": "gzip"})

        assert response.status_code == 200
        assert response.headers.get("Content-Encoding") is None

    def test_metadata_endpoint_sets_ttl_and_etag(self, client):
        mock_db = Mock()
        mock_db.get_year_counts.return_value = {2024: {"total_papers": 5}}
        with patch.object(web_services, "get_database", return_value=mock_db):
            response = client.get("/api/papers-per-year")

        assert response.status_code == 200
        assert "public" in response.headers.get("Cache-Control", "")
        assert "max-age=60" in response.headers.get("Cache-Control", "")
        assert response.headers.get("ETag")

    def test_metadata_endpoint_honors_if_none_match(self, client):
        mock_db = Mock()
        mock_db.get_year_counts.return_value = {2024: {"total_papers": 5}}
        with patch.object(web_services, "get_database", return_value=mock_db):
            first = client.get("/api/papers-per-year")
            etag = first.headers.get("ETag")
            second = client.get("/api/papers-per-year", headers={"If-None-Match": etag})

        assert second.status_code == 304
        assert second.headers.get("ETag") == etag
        assert second.data == b""

    def test_metadata_cache_endpoint_set_covers_all_targets(self):
        from abstracts_explorer.web_ui.constants import METADATA_CACHE_ENDPOINTS

        assert set(METADATA_CACHE_ENDPOINTS) == {
            "available-filters",
            "filters",
            "stats",
            "papers-per-year",
            "embedding-model-check",
        }

    def test_post_search_stays_no_store(self, client):
        response = client.post("/api/search", json={"query": ""})

        assert response.headers.get("Cache-Control") == "no-store"
        assert response.headers.get("ETag") is None

    def test_unlisted_get_stays_no_store(self, client):
        mock_db = Mock()
        mock_db.get_paper_by_uid.return_value = None
        with patch.object(web_services, "get_database", return_value=mock_db):
            response = client.get("/api/paper/unknown")

        assert response.headers.get("Cache-Control") == "no-store"


class TestPhase1CorrectnessRegressions:
    """Regression tests for Phase 1 correctness fixes."""

    def test_search_rejects_whitespace_only_query(self, client):
        response = client.post("/api/search", json={"query": "   "})

        assert response.status_code == 400
        assert "error" in response.get_json()

    def test_search_treats_string_false_as_false(self, client):
        mock_db = Mock()
        mock_db.search.return_value = []

        with (
            patch.object(web_services, "get_database", return_value=mock_db),
            patch.object(web_services, "get_embeddings_manager") as mock_embeddings,
        ):
            response = client.post("/api/search", json={"query": "test", "use_embeddings": "false"})

        assert response.status_code == 200
        mock_embeddings.assert_not_called()

    def test_chat_rejects_whitespace_only_message(self, client):
        response = client.post("/api/chat", json={"message": "   "})

        assert response.status_code == 400
        assert "error" in response.get_json()

    def test_chat_treats_string_false_reset_as_false(self):
        from abstracts_explorer.web_ui.request_services import _reset_rag_chat_local

        _reset_rag_chat_local()
        with patch("abstracts_explorer.web_ui.request_services.get_config") as mock_config:
            mock_config.return_value = Mock(max_context_papers=5)
            with patch("abstracts_explorer.web_ui.request_services.get_database") as mock_get_db:
                mock_get_db.return_value = Mock(get_conferences=Mock(return_value=[]))
                with patch("abstracts_explorer.web_ui.app.services.chat_session") as mock_chat_session:
                    mock_chat_session.return_value.__enter__.return_value.query_stream.return_value = iter([])
                    with flask_app.test_client() as local_client:
                        local_client.post("/api/chat", json={"message": "Hello", "reset": "false"})

        assert mock_chat_session.call_args.kwargs["reset"] is False

    def test_custom_cluster_search_rejects_whitespace_query(self, client):
        response = client.post("/api/clusters/search", json={"query": "   "})

        assert response.status_code == 400
        assert "error" in response.get_json()

    def test_topic_evolution_rejects_whitespace_keywords(self, client):
        response = client.post("/api/topic-evolution", json={"topic_keywords": "   "})

        assert response.status_code == 400
        assert "error" in response.get_json()

    def test_topic_evolution_tool_error_returns_error_status(self, client):
        from abstracts_explorer.mcp.errors import ToolError

        with patch(
            "abstracts_explorer.mcp.get_topic_evolution",
            side_effect=ToolError("backend unavailable"),
        ):
            response = client.post("/api/topic-evolution", json={"topic_keywords": "transformers"})

        assert response.status_code >= 500
        assert "backend unavailable" in response.get_json()["error"]

    def test_compute_clusters_rejects_empty_tree_even_with_centers(self):
        cached_results = {
            "points": [],
            "statistics": {"n_clusters": 0, "total_papers": 0},
            "cluster_centers": {},
            "hierarchy": {"method": "bertopic", "n_topics": 0, "tree": []},
        }

        with flask_app.test_client() as local_client:
            with patch("abstracts_explorer.web_ui.request_services.get_database") as mock_get_db:
                with patch("abstracts_explorer.web_ui.request_services.get_config") as mock_config:
                    mock_config.return_value = Mock(embedding_model="test-model")
                    mock_db = Mock()
                    mock_db.get_clustering_cache.return_value = cached_results
                    mock_get_db.return_value = mock_db

                    response = local_client.post("/api/clusters", json={})

        assert response.status_code == 409
        assert "precomputed centers" in response.get_json()["error"]

    def test_filter_cluster_results_ignores_malformed_cluster_ids(self):
        import importlib

        app_module = importlib.import_module("abstracts_explorer.web_ui.app")

        cached = {
            "points": [
                {"id": "p1", "cluster": "not-an-int", "x": 0.0, "y": 0.0, "location": "Poster"},
            ],
            "statistics": {},
            "hierarchy": {},
        }

        with patch.object(app_module, "build_cluster_centers_from_points", return_value={}):
            result = app_module._filter_cluster_results_by_locations(cached, ["Poster"])

        assert result["statistics"]["cluster_sizes"] == {}
        assert result["statistics"]["n_clusters"] == 0

    def test_export_uses_batch_fetch(self):
        import io

        paper = {"uid": "p1", "title": "Paper", "year": 2026, "conference": "ICLR"}

        with flask_app.test_client() as local_client:
            with patch("abstracts_explorer.web_ui.request_services.get_database") as mock_get_db:
                with patch("abstracts_explorer.web_ui.app.export_papers_to_zip") as mock_export:
                    mock_db = Mock()
                    mock_db.get_papers_by_uids.return_value = [paper]
                    mock_get_db.return_value = mock_db
                    mock_export.return_value = io.BytesIO(b"zip-bytes")

                    response = local_client.post(
                        "/api/export/interesting-papers",
                        json={"paper_ids": ["p1"], "priorities": {}},
                    )

        assert response.status_code == 200
        mock_db.get_papers_by_uids.assert_called_once_with(["p1"])
        mock_db.get_paper_by_uid.assert_not_called()

    def test_export_database_error_returns_500(self):
        with flask_app.test_client() as local_client:
            with patch("abstracts_explorer.web_ui.request_services.get_database") as mock_get_db:
                mock_db = Mock()
                mock_db.get_papers_by_uids.side_effect = RuntimeError("Database connection lost")
                mock_get_db.return_value = mock_db

                response = local_client.post(
                    "/api/export/interesting-papers",
                    json={"paper_ids": ["p1"], "priorities": {}},
                )

        assert response.status_code == 500
        assert "error" in response.get_json()


class TestPhase2ApiContracts:
    """Contract guarantees introduced by the Phase 2 web API redesign."""

    def test_unknown_api_route_returns_json_error_with_code(self, client):
        response = client.get("/api/does-not-exist")
        assert response.status_code == 404
        assert response.mimetype == "application/json"
        data = response.get_json()
        assert data["code"] == "not_found"
        assert isinstance(data["error"], str)

    def test_unknown_page_route_returns_html(self, client):
        response = client.get("/this-page-does-not-exist")
        assert response.status_code == 404
        assert response.mimetype == "text/html"

    def test_api_method_not_allowed_returns_json_with_code(self, client):
        response = client.get("/api/chat")
        assert response.status_code == 405
        assert response.mimetype == "application/json"
        assert response.get_json()["code"] == "method_not_allowed"

    def test_search_validation_error_has_code(self, client):
        response = client.post("/api/search", json={"query": "   "})
        assert response.status_code == 400
        assert response.get_json()["code"] == "bad_request"

    def test_search_rejects_out_of_range_year(self, client):
        response = client.post("/api/search", json={"query": "test", "years": [1800]})
        assert response.status_code == 400
        assert response.get_json()["code"] == "bad_request"

    def test_clusters_read_route_accepts_get(self, client):
        mock_db = Mock()
        mock_db.get_clustering_cache.return_value = None
        with patch.object(web_services, "get_database", return_value=mock_db):
            with patch("abstracts_explorer.web_ui.request_services.get_config") as mock_config:
                mock_config.return_value = Mock(embedding_model="test-model")
                response = client.get("/api/clusters?conferences=NeurIPS&years=2025")

        assert response.status_code == 404
        assert response.get_json()["code"] == "not_found"
        mock_db.get_clustering_cache.assert_called_once()

    def test_stats_accepts_plural_locations(self, client):
        mock_db = MagicMock()
        mock_db.get_stats.return_value = {"total_papers": 1}
        with patch.object(web_services, "get_database", return_value=mock_db):
            response = client.get("/api/stats?conference=NeurIPS&year=2025&locations=Poster")

        assert response.status_code == 200
        assert mock_db.get_stats.call_args.kwargs["locations"] == ["Poster"]

    def test_filters_accepts_plural_locations(self, client):
        mock_db = MagicMock()
        mock_db.get_sessions.return_value = []
        with patch.object(web_services, "get_database", return_value=mock_db):
            response = client.get("/api/filters?conference=NeurIPS&year=2025&locations=Poster")

        assert response.status_code == 200
        assert mock_db.get_sessions.call_args.kwargs["location"] == "Poster"

    def test_donate_data_accepts_snake_case_paper_priorities(self, client):
        response = client.post("/api/donate-data", json={"paper_priorities": {}})
        assert response.status_code == 400
        assert response.get_json()["code"] == "bad_request"

    def test_donate_data_rejects_camel_case_paper_priorities(self, client):
        response = client.post(
            "/api/donate-data",
            json={"paperPriorities": {"p1": {"priority": 5, "searchTerm": "x"}}},
        )
        assert response.status_code == 400

    def test_filter_cluster_results_does_not_mutate_input(self):
        import importlib

        app_module = importlib.import_module("abstracts_explorer.web_ui.app")
        cached = {
            "points": [
                {"id": "p1", "cluster": 0, "x": 0.0, "y": 0.0, "location": "Poster"},
                {"id": "p2", "cluster": 0, "x": 1.0, "y": 1.0, "location": "Oral"},
            ],
            "statistics": {"total_papers": 2},
            "cluster_centers": {"0": {"x": 0.5, "y": 0.5}},
            "hierarchy": {"tree": []},
        }
        original = json.loads(json.dumps(cached))

        with patch.object(app_module, "build_cluster_centers_from_points", return_value={}):
            result = app_module._filter_cluster_results_by_locations(cached, ["Poster"])

        assert cached == original
        assert result["statistics"]["total_papers"] == 1
        assert len(cached["points"]) == 2

    @pytest.mark.parametrize(
        "method,path,payload",
        [
            ("post", "/api/papers/batch", {"paper_ids": ["p1"]}),
            ("post", "/api/export/interesting-papers", {"paper_ids": ["p1"], "priorities": {}}),
            ("post", "/api/donate-data", {"paper_priorities": {"p1": {"priority": 5}}}),
            ("post", "/api/donate-chat", {"rating": "up", "transcript": [{"role": "user", "text": "hi"}]}),
            ("get", "/api/clusters", None),
        ],
    )
    def test_expensive_endpoints_enforce_client_rate_limit(self, client, method, path, payload):
        import importlib

        app_module = importlib.import_module("abstracts_explorer.web_ui.app")

        with patch.object(
            app_module,
            "enforce_client_rate_limit",
            side_effect=app_module.ApiError("Rate limit exceeded", 429),
        ) as mock_limit:
            if method == "get":
                response = client.get(path)
            else:
                response = client.post(path, json=payload)

        assert mock_limit.called
        assert response.status_code == 429
        assert response.get_json()["code"] == "rate_limited"
