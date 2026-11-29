"""Tests for web_ui/api_utils.py."""

import logging

import httpx2
import pytest
from flask import Flask, jsonify, request

from abstracts_explorer.utils.read_only import ReadOnlyError
from abstracts_explorer.web_ui.api_utils import (
    ApiError,
    api_error_handler,
    coerce_bool,
    coerce_paper_priorities,
    coerce_rating,
    coerce_year_list,
    get_conference_year_params,
    get_int_param,
    get_json_object,
)


class RateLimitError(Exception):
    """Fake OpenAI-style rate-limit error for error mapping tests."""

    status_code = 429


@pytest.fixture
def app():
    """Create a Flask app with routes exercising the shared API helpers."""
    test_app = Flask(__name__)

    @test_app.route("/ok")
    @api_error_handler
    def ok():
        return jsonify({"ok": True})

    @test_app.route("/controlled")
    @api_error_handler
    def controlled():
        raise ApiError("invalid value", 400)

    @test_app.route("/controlled-server")
    @api_error_handler
    def controlled_server():
        raise ApiError("storage unavailable")

    @test_app.route("/boom")
    @api_error_handler
    def boom():
        raise RuntimeError("kaboom")

    @test_app.route("/read-only")
    @api_error_handler
    def read_only_route():
        raise ReadOnlyError("Cannot write in read-only mode")

    @test_app.route("/timeout")
    @api_error_handler
    def timeout():
        raise httpx2.ReadTimeout("backend timed out")

    @test_app.route("/unavailable")
    @api_error_handler
    def unavailable():
        raise httpx2.ConnectError("connection refused")

    @test_app.route("/rate-limited")
    @api_error_handler
    def rate_limited():
        raise RateLimitError("backend returned 429")

    @test_app.route("/rate-limited-chained")
    @api_error_handler
    def rate_limited_chained():
        try:
            raise RateLimitError("backend returned 429")
        except RateLimitError as exc:
            raise RuntimeError("wrapped by the RAG layer") from exc

    @test_app.route("/hidden")
    @api_error_handler(error_message="Something failed")
    def hidden():
        raise RuntimeError("secret detail")

    @test_app.route("/int")
    @api_error_handler
    def int_route():
        return jsonify({"value": get_int_param(request, "value")})

    @test_app.route("/int-default")
    @api_error_handler
    def int_default_route():
        return jsonify({"value": get_int_param(request, "value", 7)})

    @test_app.route("/conference-year")
    @api_error_handler
    def conference_year_route():
        conference, year = get_conference_year_params(request)
        return jsonify({"conference": conference, "year": year})

    return test_app


@pytest.fixture
def client(app):
    """Create a test client for the helper test app."""
    return app.test_client()


class TestGetIntParam:
    """Tests for get_int_param."""

    def test_returns_parsed_int(self, app):
        with app.test_request_context("/?value=42"):
            assert get_int_param(request, "value") == 42

    def test_missing_returns_none_by_default(self, app):
        with app.test_request_context("/"):
            assert get_int_param(request, "value") is None

    def test_missing_returns_custom_default(self, app):
        with app.test_request_context("/"):
            assert get_int_param(request, "value", 7) == 7

    def test_empty_returns_default(self, app):
        with app.test_request_context("/?value="):
            assert get_int_param(request, "value", 7) == 7

    def test_invalid_raises_api_error(self, app):
        with app.test_request_context("/?year=not-a-year"):
            with pytest.raises(ApiError) as exc_info:
                get_int_param(request, "year")
        assert exc_info.value.status_code == 400
        assert "Invalid year parameter" in exc_info.value.message


class TestGetConferenceYearParams:
    """Tests for get_conference_year_params."""

    def test_returns_conference_and_year(self, app):
        with app.test_request_context("/?conference=NeurIPS&year=2025"):
            assert get_conference_year_params(request) == ("NeurIPS", 2025)

    def test_missing_values_are_none(self, app):
        with app.test_request_context("/"):
            assert get_conference_year_params(request) == (None, None)

    def test_empty_values_are_none(self, app):
        with app.test_request_context("/?conference=&year="):
            assert get_conference_year_params(request) == (None, None)

    def test_only_conference(self, app):
        with app.test_request_context("/?conference=ICLR"):
            assert get_conference_year_params(request) == ("ICLR", None)

    def test_invalid_year_raises_api_error(self, app):
        with app.test_request_context("/?year=invalid"):
            with pytest.raises(ApiError) as exc_info:
                get_conference_year_params(request)
        assert exc_info.value.status_code == 400


class TestApiErrorHandler:
    """Tests for the api_error_handler decorator."""

    def test_successful_response_passes_through(self, client):
        response = client.get("/ok")
        assert response.status_code == 200
        assert response.get_json() == {"ok": True}

    def test_api_error_returns_status_and_message(self, client):
        response = client.get("/controlled")
        assert response.status_code == 400
        assert response.get_json() == {"error": "invalid value", "code": "bad_request"}

    def test_api_error_defaults_to_500(self, client):
        response = client.get("/controlled-server")
        assert response.status_code == 500
        assert response.get_json() == {"error": "storage unavailable", "code": "internal_error"}

    def test_read_only_error_returns_403(self, client):
        response = client.get("/read-only")
        assert response.status_code == 403
        assert response.get_json() == {"error": "Cannot write in read-only mode", "code": "read_only"}

    def test_unexpected_exception_returns_500(self, client):
        response = client.get("/boom")
        assert response.status_code == 500
        assert response.get_json() == {
            "error": "Something went wrong while processing your request. Please try again.",
            "code": "internal_error",
        }

    def test_timeout_returns_friendly_504(self, client):
        response = client.get("/timeout")
        assert response.status_code == 504
        assert "took too long" in response.get_json()["error"]

    def test_connection_error_returns_friendly_503(self, client):
        response = client.get("/unavailable")
        assert response.status_code == 503
        assert "temporarily unavailable" in response.get_json()["error"]

    def test_rate_limit_returns_429_with_backoff_details(self, client):
        response = client.get("/rate-limited")
        assert response.status_code == 429
        message = response.get_json()["error"]
        assert "rate-limit" in message
        assert "429" in message
        assert "backoff" in message
        assert "shared cooldown" in message
        assert "attempts" in message
        assert response.headers["Retry-After"]

    def test_rate_limit_detected_through_exception_chain(self, client):
        response = client.get("/rate-limited-chained")
        assert response.status_code == 429
        assert "rate-limit" in response.get_json()["error"]

    def test_timeout_after_recent_rate_limit_mentions_backoff(self, client):
        from abstracts_explorer.rate_limiter import record_rate_limit

        record_rate_limit(45.0)
        response = client.get("/timeout")
        assert response.status_code == 504
        message = response.get_json()["error"]
        assert "took too long" in message
        assert "rate-limiting" in message
        assert "45s" in message

    def test_timeout_without_rate_limit_is_plain(self, client):
        from abstracts_explorer.rate_limiter import reset_last_rate_limit

        reset_last_rate_limit()
        response = client.get("/timeout")
        assert response.status_code == 504
        assert "rate-limiting" not in response.get_json()["error"]

    def test_unexpected_exception_hides_raw_details(self, client):
        response = client.get("/boom")
        assert "kaboom" not in response.get_json()["error"]

    def test_custom_error_message_hides_details(self, client):
        response = client.get("/hidden")
        assert response.status_code == 500
        assert response.get_json() == {"error": "Something failed", "code": "internal_error"}

    def test_timeout_is_logged_as_error(self, client, caplog):
        with caplog.at_level(logging.ERROR):
            client.get("/timeout")
        assert any(
            record.levelno == logging.ERROR and "backend timed out" in record.getMessage()
            for record in caplog.records
        )

    def test_unexpected_exception_is_logged(self, client, caplog):
        with caplog.at_level(logging.ERROR):
            client.get("/boom")
        assert "Error in boom endpoint" in caplog.text
        assert "kaboom" in caplog.text

    def test_client_error_is_not_logged_as_error(self, client, caplog):
        with caplog.at_level(logging.ERROR):
            client.get("/controlled")
        assert "invalid value" not in caplog.text

    def test_param_error_returns_json_400(self, client):
        response = client.get("/int?value=abc")
        assert response.status_code == 400
        assert "Invalid value parameter" in response.get_json()["error"]

    def test_param_helper_route_success(self, client):
        response = client.get("/int?value=12")
        assert response.get_json() == {"value": 12}

    def test_param_helper_route_default(self, client):
        response = client.get("/int-default")
        assert response.get_json() == {"value": 7}

    def test_conference_year_route(self, client):
        response = client.get("/conference-year?conference=ICML&year=2024")
        assert response.get_json() == {"conference": "ICML", "year": 2024}


def test_api_error_default_status():
    """ApiError defaults to HTTP 500."""
    error = ApiError("failure")
    assert error.message == "failure"
    assert error.status_code == 500


@pytest.mark.parametrize("value", [True, "true", "True", "1", 1])
def test_coerce_bool_accepts_truthy_values(value):
    """coerce_bool accepts booleans, truthy strings, and 1."""
    assert coerce_bool(value, "flag") is True


@pytest.mark.parametrize("value", [False, "false", "False", "0", 0])
def test_coerce_bool_accepts_falsy_values(value):
    """coerce_bool treats the string 'false' as false, not truthy."""
    assert coerce_bool(value, "flag") is False


def test_coerce_bool_uses_default_for_none():
    """coerce_bool returns the default when the value is absent."""
    assert coerce_bool(None, "flag", default=True) is True
    assert coerce_bool(None, "flag", default=False) is False


@pytest.mark.parametrize("value", ["yes", "no", "", "truthy", 2, []])
def test_coerce_bool_rejects_ambiguous_values(value):
    """coerce_bool rejects values that are not explicit booleans."""
    with pytest.raises(ApiError) as exc_info:
        coerce_bool(value, "flag")
    assert exc_info.value.status_code == 400
    assert "flag" in exc_info.value.message


class TestErrorEnvelope:
    """Every error response carries the standard envelope and no 2xx status."""

    @pytest.mark.parametrize(
        "path,status,code",
        [
            ("/controlled", 400, "bad_request"),
            ("/controlled-server", 500, "internal_error"),
            ("/read-only", 403, "read_only"),
            ("/boom", 500, "internal_error"),
            ("/timeout", 504, "upstream_timeout"),
            ("/unavailable", 503, "upstream_unavailable"),
            ("/rate-limited", 429, "upstream_rate_limited"),
        ],
    )
    def test_error_envelope_has_string_error_and_code(self, client, path, status, code):
        response = client.get(path)
        assert response.status_code == status
        data = response.get_json()
        assert isinstance(data["error"], str)
        assert data["code"] == code
        assert not 200 <= response.status_code < 300


class TestCoerceRating:
    """Tests for coerce_rating."""

    @pytest.mark.parametrize("value", ["up", "UP", " Down ", "down"])
    def test_accepts_up_and_down(self, value):
        assert coerce_rating(value) in ("up", "down")

    @pytest.mark.parametrize("value", [None, "", "sideways", 1, True])
    def test_rejects_invalid_ratings(self, value):
        with pytest.raises(ApiError) as exc_info:
            coerce_rating(value)
        assert exc_info.value.status_code == 400


class TestCoerceYearList:
    """Tests for coerce_year_list."""

    def test_accepts_bounded_years(self):
        assert coerce_year_list([2020, 2024], "years") == [2020, 2024]

    @pytest.mark.parametrize("value", [[1899], [2101], [-1], ["abc"]])
    def test_rejects_out_of_range_or_non_integer_years(self, value):
        with pytest.raises(ApiError) as exc_info:
            coerce_year_list(value, "years")
        assert exc_info.value.status_code == 400


class TestCoercePaperPriorities:
    """Tests for coerce_paper_priorities."""

    def test_normalizes_valid_entries(self):
        result = coerce_paper_priorities({"p1": {"priority": "5", "searchTerm": "llm"}})
        assert result == {"p1": {"priority": 5, "searchTerm": "llm"}}

    def test_accepts_empty_mapping(self):
        assert coerce_paper_priorities({}) == {}
        assert coerce_paper_priorities(None) == {}

    @pytest.mark.parametrize("value", [["bad"], "bad", 5])
    def test_rejects_non_object(self, value):
        with pytest.raises(ApiError) as exc_info:
            coerce_paper_priorities(value)
        assert exc_info.value.status_code == 400

    def test_rejects_scalar_entry(self):
        with pytest.raises(ApiError) as exc_info:
            coerce_paper_priorities({"p1": 5})
        assert "Invalid rating format" in exc_info.value.message

    @pytest.mark.parametrize("priority", [-1, 6, "high"])
    def test_rejects_invalid_priority(self, priority):
        with pytest.raises(ApiError) as exc_info:
            coerce_paper_priorities({"p1": {"priority": priority}})
        assert exc_info.value.status_code == 400

    def test_rejects_too_many_entries(self):
        with pytest.raises(ApiError) as exc_info:
            coerce_paper_priorities({"p": {}}, max_entries=0)
        assert exc_info.value.status_code == 400


class TestGetJsonObject:
    """Tests for get_json_object error nuances."""

    @pytest.fixture
    def json_app(self):
        test_app = Flask(__name__)

        @test_app.route("/json", methods=["POST"])
        @api_error_handler
        def json_route():
            return jsonify(get_json_object())

        return test_app

    def test_accepts_json_object(self, json_app):
        response = json_app.test_client().post("/json", json={"a": 1})
        assert response.status_code == 200
        assert response.get_json() == {"a": 1}

    def test_missing_body_returns_missing_body_code(self, json_app):
        response = json_app.test_client().post("/json")
        assert response.status_code == 400
        assert response.get_json()["code"] == "missing_body"

    def test_wrong_content_type_returns_415(self, json_app):
        response = json_app.test_client().post("/json", data="hello", content_type="text/plain")
        assert response.status_code == 415
        assert response.get_json()["code"] == "unsupported_media_type"

    def test_malformed_json_returns_invalid_json(self, json_app):
        response = json_app.test_client().post("/json", data="{not json", content_type="application/json")
        assert response.status_code == 400
        assert response.get_json()["code"] == "invalid_json"

    def test_non_object_json_returns_invalid_json(self, json_app):
        response = json_app.test_client().post("/json", json=[1, 2, 3])
        assert response.status_code == 400
        assert response.get_json()["code"] == "invalid_json"
