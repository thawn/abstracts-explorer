"""Integration tests for monitoring consent, capture, rating, and erasure endpoints."""

from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest

from abstracts_explorer.monitoring.pii import reset_pii_anonymizer_cache
from abstracts_explorer.config import get_config
from abstracts_explorer.db import DatabaseManager
from tests.conftest import set_test_db
from tests.helpers import sse_final_payload

_FINAL_EVENT = {
    "event": "final",
    "response": "Here is an answer.",
    "papers": [],
    "visualizations": [],
    "metadata": {
        "n_papers": 0,
        "guard": {
            "blocked": False,
            "checked": True,
            "label": "A",
            "scope_probability": 0.93,
            "jailbreak_probability": 0.02,
            "reason": "allowed",
        },
    },
}


@pytest.fixture
def bench_config():
    return SimpleNamespace(
        monitoring_collection_enabled=True,
        monitoring_consent_version="1",
        monitoring_include_unreviewed_default=True,
        max_context_papers=5,
        guard_model="laya:multilingual",
        chat_model="test-model",
        pii_redaction_enabled=True,
        pii_redaction_model=None,
        pii_redaction_strategy="surrogate",
        pii_redaction_device="",
        guard_telemetry_enabled=False,
    )


@pytest.fixture
def bench_client(tmp_path, bench_config):
    set_test_db(tmp_path / "monitoring_web.db")
    get_config(reload=True)
    reset_pii_anonymizer_cache()
    from abstracts_explorer.web_ui.app import app

    app.config["TESTING"] = True
    app.config["SECRET_KEY"] = "test-secret"

    mock_rag = Mock()
    mock_rag.query_stream.return_value = iter([dict(_FINAL_EVENT)])
    mock_rag.close = Mock()

    with patch("abstracts_explorer.web_ui.request_services.get_config", return_value=bench_config):
        with patch("abstracts_explorer.web_ui.request_services.get_rag_chat", return_value=mock_rag):
            with app.test_client() as client:
                yield client


def test_consent_reports_enabled(bench_client):
    response = bench_client.get("/api/monitoring/consent")
    assert response.status_code == 200
    data = response.get_json()
    assert data["enabled"] is True
    assert data["version"] == "1"
    assert data["granted"] is False


def test_consent_grant_returns_conversation_id(bench_client):
    response = bench_client.post("/api/monitoring/consent", json={"granted": True, "version": "1"})
    assert response.status_code == 200
    data = response.get_json()
    assert data["granted"] is True
    assert data["conversation_id"]


def test_consent_version_mismatch_rejected(bench_client):
    response = bench_client.post("/api/monitoring/consent", json={"granted": True, "version": "old"})
    assert response.status_code == 400


def test_chat_persists_redacted_turn_with_guard(bench_client):
    consent = bench_client.post("/api/monitoring/consent", json={"granted": True, "version": "1"}).get_json()
    conversation_id = consent["conversation_id"]

    response = bench_client.post("/api/chat", json={"message": "Email me at jane.doe@example.com"})
    assert response.status_code == 200
    final = sse_final_payload(response.get_data(as_text=True))
    assert final["monitoring"]["conversation_id"] == conversation_id
    assert final["monitoring"]["turn_index"] == 0

    with DatabaseManager() as db:
        messages = db.get_monitoring_messages(conversation_id)
    assert [message["role"] for message in messages] == ["user", "assistant"]
    assert "jane.doe@example.com" not in messages[0]["text"]
    assert messages[0]["guard_label"] == "A"
    assert messages[0]["guard_blocked"] is False


def test_chat_without_consent_is_not_stored(bench_client):
    response = bench_client.post("/api/chat", json={"message": "What topics are trending?"})
    assert response.status_code == 200
    final = sse_final_payload(response.get_data(as_text=True))
    assert "monitoring" not in final

    with DatabaseManager() as db:
        assert db.get_monitoring_stats()["conversations"] == 0


def test_rating_updates_stored_message(bench_client):
    consent = bench_client.post("/api/monitoring/consent", json={"granted": True, "version": "1"}).get_json()
    conversation_id = consent["conversation_id"]
    chat_response = bench_client.post("/api/chat", json={"message": "question"})
    chat_response.get_data()

    response = bench_client.post(
        "/api/monitoring/rating",
        json={"rating": "up", "conversation_id": conversation_id, "turn_index": 0},
    )
    assert response.status_code == 200
    assert response.get_json()["stored"] is True

    with DatabaseManager() as db:
        messages = db.get_monitoring_messages(conversation_id)
    assistant = [message for message in messages if message["role"] == "assistant"][0]
    assert assistant["rating"] == "up"


def test_forget_deletes_and_revokes(bench_client):
    consent = bench_client.post("/api/monitoring/consent", json={"granted": True, "version": "1"}).get_json()
    conversation_id = consent["conversation_id"]
    chat_response = bench_client.post("/api/chat", json={"message": "question"})
    chat_response.get_data()

    response = bench_client.post("/api/monitoring/forget", json={"revoke": True})
    assert response.status_code == 200
    assert response.get_json()["deleted"] == 1

    with DatabaseManager() as db:
        assert db.get_monitoring_conversation(conversation_id) is None
    state = bench_client.get("/api/monitoring/consent").get_json()
    assert state["granted"] is False
