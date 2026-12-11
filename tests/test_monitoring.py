"""Tests for the monitoring database repositories and persistence service."""

from datetime import date

import pytest

from abstracts_explorer.monitoring.constants import (
    REVIEW_STATUS_APPROVED,
    REVIEW_STATUS_PENDING,
    REVIEW_STATUS_REJECTED,
)
from abstracts_explorer.monitoring.service import persist_chat_turn, record_guard_telemetry
from abstracts_explorer.config import get_config
from abstracts_explorer.data_export import export_monitoring_jsonl, import_monitoring_jsonl

_GUARD = {
    "blocked": False,
    "checked": True,
    "label": "A",
    "scope_probability": 0.95,
    "jailbreak_probability": 0.01,
    "reason": "allowed",
}


@pytest.fixture
def pii_regex_only(monkeypatch):
    """Force regex-only redaction so tests never download a model."""
    monkeypatch.setenv("PII_REDACTION_MODEL", "")
    monkeypatch.setenv("PII_REDACTION_ENABLED", "true")
    get_config(reload=True)
    return get_config()


def test_ensure_conversation_is_idempotent(connected_db):
    assert connected_db.ensure_monitoring_conversation("c1", consent_version="1") is True
    assert connected_db.ensure_monitoring_conversation("c1", consent_version="1") is False
    conversation = connected_db.get_monitoring_conversation("c1")
    assert conversation is not None
    assert conversation["review_status"] == REVIEW_STATUS_PENDING


def test_persist_chat_turn_redacts_and_stores_guard(connected_db, pii_regex_only):
    turn = persist_chat_turn(
        connected_db,
        conversation_id="conv-1",
        user_message="Email me at jane.doe@example.com",
        assistant_message="Sure, jane.doe@example.com",
        guard=_GUARD,
        guard_model="laya:multilingual",
        chat_model="test-model",
        config=pii_regex_only,
    )

    assert turn == 0
    messages = connected_db.get_monitoring_messages("conv-1")
    assert [m["role"] for m in messages] == ["user", "assistant"]
    user = messages[0]
    assert "jane.doe@example.com" not in user["text"]
    assert user["redaction_applied"] is True
    assert user["guard_label"] == "A"
    assert user["guard_blocked"] is False
    assert messages[1]["guard_label"] is None


def test_second_turn_gets_next_index(connected_db, pii_regex_only):
    persist_chat_turn(
        connected_db,
        conversation_id="conv-2",
        user_message="first",
        assistant_message="answer one",
        guard=_GUARD,
        config=pii_regex_only,
    )
    turn = persist_chat_turn(
        connected_db,
        conversation_id="conv-2",
        user_message="second",
        assistant_message="answer two",
        guard=_GUARD,
        config=pii_regex_only,
    )
    assert turn == 1
    assert len(connected_db.get_monitoring_messages("conv-2")) == 4


def test_rating_and_review(connected_db, pii_regex_only):
    turn = persist_chat_turn(
        connected_db,
        conversation_id="conv-3",
        user_message="q",
        assistant_message="a",
        guard=_GUARD,
        config=pii_regex_only,
    )
    assert connected_db.update_monitoring_rating("conv-3", turn, "up") is True
    assert connected_db.update_monitoring_rating("conv-3", turn, "down") is True
    assert connected_db.update_monitoring_rating("conv-3", 99, "up") is False
    with pytest.raises(ValueError):
        connected_db.update_monitoring_rating("conv-3", turn, "sideways")

    assert connected_db.set_monitoring_review_status("conv-3", REVIEW_STATUS_APPROVED) is True
    assert connected_db.get_monitoring_conversation("conv-3")["review_status"] == REVIEW_STATUS_APPROVED
    with pytest.raises(ValueError):
        connected_db.set_monitoring_review_status("conv-3", "maybe")

    stats = connected_db.get_monitoring_stats()
    assert stats["conversations"] == 1
    assert stats["by_review_status"][REVIEW_STATUS_APPROVED] == 1
    assert stats["rated_down"] == 1


def test_export_only_approved(connected_db, pii_regex_only):
    for conversation_id in ("conv-a", "conv-b"):
        persist_chat_turn(
            connected_db,
            conversation_id=conversation_id,
            user_message="q",
            assistant_message="a",
            guard=_GUARD,
            config=pii_regex_only,
        )
    connected_db.set_monitoring_review_status("conv-a", REVIEW_STATUS_APPROVED)
    connected_db.set_monitoring_review_status("conv-b", REVIEW_STATUS_REJECTED)

    approved = connected_db.export_monitoring_dataset(only_approved=True)
    assert [entry["conversation"]["id"] for entry in approved] == ["conv-a"]

    everything = connected_db.export_monitoring_dataset(only_approved=False)
    assert len(everything) == 2


def test_delete_and_purge(connected_db, pii_regex_only):
    persist_chat_turn(
        connected_db,
        conversation_id="conv-del",
        user_message="q",
        assistant_message="a",
        guard=_GUARD,
        config=pii_regex_only,
    )
    assert connected_db.delete_monitoring_conversation("conv-del") == 1
    assert connected_db.get_monitoring_messages("conv-del") == []

    persist_chat_turn(
        connected_db,
        conversation_id="conv-old",
        user_message="q",
        assistant_message="a",
        guard=_GUARD,
        config=pii_regex_only,
    )
    assert connected_db.purge_monitoring_conversations(0) == 1
    assert connected_db.get_monitoring_conversation("conv-old") is None


def test_jsonl_export_import_round_trip(connected_db, pii_regex_only, tmp_path):
    persist_chat_turn(
        connected_db,
        conversation_id="conv-jsonl",
        user_message="question",
        assistant_message="answer",
        guard=_GUARD,
        config=pii_regex_only,
    )
    connected_db.record_guard_telemetry(
        day=date(2026, 1, 1),
        source="web",
        guard_model="laya",
        guard_label="A",
        guard_reason="allowed",
        guard_blocked=False,
        guard_checked=True,
        scope_probability=0.9,
        jailbreak_probability=0.1,
    )

    path = tmp_path / "monitoring.jsonl"
    count, counts = export_monitoring_jsonl(connected_db, path, include_unreviewed=True)
    assert count == 4
    assert counts == {"conversation": 1, "message": 2, "guard_telemetry": 1}
    assert path.exists()

    connected_db.purge_monitoring_conversations(0)
    assert connected_db.get_monitoring_conversation("conv-jsonl") is None

    result = import_monitoring_jsonl(connected_db, path)
    assert result["conversations"] == 1
    assert result["messages"] == 2
    assert len(connected_db.get_monitoring_messages("conv-jsonl")) == 2

    again = import_monitoring_jsonl(connected_db, path)
    assert again["conversations"] == 0
    assert again["messages"] == 0
    assert again["skipped"] >= 1


def test_guard_telemetry_aggregates(connected_db):
    connected_db.record_guard_telemetry(
        day=date(2026, 1, 1),
        source="web",
        guard_model="laya",
        guard_label="A",
        guard_reason="allowed",
        guard_blocked=False,
        guard_checked=True,
        scope_probability=0.9,
        jailbreak_probability=0.1,
    )
    connected_db.record_guard_telemetry(
        day=date(2026, 1, 1),
        source="web",
        guard_model="laya",
        guard_label="A",
        guard_reason="allowed",
        guard_blocked=False,
        guard_checked=True,
        scope_probability=0.7,
        jailbreak_probability=0.3,
    )

    summary = connected_db.get_guard_telemetry_summary()
    assert len(summary) == 1
    bucket = summary[0]
    assert bucket["count"] == 2
    assert bucket["mean_scope_probability"] == pytest.approx(0.8)
    assert bucket["mean_jailbreak_probability"] == pytest.approx(0.2)


def test_record_guard_telemetry_respects_disabled_flag(connected_db, monkeypatch):
    monkeypatch.setenv("GUARD_TELEMETRY_ENABLED", "false")
    get_config(reload=True)
    record_guard_telemetry(connected_db, guard=_GUARD, guard_model="laya")
    assert connected_db.get_guard_telemetry_summary() == []


def test_record_guard_telemetry_when_enabled(connected_db, monkeypatch):
    monkeypatch.setenv("GUARD_TELEMETRY_ENABLED", "true")
    config = get_config(reload=True)
    record_guard_telemetry(connected_db, guard=_GUARD, guard_model="laya", config=config)
    summary = connected_db.get_guard_telemetry_summary()
    assert len(summary) == 1
    assert summary[0]["count"] == 1
