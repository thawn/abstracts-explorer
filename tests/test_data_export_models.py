"""Tests for JSONL export Pydantic models."""

from datetime import datetime, timezone

import pytest
from pydantic import ValidationError

from abstracts_explorer.data_export.jsonl import dumps_jsonl
from abstracts_explorer.data_export.models import (
    ConversationRecord,
    MessageRecord,
    monitoring_record_adapter,
)


def _conversation(**overrides):
    data = {
        "id": "conv-1",
        "source": "web",
        "chat_model": "test-model",
        "consent_version": "1",
        "consented_at": datetime(2026, 1, 1, tzinfo=timezone.utc),
        "started_at": datetime(2026, 1, 1, tzinfo=timezone.utc),
        "ended_at": None,
        "review_status": "approved",
        "donated_at": datetime(2026, 1, 1, tzinfo=timezone.utc),
    }
    data.update(overrides)
    return data


def test_discriminated_union_round_trip():
    record = ConversationRecord(**_conversation())
    parsed = monitoring_record_adapter.validate_json(record.model_dump_json())
    assert isinstance(parsed, ConversationRecord)
    assert parsed.id == "conv-1"
    assert parsed.consented_at == datetime(2026, 1, 1, tzinfo=timezone.utc)


def test_unknown_type_is_rejected():
    with pytest.raises(ValidationError):
        monitoring_record_adapter.validate_json('{"type": "unknown"}')


def test_extra_fields_are_ignored():
    record = MessageRecord.model_validate(
        {
            "conversation_id": "conv-1",
            "turn_index": 0,
            "role": "user",
            "text": "hello",
            "redaction_applied": False,
            "created_at": datetime(2026, 1, 1, tzinfo=timezone.utc),
            "unknown_field": "ignored",
        }
    )
    assert not hasattr(record, "unknown_field")


def test_dumps_jsonl_one_record_per_line():
    first = ConversationRecord(**_conversation(id="a"))
    second = ConversationRecord(**_conversation(id="b"))
    lines = dumps_jsonl([first, second]).splitlines()
    assert len(lines) == 2
    assert monitoring_record_adapter.validate_json(lines[0]).id == "a"
    assert monitoring_record_adapter.validate_json(lines[1]).id == "b"
