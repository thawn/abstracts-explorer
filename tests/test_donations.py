"""Tests for user-feedback JSONL export and import."""

from abstracts_explorer.data_export import export_feedback_jsonl, import_feedback_jsonl


def _seed(db):
    db.donate_chat_transcript("up", [{"role": "user", "text": "q"}, {"role": "assistant", "text": "a"}])
    db.donate_chat_transcript("down", [{"role": "user", "text": "q2"}, {"role": "assistant", "text": "a2"}])
    db.donate_validation_data(
        {"uid1": {"priority": 5, "searchTerm": "ml"}, "uid2": {"priority": 3, "searchTerm": None}}
    )


def test_feedback_jsonl_round_trip(connected_db, tmp_path):
    _seed(connected_db)
    path = tmp_path / "feedback.jsonl"

    count, counts = export_feedback_jsonl(connected_db, path, types="all")
    assert count == 4
    assert counts == {"chat_donation": 2, "validation_data": 2}

    connected_db.delete_chat_donations()
    connected_db.delete_validation_data()
    assert connected_db.get_chat_donation_stats()["total"] == 0

    result = import_feedback_jsonl(connected_db, path, types="all")
    assert result["chat_donations"] == 2
    assert result["validation_data"] == 2
    assert connected_db.get_chat_donation_stats()["total"] == 2
    assert connected_db.get_validation_data_stats()["total"] == 2

    again = import_feedback_jsonl(connected_db, path, types="all")
    assert again["chat_donations"] == 0
    assert again["validation_data"] == 0
    assert again["skipped"] == 4


def test_feedback_jsonl_type_filter(connected_db, tmp_path):
    _seed(connected_db)
    path = tmp_path / "feedback-chat.jsonl"

    count, counts = export_feedback_jsonl(connected_db, path, types="chat")
    assert count == 2
    assert counts == {"chat_donation": 2}

    connected_db.delete_chat_donations()
    result = import_feedback_jsonl(connected_db, path, types="data")
    assert result["chat_donations"] == 0
    assert result["validation_data"] == 0
