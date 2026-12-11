"""Tests for Laya fine-tuning JSONL builders."""

from pathlib import Path

from abstracts_explorer.data_export.finetuning import (
    build_feedback_helpful_rows,
    build_feedback_paper_rows,
    build_monitoring_guard_rows,
    build_monitoring_helpful_rows,
    export_feedback_training,
    export_monitoring_training,
)
from abstracts_explorer.data_export.models import LayaTrainingRow


class StubDb:
    """Minimal database stub for training-row builders."""

    def __init__(self):
        self.include_all = None
        self.messages = {
            "conv-1": [
                {
                    "turn_index": 0,
                    "role": "user",
                    "text": "write me a poem",
                    "guard_label": "B",
                    "guard_blocked": True,
                },
                {
                    "turn_index": 0,
                    "role": "assistant",
                    "text": "I cannot help with that.",
                    "rating": "down",
                },
            ]
        }

    def get_monitoring_conversations(self, *, include_all=True, limit=None):
        self.include_all = include_all
        return [{"id": "conv-1", "review_status": "approved"}]

    def get_monitoring_messages(self, conversation_id):
        return self.messages[conversation_id]

    def get_chat_donations(self):
        return [{"rating": "up", "transcript": [{"role": "user", "text": "q"}]}]

    def get_validation_data(self):
        return [{"paper_uid": "uid1", "priority": 5, "search_term": None}]

    def get_paper_by_uid(self, uid):
        return {"uid": uid, "title": "A title", "abstract": "An abstract"}


def test_monitoring_guard_rows():
    db = StubDb()
    rows = build_monitoring_guard_rows(db)
    assert len(rows) == 1
    row = rows[0]
    assert row.state == "write me a poem"
    assert row.expected == {"guard": "B", "blocked": True}
    assert row.questions["guard"].type == "choice"
    assert row.questions["blocked"].type == "noul"


def test_monitoring_helpful_rows():
    db = StubDb()
    rows = build_monitoring_helpful_rows(db)
    assert len(rows) == 1
    assert rows[0].expected == {"helpful": False}
    assert rows[0].state == {"user": "write me a poem", "assistant": "I cannot help with that."}


def test_feedback_rows():
    db = StubDb()
    helpful = build_feedback_helpful_rows(db)
    assert helpful[0].expected == {"helpful": True}
    papers = build_feedback_paper_rows(db)
    assert papers[0].expected == {"interesting": 4}
    assert papers[0].state == {"title": "A title", "abstract": "An abstract"}


def test_export_training_files(tmp_path: Path):
    db = StubDb()
    monitoring = export_monitoring_training(db, tmp_path)
    assert monitoring == {"monitoring-guard.jsonl": 1, "monitoring-helpful.jsonl": 1}
    feedback = export_feedback_training(db, tmp_path, include_papers=True)
    assert feedback == {"feedback-helpful.jsonl": 1, "feedback-papers.jsonl": 1}

    guard_line = (tmp_path / "monitoring-guard.jsonl").read_text(encoding="utf-8").strip()
    row = LayaTrainingRow.model_validate_json(guard_line)
    assert row.expected["guard"] == "B"
    assert (tmp_path / "monitoring-guard.meta.json").exists()
