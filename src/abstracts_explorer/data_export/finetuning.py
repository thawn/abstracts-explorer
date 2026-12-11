"""
Laya fine-tuning row builders and JSONL export.
"""

from pathlib import Path
from typing import TYPE_CHECKING, Any

from abstracts_explorer.data_export.constants import (
    BLOCKED_QUESTION,
    FEEDBACK_HELPFUL_TRAINING_FILENAME,
    FEEDBACK_PAPERS_TRAINING_FILENAME,
    GUARD_QUESTION,
    HELPFUL_QUESTION,
    MONITORING_GUARD_TRAINING_FILENAME,
    MONITORING_HELPFUL_TRAINING_FILENAME,
    PAPER_INTEREST_QUESTION,
    TRAINING_FORMAT_VERSION,
)
from abstracts_explorer.data_export.jsonl import exported_at, write_jsonl
from abstracts_explorer.data_export.models import (
    ChoiceQuestion,
    LayaTrainingRow,
    NoulQuestion,
    ScoreQuestion,
    TrainingMeta,
)

if TYPE_CHECKING:
    from abstracts_explorer.db import DatabaseManager

_GUARD_LABELS = frozenset({"A", "B", "C"})


def _monitoring_turns(
    db: "DatabaseManager",
    *,
    include_unreviewed: bool,
) -> list[tuple[dict[str, Any], dict[int, dict[str, Any]], dict[int, dict[str, Any]]]]:
    """Return conversations with their user and assistant messages by turn."""
    turns: list[tuple[dict[str, Any], dict[int, dict[str, Any]], dict[int, dict[str, Any]]]] = []
    conversations = db.get_monitoring_conversations(include_all=include_unreviewed)
    for conversation in conversations:
        users: dict[int, dict[str, Any]] = {}
        assistants: dict[int, dict[str, Any]] = {}
        for message in db.get_monitoring_messages(conversation["id"]):
            target = users if message["role"] == "user" else assistants
            target[message["turn_index"]] = message
        turns.append((conversation, users, assistants))
    return turns


def build_monitoring_guard_rows(
    db: "DatabaseManager",
    *,
    include_unreviewed: bool = False,
) -> list[LayaTrainingRow]:
    """
    Build Laya rows for the input guard from monitored user turns.

    Parameters
    ----------
    db : DatabaseManager
        Connected database manager.
    include_unreviewed : bool, optional
        Include pending and rejected conversations.

    Returns
    -------
    list of LayaTrainingRow
        One row per user turn that carries a guard label.
    """
    rows: list[LayaTrainingRow] = []
    guard_question = ChoiceQuestion(**GUARD_QUESTION)  # type: ignore[arg-type]
    blocked_question = NoulQuestion(**BLOCKED_QUESTION)  # type: ignore[arg-type]
    for _conversation, users, _assistants in _monitoring_turns(db, include_unreviewed=include_unreviewed):
        for message in users.values():
            label = message.get("guard_label")
            if label not in _GUARD_LABELS:
                continue
            rows.append(
                LayaTrainingRow(
                    state=message["text"],
                    questions={"guard": guard_question, "blocked": blocked_question},
                    expected={"guard": label, "blocked": bool(message.get("guard_blocked"))},
                )
            )
    return rows


def build_monitoring_helpful_rows(
    db: "DatabaseManager",
    *,
    include_unreviewed: bool = False,
) -> list[LayaTrainingRow]:
    """
    Build Laya rows for answer quality from rated assistant turns.

    Parameters
    ----------
    db : DatabaseManager
        Connected database manager.
    include_unreviewed : bool, optional
        Include pending and rejected conversations.

    Returns
    -------
    list of LayaTrainingRow
        One row per rated assistant turn.
    """
    rows: list[LayaTrainingRow] = []
    helpful_question = NoulQuestion(**HELPFUL_QUESTION)  # type: ignore[arg-type]
    for _conversation, users, assistants in _monitoring_turns(db, include_unreviewed=include_unreviewed):
        for turn_index, message in assistants.items():
            rating = message.get("rating")
            if rating not in ("up", "down"):
                continue
            user = users.get(turn_index)
            rows.append(
                LayaTrainingRow(
                    state={
                        "user": user["text"] if user else "",
                        "assistant": message["text"],
                    },
                    questions={"helpful": helpful_question},
                    expected={"helpful": rating == "up"},
                )
            )
    return rows


def build_feedback_helpful_rows(db: "DatabaseManager") -> list[LayaTrainingRow]:
    """
    Build Laya rows for chat-donation answer quality.

    Parameters
    ----------
    db : DatabaseManager
        Connected database manager.

    Returns
    -------
    list of LayaTrainingRow
        One row per chat donation.
    """
    rows: list[LayaTrainingRow] = []
    helpful_question = NoulQuestion(**HELPFUL_QUESTION)  # type: ignore[arg-type]
    for entry in db.get_chat_donations():
        rows.append(
            LayaTrainingRow(
                state=entry["transcript"],
                questions={"helpful": helpful_question},
                expected={"helpful": entry["rating"] == "up"},
            )
        )
    return rows


def build_feedback_paper_rows(db: "DatabaseManager") -> list[LayaTrainingRow]:
    """
    Build Laya rows for interesting-paper ratings.

    Only ratings whose paper text is present in the database are included.

    Parameters
    ----------
    db : DatabaseManager
        Connected database manager.

    Returns
    -------
    list of LayaTrainingRow
        One row per validation-data entry with a matching paper.
    """
    rows: list[LayaTrainingRow] = []
    interest_question = ScoreQuestion(**PAPER_INTEREST_QUESTION)  # type: ignore[arg-type]
    for entry in db.get_validation_data():
        paper = db.get_paper_by_uid(entry["paper_uid"])
        if not paper:
            continue
        title = paper.get("title") or ""
        abstract = paper.get("abstract") or ""
        level = max(0, min(4, int(entry["priority"]) - 1))
        rows.append(
            LayaTrainingRow(
                state={"title": title, "abstract": abstract},
                questions={"interesting": interest_question},
                expected={"interesting": level},
            )
        )
    return rows


def _write_training_file(
    path: Path,
    dataset: str,
    rows: list[LayaTrainingRow],
) -> int:
    """Write one Laya training file with metadata and return the row count."""
    meta = TrainingMeta(
        version=TRAINING_FORMAT_VERSION,
        dataset=dataset,
        exported_at=exported_at(),
        rows=len(rows),
        questions=sorted(rows[0].questions) if rows else [],
    )
    return write_jsonl(path, rows, meta)


def export_monitoring_training(
    db: "DatabaseManager",
    output_dir: Path,
    *,
    include_unreviewed: bool = False,
    include_ratings: bool = True,
) -> dict[str, int]:
    """
    Export monitoring data as Laya fine-tuning JSONL files.

    Parameters
    ----------
    db : DatabaseManager
        Connected database manager.
    output_dir : Path
        Directory for the generated files.
    include_unreviewed : bool, optional
        Include pending and rejected conversations in the guard file.
    include_ratings : bool, optional
        Also write the rated-turn helpfulness file.

    Returns
    -------
    dict
        Row counts keyed by output filename.
    """
    output_dir = Path(output_dir)
    counts: dict[str, int] = {}
    guard_rows = build_monitoring_guard_rows(db, include_unreviewed=include_unreviewed)
    counts[MONITORING_GUARD_TRAINING_FILENAME] = _write_training_file(
        output_dir / MONITORING_GUARD_TRAINING_FILENAME, "monitoring-guard", guard_rows
    )
    if include_ratings:
        helpful_rows = build_monitoring_helpful_rows(db, include_unreviewed=include_unreviewed)
        counts[MONITORING_HELPFUL_TRAINING_FILENAME] = _write_training_file(
            output_dir / MONITORING_HELPFUL_TRAINING_FILENAME, "monitoring-helpful", helpful_rows
        )
    return counts


def export_feedback_training(
    db: "DatabaseManager",
    output_dir: Path,
    *,
    types: str = "all",
    include_papers: bool = False,
) -> dict[str, int]:
    """
    Export user feedback as Laya fine-tuning JSONL files.

    Parameters
    ----------
    db : DatabaseManager
        Connected database manager.
    output_dir : Path
        Directory for the generated files.
    types : str, optional
        ``"chat"``, ``"data"`` or ``"all"``.
    include_papers : bool, optional
        Write the interesting-paper file, which requires paper text in the DB.

    Returns
    -------
    dict
        Row counts keyed by output filename.
    """
    output_dir = Path(output_dir)
    counts: dict[str, int] = {}
    if types in ("chat", "all"):
        helpful_rows = build_feedback_helpful_rows(db)
        counts[FEEDBACK_HELPFUL_TRAINING_FILENAME] = _write_training_file(
            output_dir / FEEDBACK_HELPFUL_TRAINING_FILENAME, "feedback-helpful", helpful_rows
        )
    if include_papers and types in ("data", "all"):
        paper_rows = build_feedback_paper_rows(db)
        counts[FEEDBACK_PAPERS_TRAINING_FILENAME] = _write_training_file(
            output_dir / FEEDBACK_PAPERS_TRAINING_FILENAME, "feedback-papers", paper_rows
        )
    return counts
