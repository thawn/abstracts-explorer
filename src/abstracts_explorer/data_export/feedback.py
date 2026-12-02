"""
User-feedback JSONL export and import.
"""

from collections import Counter
from pathlib import Path
from typing import TYPE_CHECKING, Any

from abstracts_explorer.data_export.constants import (
    EXPORT_FORMAT_VERSION,
    FEEDBACK_DATASET,
)
from abstracts_explorer.data_export.jsonl import (
    exported_at,
    read_jsonl,
    write_jsonl,
)
from abstracts_explorer.data_export.models import (
    ChatDonationRecord,
    ExportMeta,
    FeedbackRecord,
    ValidationDataRecord,
    feedback_record_adapter,
)

if TYPE_CHECKING:
    from abstracts_explorer.db import DatabaseManager

FEEDBACK_TYPES = ("chat", "data")


def _resolve_types(types: str) -> tuple[str, ...]:
    """Return the feedback type names selected by a CLI value."""
    if types == "all":
        return FEEDBACK_TYPES
    if types not in FEEDBACK_TYPES:
        raise ValueError(f"Unknown feedback type: {types}")
    return (types,)


def collect_feedback_records(db: "DatabaseManager", *, types: str = "all") -> list[Any]:
    """
    Collect chat donations and validation data as records.

    Parameters
    ----------
    db : DatabaseManager
        Connected database manager.
    types : str, optional
        ``"chat"``, ``"data"`` or ``"all"``.

    Returns
    -------
    list
        Pydantic record instances.
    """
    selected = _resolve_types(types)
    records: list[Any] = []
    if "chat" in selected:
        for entry in db.get_chat_donations():
            records.append(ChatDonationRecord(**entry))
    if "data" in selected:
        for entry in db.get_validation_data():
            records.append(ValidationDataRecord(**entry))
    return records


def export_feedback_jsonl(
    db: "DatabaseManager",
    path: Path,
    *,
    types: str = "all",
) -> tuple[int, dict[str, int]]:
    """
    Export user feedback to a JSONL file with a metadata sidecar.

    Parameters
    ----------
    db : DatabaseManager
        Connected database manager.
    path : Path
        Destination JSONL file.
    types : str, optional
        ``"chat"``, ``"data"`` or ``"all"``.

    Returns
    -------
    tuple
        ``(record_count, counts_by_type)``.
    """
    records = collect_feedback_records(db, types=types)
    counts = dict(Counter(record.type for record in records))
    meta = ExportMeta(
        version=EXPORT_FORMAT_VERSION,
        dataset=FEEDBACK_DATASET,
        exported_at=exported_at(),
        records=counts,
    )
    count = write_jsonl(path, records, meta)
    return count, counts


def import_feedback_jsonl(
    db: "DatabaseManager",
    path: Path,
    *,
    types: str = "all",
    skip_invalid: bool = False,
) -> dict[str, int]:
    """
    Import user feedback from a JSONL file, merging without duplicates.

    Parameters
    ----------
    db : DatabaseManager
        Connected database manager.
    path : Path
        Source JSONL file.
    types : str, optional
        ``"chat"``, ``"data"`` or ``"all"``.
    skip_invalid : bool, optional
        Skip malformed lines instead of raising.

    Returns
    -------
    dict
        Counts of inserted and skipped records.
    """
    selected = _resolve_types(types)
    records: list[FeedbackRecord] = read_jsonl(  # type: ignore[assignment]
        path, feedback_record_adapter, skip_invalid=skip_invalid
    )
    payload = [
        record.model_dump()
        for record in records
        if ("chat" in selected and record.type == "chat_donation")
        or ("data" in selected and record.type == "validation_data")
    ]
    return db.import_feedback_records(payload)
