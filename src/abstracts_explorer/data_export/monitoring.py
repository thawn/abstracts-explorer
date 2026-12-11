"""
Monitoring JSONL export and import.
"""

from collections import Counter
from pathlib import Path
from typing import TYPE_CHECKING, Any

from abstracts_explorer.data_export.constants import (
    EXPORT_FORMAT_VERSION,
    MONITORING_DATASET,
)
from abstracts_explorer.data_export.jsonl import (
    exported_at,
    read_jsonl,
    write_jsonl,
)
from abstracts_explorer.data_export.models import (
    ConversationRecord,
    ExportMeta,
    GuardTelemetryRecord,
    MessageRecord,
    monitoring_record_adapter,
)

if TYPE_CHECKING:
    from abstracts_explorer.db import DatabaseManager


def collect_monitoring_records(
    db: "DatabaseManager",
    *,
    include_unreviewed: bool = True,
    limit: int | None = None,
) -> list[Any]:
    """
    Collect monitoring conversations, messages, and guard telemetry as records.

    Parameters
    ----------
    db : DatabaseManager
        Connected database manager.
    include_unreviewed : bool, optional
        Include pending and rejected conversations.  When ``False``, only
        approved conversations are exported.
    limit : int, optional
        Maximum number of conversations.

    Returns
    -------
    list
        Pydantic record instances.
    """
    records: list[Any] = []
    conversations = db.get_monitoring_conversations(include_all=include_unreviewed, limit=limit)
    for conversation in conversations:
        records.append(ConversationRecord(**conversation))
        for message in db.get_monitoring_messages(conversation["id"]):
            records.append(MessageRecord(**message))
    for bucket in db.get_guard_telemetry_rows():
        records.append(GuardTelemetryRecord(**bucket))
    return records


def export_monitoring_jsonl(
    db: "DatabaseManager",
    path: Path,
    *,
    include_unreviewed: bool = True,
    limit: int | None = None,
) -> tuple[int, dict[str, int]]:
    """
    Export monitoring data to a JSONL file with a metadata sidecar.

    Parameters
    ----------
    db : DatabaseManager
        Connected database manager.
    path : Path
        Destination JSONL file.
    include_unreviewed : bool, optional
        Include pending and rejected conversations.
    limit : int, optional
        Maximum number of conversations.

    Returns
    -------
    tuple
        ``(record_count, counts_by_type)``.
    """
    records = collect_monitoring_records(db, include_unreviewed=include_unreviewed, limit=limit)
    counts = dict(Counter(record.type for record in records))
    meta = ExportMeta(
        version=EXPORT_FORMAT_VERSION,
        dataset=MONITORING_DATASET,
        exported_at=exported_at(),
        records=counts,
    )
    count = write_jsonl(path, records, meta)
    return count, counts


def import_monitoring_jsonl(
    db: "DatabaseManager",
    path: Path,
    *,
    skip_invalid: bool = False,
) -> dict[str, int]:
    """
    Import monitoring data from a JSONL file, merging without duplicates.

    Parameters
    ----------
    db : DatabaseManager
        Connected database manager.
    path : Path
        Source JSONL file.
    skip_invalid : bool, optional
        Skip malformed lines instead of raising.

    Returns
    -------
    dict
        Counts of inserted and skipped records.
    """
    records = read_jsonl(path, monitoring_record_adapter, skip_invalid=skip_invalid)
    return db.import_monitoring_records([record.model_dump() for record in records])
