"""
JSONL read/write helpers for data exports.
"""

import json
import logging
import os
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Optional, TypeVar

from pydantic import BaseModel, TypeAdapter, ValidationError

logger = logging.getLogger(__name__)

T = TypeVar("T")


class ExportFormatError(ValueError):
    """Raised when a JSONL export file cannot be parsed."""


def meta_path_for(path: Path) -> Path:
    """Return the sidecar metadata path for a JSONL export file."""
    path = Path(path)
    return path.with_name(f"{path.stem}.meta.json")


def write_jsonl(path: Path, records: Iterable[BaseModel], meta: Optional[BaseModel] = None) -> int:
    """
    Write records to a JSONL file atomically.

    Parameters
    ----------
    path : Path
        Destination JSONL file.
    records : iterable of BaseModel
        Records to serialize, one JSON object per line.
    meta : BaseModel, optional
        Sidecar metadata written to ``<stem>.meta.json``.

    Returns
    -------
    int
        Number of records written.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temp_name = tempfile.mkstemp(suffix=".jsonl", dir=path.parent)
    count = 0
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            for record in records:
                handle.write(record.model_dump_json(exclude_none=False))
                handle.write("\n")
                count += 1
        os.replace(temp_name, path)
    finally:
        if os.path.exists(temp_name):
            os.unlink(temp_name)

    if meta is not None:
        meta_path = meta_path_for(path)
        fd, temp_name = tempfile.mkstemp(suffix=".json", dir=path.parent)
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as handle:
                handle.write(meta.model_dump_json(indent=2))
                handle.write("\n")
            os.replace(temp_name, meta_path)
        finally:
            if os.path.exists(temp_name):
                os.unlink(temp_name)
    return count


def dumps_jsonl(records: Iterable[BaseModel]) -> str:
    """Serialize records to a JSONL string."""
    return "".join(record.model_dump_json(exclude_none=False) + "\n" for record in records)


def read_jsonl(
    path: Path,
    adapter: TypeAdapter[Any],
    *,
    skip_invalid: bool = False,
) -> list[Any]:
    """
    Read and validate a JSONL file.

    Blank lines and lines starting with ``#`` are ignored.

    Parameters
    ----------
    path : Path
        Source JSONL file.
    adapter : TypeAdapter
        Pydantic adapter validating each line.
    skip_invalid : bool, optional
        When ``True``, log and skip malformed lines instead of raising.

    Returns
    -------
    list
        Validated records.

    Raises
    ------
    ExportFormatError
        If a line is malformed and *skip_invalid* is ``False``.
    """
    path = Path(path)
    if not path.exists():
        raise ExportFormatError(f"Export file not found: {path}")

    records: list[Any] = []
    with path.open("r", encoding="utf-8") as handle:
        for lineno, line in enumerate(handle, 1):
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            try:
                records.append(adapter.validate_json(line))
            except ValidationError as exc:
                message = f"{path}:{lineno}: invalid record: {exc}"
                if skip_invalid:
                    logger.warning("Skipping invalid export line: %s", message)
                    continue
                raise ExportFormatError(message) from exc
    return records


def load_meta(path: Path) -> Optional[dict[str, Any]]:
    """Load the sidecar metadata for a JSONL export, if present."""
    meta_path = meta_path_for(path)
    if not meta_path.exists():
        return None
    try:
        return json.loads(meta_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        logger.warning("Could not read export metadata %s: %s", meta_path, exc)
        return None


def exported_at() -> datetime:
    """Return the current UTC timestamp for export metadata."""
    return datetime.now(timezone.utc)
