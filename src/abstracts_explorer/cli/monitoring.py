"""
``monitoring`` commands

Manage the consent-gated monitoring dataset (chat conversations, guard
classifications, and thumbs ratings).
"""

import argparse
import json
import logging
from contextlib import closing
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional

from abstracts_explorer.monitoring.constants import REVIEW_STATUS_APPROVED, REVIEW_STATUS_REJECTED
from abstracts_explorer.cli._common import _confirm, _print_header, _unexpected_error
from abstracts_explorer.config import get_config
from abstracts_explorer.db import DatabaseManager

logger = logging.getLogger(__name__)


def _load_conversations(db: DatabaseManager, args: argparse.Namespace) -> List[Dict[str, Any]]:
    """Load monitoring conversations according to the review filter arguments."""
    review_status: Optional[str] = getattr(args, "status", None)
    include_all = getattr(args, "include_unreviewed", None)
    if include_all is None:
        include_all = get_config().monitoring_include_unreviewed_default
    return db.get_monitoring_conversations(
        review_status=review_status,
        include_all=bool(include_all),
        limit=getattr(args, "limit", None),
    )


def _format_timestamp(value: Any) -> str:
    """Format a timestamp for console output."""
    if isinstance(value, datetime):
        return value.strftime("%Y-%m-%d %H:%M")
    return str(value) if value else "unknown"


def monitoring_stats_command(args: argparse.Namespace) -> int:
    """
    Show summary statistics for the monitoring dataset and guard telemetry.

    Parameters
    ----------
    args : argparse.Namespace
        Parsed command arguments (unused).

    Returns
    -------
    int
        Exit code.
    """
    try:
        with closing(DatabaseManager()) as db:
            db.create_tables()
            stats = db.get_monitoring_stats()
            _print_header("Monitoring Dataset", f"Database: {get_config().masked_database_url}")
            print(f"Conversations: {stats['conversations']}")
            for status, count in stats["by_review_status"].items():
                print(f"  {status:>9}: {count}")
            print(f"Messages: {stats['messages']}")
            print(f"Rated up: {stats['rated_up']}")
            print(f"Rated down: {stats['rated_down']}")

            telemetry = db.get_guard_telemetry_summary()
            if telemetry:
                print("\nGuard telemetry (text-free):")
                for bucket in telemetry:
                    print(
                        f"  {bucket['day']}  {bucket['source']:>4}  "
                        f"label={bucket['guard_label'] or '-'}  "
                        f"blocked={bucket['guard_blocked']}  "
                        f"count={bucket['count']}  "
                        f"p={bucket['mean_scope_probability']:.3f}"
                    )
        return 0
    except Exception as e:
        return _unexpected_error(e, label="Error")


def monitoring_list_command(args: argparse.Namespace) -> int:
    """
    List monitoring conversations.

    Parameters
    ----------
    args : argparse.Namespace
        Parsed command arguments (``status``, ``include_unreviewed``, ``limit``).

    Returns
    -------
    int
        Exit code.
    """
    try:
        with closing(DatabaseManager()) as db:
            db.create_tables()
            conversations = _load_conversations(db, args)
            if not conversations:
                print("No monitoring conversations found.")
                return 0
            for conversation in conversations:
                messages = db.get_monitoring_messages(conversation["id"])
                user_turns = sum(1 for message in messages if message["role"] == "user")
                ratings = [m["rating"] for m in messages if m["role"] == "assistant" and m["rating"]]
                print(
                    f"{conversation['id']}  {_format_timestamp(conversation['started_at'])}  "
                    f"{conversation['source']:>4}  {conversation['review_status']:>8}  "
                    f"turns={user_turns}  ratings={','.join(ratings) or '-'}"
                )
        return 0
    except Exception as e:
        return _unexpected_error(e, label="Error")


def monitoring_review_command(args: argparse.Namespace) -> int:
    """
    Interactively approve or reject monitoring conversations.

    Parameters
    ----------
    args : argparse.Namespace
        Parsed command arguments (``status``, ``include_unreviewed``, ``limit``).

    Returns
    -------
    int
        Exit code.
    """
    try:
        with closing(DatabaseManager()) as db:
            db.create_tables()
            conversations = _load_conversations(db, args)
            pending = [c for c in conversations if c["review_status"] == "pending"]
            if args.status is None:
                conversations = pending
            if not conversations:
                print("Nothing to review.")
                return 0

            approved = 0
            rejected = 0
            for index, conversation in enumerate(conversations, 1):
                print(f"--- Conversation {index}/{len(conversations)} ({conversation['id']}) ---")
                for message in db.get_monitoring_messages(conversation["id"]):
                    print(f"[{message['role']}] {message['text']}")
                    if message["role"] == "user":
                        print(
                            f"    guard: label={message['guard_label']} blocked={message['guard_blocked']} "
                            f"p={message['guard_scope_probability']} reason={message['guard_reason']}"
                        )
                    if message["rating"]:
                        print(f"    rating: {message['rating']}")
                try:
                    choice = input("[a]pprove, [r]eject, [s]kip, [q]uit: ").strip().lower()
                except (EOFError, KeyboardInterrupt):
                    print("\nStopped.")
                    break
                if choice == "q":
                    break
                if choice == "a":
                    db.set_monitoring_review_status(conversation["id"], REVIEW_STATUS_APPROVED)
                    approved += 1
                elif choice == "r":
                    db.set_monitoring_review_status(conversation["id"], REVIEW_STATUS_REJECTED)
                    rejected += 1
                print()

            print(f"Summary: {approved} approved, {rejected} rejected")
        return 0
    except Exception as e:
        return _unexpected_error(e, label="Error")


def monitoring_export_command(args: argparse.Namespace) -> int:
    """
    Export monitoring conversations as JSON lines.

    Parameters
    ----------
    args : argparse.Namespace
        Parsed command arguments (``output``, ``only_approved``, ``limit``,
        ``include_unreviewed``).

    Returns
    -------
    int
        Exit code.
    """
    try:
        with closing(DatabaseManager()) as db:
            db.create_tables()
            only_approved = bool(args.only_approved)
            if not only_approved and args.include_unreviewed is False:
                only_approved = True
            dataset = db.export_monitoring_dataset(only_approved=only_approved, limit=args.limit)

        def _default(value: Any) -> str:
            return value.isoformat() if isinstance(value, datetime) else str(value)

        lines = [json.dumps(entry, default=_default) for entry in dataset]
        if args.output:
            path = Path(args.output)
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")
            print(f"Wrote {len(lines)} conversation(s) to {path}")
        else:
            for line in lines:
                print(line)
        return 0
    except Exception as e:
        return _unexpected_error(e, label="Error")


def monitoring_purge_command(args: argparse.Namespace) -> int:
    """
    Delete monitoring conversations older than the retention window.

    Parameters
    ----------
    args : argparse.Namespace
        Parsed command arguments (``older_than``, ``yes``).

    Returns
    -------
    int
        Exit code.
    """
    try:
        from abstracts_explorer.monitoring.constants import DEFAULT_MONITORING_RETENTION_DAYS

        older_than = args.older_than
        if older_than is None:
            older_than = get_config().monitoring_retention_days or DEFAULT_MONITORING_RETENTION_DAYS

        with closing(DatabaseManager()) as db:
            db.create_tables()
            conversations = db.get_monitoring_conversations(include_all=True)
            cutoff = older_than
            candidates = [c for c in conversations if c["started_at"] and _age_days(c["started_at"]) >= cutoff]
            if not candidates:
                print("No conversations are older than the retention window.")
                return 0
            print(f"⚠️  This will permanently delete {len(candidates)} conversation(s) older than {cutoff} days.")
            if not args.yes and not _confirm("Are you sure?"):
                print("Aborted.")
                return 0
            deleted = db.purge_monitoring_conversations(older_than)
            print(f"✅ Deleted {deleted} conversation(s).")
        return 0
    except Exception as e:
        return _unexpected_error(e, label="Error")


def _age_days(value: Any) -> int:
    """Return the age of a timestamp in whole days."""
    if not isinstance(value, datetime):
        return 0
    now = datetime.now(value.tzinfo) if value.tzinfo else datetime.now()
    return max(0, (now - value).days)
