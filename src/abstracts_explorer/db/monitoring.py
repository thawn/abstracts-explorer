"""
Monitoring conversation, message, and guard telemetry repositories.
"""

import logging
from datetime import date, datetime, timedelta, timezone
from typing import Any, Dict, List, Optional, cast

from sqlalchemy import delete, func, select

from abstracts_explorer.monitoring.constants import (
    REVIEW_STATUS_APPROVED,
    REVIEW_STATUSES,
)
from abstracts_explorer.db_models import (
    ChatMonitoringConversation,
    ChatMonitoringMessage,
    GuardTelemetryDaily,
)
from abstracts_explorer.db.session import SessionMixin
from abstracts_explorer.utils.read_only import require_writable
from abstracts_explorer.utils.text_utils import sanitize_json_strings
from abstracts_explorer.utils.time_utils import utcnow

logger = logging.getLogger(__name__)


class MonitoringMixin(SessionMixin):
    """Repositories for consent-gated monitoring data and guard telemetry."""

    # ------------------------------------------------------------------ #
    #  Conversations                                                      #
    # ------------------------------------------------------------------ #

    @require_writable()
    def ensure_monitoring_conversation(
        self,
        conversation_id: str,
        *,
        consent_version: str,
        source: str = "web",
        chat_model: Optional[str] = None,
    ) -> bool:
        """
        Create a monitoring conversation row if it does not exist yet.

        Parameters
        ----------
        conversation_id : str
            Random UUID identifying the conversation.
        consent_version : str
            Version of the consent text the user accepted.
        source : str, optional
            Origin of the conversation.
        chat_model : str, optional
            Chat model name.

        Returns
        -------
        bool
            ``True`` when a new row was created, ``False`` when it existed.
        """
        try:
            existing = self.session.get(ChatMonitoringConversation, conversation_id)
            if existing is not None:
                return False
            self.session.add(
                ChatMonitoringConversation(
                    id=conversation_id,
                    consent_version=consent_version,
                    source=source,
                    chat_model=chat_model,
                )
            )
            self.session.commit()
            return True
        except Exception as e:
            self._rollback()
            raise self._db_error("Failed to create monitoring conversation", e)

    def get_monitoring_conversation(self, conversation_id: str) -> Optional[Dict[str, Any]]:
        """
        Return one monitoring conversation as a dict, or ``None``.

        Parameters
        ----------
        conversation_id : str
            Conversation identifier.

        Returns
        -------
        dict or None
            Conversation fields.
        """
        try:
            row = self.session.get(ChatMonitoringConversation, conversation_id)
            return _conversation_to_dict(row) if row is not None else None
        except Exception as e:
            raise self._db_error("Failed to read monitoring conversation", e)

    def get_monitoring_conversations(
        self,
        *,
        review_status: Optional[str] = None,
        include_all: bool = True,
        limit: Optional[int] = None,
        offset: int = 0,
    ) -> List[Dict[str, Any]]:
        """
        List monitoring conversations.

        Parameters
        ----------
        review_status : str, optional
            Only return conversations with this review status.
        include_all : bool, optional
            When ``False`` and no explicit status is given, return only
            approved conversations.
        limit : int, optional
            Maximum number of conversations.
        offset : int, optional
            Rows to skip for pagination.

        Returns
        -------
        list of dict
            Conversation summaries ordered newest first.
        """
        try:
            stmt = select(ChatMonitoringConversation)
            if review_status is not None:
                if review_status not in REVIEW_STATUSES:
                    raise ValueError(f"Invalid review status: {review_status}")
                stmt = stmt.where(ChatMonitoringConversation.review_status == review_status)
            elif not include_all:
                stmt = stmt.where(ChatMonitoringConversation.review_status == REVIEW_STATUS_APPROVED)
            stmt = stmt.order_by(ChatMonitoringConversation.started_at.desc(), ChatMonitoringConversation.id)
            if offset:
                stmt = stmt.offset(offset)
            if limit is not None:
                stmt = stmt.limit(limit)
            return [_conversation_to_dict(row) for row in self.session.execute(stmt).scalars().all()]
        except ValueError:
            raise
        except Exception as e:
            raise self._db_error("Failed to list monitoring conversations", e)

    @require_writable()
    def set_monitoring_review_status(self, conversation_id: str, status: str) -> bool:
        """
        Set the curation status of a conversation.

        Parameters
        ----------
        conversation_id : str
            Conversation identifier.
        status : str
            One of ``"pending"``, ``"approved"`` or ``"rejected"``.

        Returns
        -------
        bool
            ``True`` when a row was updated.

        Raises
        ------
        ValueError
            If *status* is invalid.
        """
        if status not in REVIEW_STATUSES:
            raise ValueError(f"Invalid review status: {status}")
        try:
            row = self.session.get(ChatMonitoringConversation, conversation_id)
            if row is None:
                return False
            setattr(row, "review_status", status)
            self.session.commit()
            return True
        except Exception as e:
            self._rollback()
            raise self._db_error("Failed to update monitoring review status", e)

    @require_writable()
    def delete_monitoring_conversation(self, conversation_id: str) -> int:
        """
        Permanently delete a monitoring conversation and its messages.

        Parameters
        ----------
        conversation_id : str
            Conversation identifier.

        Returns
        -------
        int
            Number of conversation rows deleted (0 or 1).
        """
        try:
            self.session.execute(
                delete(ChatMonitoringMessage).where(ChatMonitoringMessage.conversation_id == conversation_id)
            )
            result = self.session.execute(
                delete(ChatMonitoringConversation).where(ChatMonitoringConversation.id == conversation_id)
            )
            self.session.commit()
            return int(getattr(result, "rowcount", 0) or 0)
        except Exception as e:
            self._rollback()
            raise self._db_error("Failed to delete monitoring conversation", e)

    @require_writable()
    def purge_monitoring_conversations(self, older_than_days: int) -> int:
        """
        Delete monitoring conversations older than a retention window.

        Parameters
        ----------
        older_than_days : int
            Retention window in days.  Conversations whose last activity is
            older than this are deleted.

        Returns
        -------
        int
            Number of conversations deleted.
        """
        if older_than_days < 0:
            raise ValueError("older_than_days must be non-negative")
        cutoff = datetime.now(timezone.utc) - timedelta(days=older_than_days)
        try:
            ids: List[str] = list(
                self.session.execute(
                    select(ChatMonitoringConversation.id).where(
                        cast(Any, ChatMonitoringConversation.started_at) < cutoff
                    )
                )
                .scalars()
                .all()
            )
            if not ids:
                return 0
            self.session.execute(delete(ChatMonitoringMessage).where(ChatMonitoringMessage.conversation_id.in_(ids)))
            result = self.session.execute(
                delete(ChatMonitoringConversation).where(ChatMonitoringConversation.id.in_(ids))
            )
            self.session.commit()
            return int(getattr(result, "rowcount", 0) or 0)
        except Exception as e:
            self._rollback()
            raise self._db_error("Failed to purge monitoring conversations", e)

    # ------------------------------------------------------------------ #
    #  Messages                                                           #
    # ------------------------------------------------------------------ #

    def next_monitoring_turn_index(self, conversation_id: str) -> int:
        """
        Return the next zero-based turn index for a conversation.

        Parameters
        ----------
        conversation_id : str
            Conversation identifier.

        Returns
        -------
        int
            Number of existing user turns.
        """
        try:
            count = self.session.execute(
                select(func.count())
                .select_from(ChatMonitoringMessage)
                .where(
                    ChatMonitoringMessage.conversation_id == conversation_id,
                    ChatMonitoringMessage.role == "user",
                )
            ).scalar_one()
            return int(count or 0)
        except Exception as e:
            raise self._db_error("Failed to count monitoring turns", e)

    @require_writable()
    def add_monitoring_message(
        self,
        conversation_id: str,
        turn_index: int,
        role: str,
        text: str,
        *,
        redaction_applied: bool = False,
        redaction_model: Optional[str] = None,
        redaction_strategy: Optional[str] = None,
        guard: Optional[Dict[str, Any]] = None,
        guard_model: Optional[str] = None,
        rating: Optional[str] = None,
    ) -> int:
        """
        Insert one message into a monitoring conversation.

        Parameters
        ----------
        conversation_id : str
            Parent conversation identifier.
        turn_index : int
            Zero-based turn index.
        role : str
            ``"user"`` or ``"assistant"``.
        text : str
            Anonymized message text.
        redaction_applied : bool, optional
            Whether any PII span was replaced.
        redaction_model : str, optional
            Detector model name.
        redaction_strategy : str, optional
            Redaction strategy.
        guard : dict, optional
            Guard classification (user turns).  Recognised keys are
            ``blocked``, ``label``, ``scope_probability``,
            ``jailbreak_probability`` and ``reason``.
        guard_model : str, optional
            Guard model name.
        rating : str, optional
            Thumbs rating for assistant turns.

        Returns
        -------
        int
            Inserted message primary key.
        """
        guard = guard or {}
        try:
            message = ChatMonitoringMessage(
                conversation_id=conversation_id,
                turn_index=turn_index,
                role=role,
                text=text,
                redaction_applied=redaction_applied,
                redaction_model=redaction_model,
                redaction_strategy=redaction_strategy,
                guard_model=guard_model,
                guard_label=guard.get("label"),
                guard_scope_probability=guard.get("scope_probability"),
                guard_jailbreak_probability=guard.get("jailbreak_probability"),
                guard_blocked=guard.get("blocked"),
                guard_checked=guard.get("checked"),
                guard_reason=guard.get("reason"),
                rating=rating,
            )
            self.session.add(message)
            self.session.commit()
            return cast(int, message.id)
        except Exception as e:
            self._rollback()
            raise self._db_error("Failed to add monitoring message", e)

    @require_writable()
    def finish_monitoring_turn(self, conversation_id: str) -> None:
        """
        Mark a conversation as recently active.

        Parameters
        ----------
        conversation_id : str
            Conversation identifier.
        """
        try:
            row = self.session.get(ChatMonitoringConversation, conversation_id)
            if row is None:
                return
            setattr(row, "ended_at", utcnow())
            self.session.commit()
        except Exception as e:
            self._rollback()
            raise self._db_error("Failed to update monitoring conversation", e)

    @require_writable()
    def update_monitoring_rating(self, conversation_id: str, turn_index: int, rating: str) -> bool:
        """
        Set the thumbs rating of the assistant message for a turn.

        Parameters
        ----------
        conversation_id : str
            Conversation identifier.
        turn_index : int
            Zero-based turn index.
        rating : str
            ``"up"`` or ``"down"``.

        Returns
        -------
        bool
            ``True`` when an assistant message was updated.

        Raises
        ------
        ValueError
            If *rating* is invalid.
        """
        if rating not in ("up", "down"):
            raise ValueError(f"Invalid rating: {rating}. Must be 'up' or 'down'.")
        try:
            row = self.session.execute(
                select(ChatMonitoringMessage).where(
                    ChatMonitoringMessage.conversation_id == conversation_id,
                    ChatMonitoringMessage.turn_index == turn_index,
                    ChatMonitoringMessage.role == "assistant",
                )
            ).scalar_one_or_none()
            if row is None:
                return False
            setattr(row, "rating", rating)
            self.session.commit()
            return True
        except Exception as e:
            self._rollback()
            raise self._db_error("Failed to update monitoring rating", e)

    def get_monitoring_messages(self, conversation_id: str) -> List[Dict[str, Any]]:
        """
        Return the messages of a conversation ordered by turn and role.

        Parameters
        ----------
        conversation_id : str
            Conversation identifier.

        Returns
        -------
        list of dict
            Message rows.
        """
        try:
            rows = (
                self.session.execute(
                    select(ChatMonitoringMessage)
                    .where(ChatMonitoringMessage.conversation_id == conversation_id)
                    .order_by(ChatMonitoringMessage.turn_index, ChatMonitoringMessage.id)
                )
                .scalars()
                .all()
            )
            return [_message_to_dict(row) for row in rows]
        except Exception as e:
            raise self._db_error("Failed to read monitoring messages", e)

    # ------------------------------------------------------------------ #
    #  Export and statistics                                              #
    # ------------------------------------------------------------------ #

    def export_monitoring_dataset(
        self,
        *,
        only_approved: bool = False,
        limit: Optional[int] = None,
    ) -> List[Dict[str, Any]]:
        """
        Export monitoring conversations with their messages.

        Parameters
        ----------
        only_approved : bool, optional
            When ``True``, include only human-approved conversations.
        limit : int, optional
            Maximum number of conversations.

        Returns
        -------
        list of dict
            Each entry has ``conversation`` and ``messages`` keys.
        """
        conversations = self.get_monitoring_conversations(
            include_all=not only_approved,
            limit=limit,
        )
        return [
            {
                "conversation": conversation,
                "messages": self.get_monitoring_messages(conversation["id"]),
            }
            for conversation in conversations
        ]

    def get_guard_telemetry_rows(self) -> List[Dict[str, Any]]:
        """
        Return raw guard telemetry buckets, including probability sums.

        Returns
        -------
        list of dict
            One dict per bucket with counts and raw probability sums.
        """
        try:
            rows = (
                self.session.execute(
                    select(GuardTelemetryDaily).order_by(GuardTelemetryDaily.day, GuardTelemetryDaily.source)
                )
                .scalars()
                .all()
            )
            return [
                {
                    "day": row.day,
                    "source": row.source,
                    "guard_model": row.guard_model,
                    "guard_label": row.guard_label,
                    "guard_reason": row.guard_reason,
                    "guard_blocked": row.guard_blocked,
                    "guard_checked": row.guard_checked,
                    "count": int(getattr(row, "count", 0) or 0),
                    "scope_probability_sum": float(getattr(row, "scope_probability_sum", 0.0) or 0.0),
                    "jailbreak_probability_sum": float(getattr(row, "jailbreak_probability_sum", 0.0) or 0.0),
                }
                for row in rows
            ]
        except Exception as e:
            raise self._db_error("Failed to read guard telemetry rows", e)

    @require_writable()
    def import_monitoring_records(
        self,
        records: List[Dict[str, Any]],
        *,
        skip_existing: bool = True,
    ) -> Dict[str, int]:
        """
        Merge validated monitoring records into the database.

        Parameters
        ----------
        records : list of dict
            Records with a ``type`` key (``conversation``, ``message`` or
            ``guard_telemetry``).
        skip_existing : bool, optional
            Skip conversations, messages, and telemetry buckets that already
            exist instead of raising a constraint error.

        Returns
        -------
        dict
            Counts of inserted records by type and the number skipped.
        """
        counts = {"conversations": 0, "messages": 0, "guard_telemetry": 0, "skipped": 0}
        try:
            existing_conversations: set[str] = set()
            conversation_ids = cast(
                List[str], self.session.execute(select(ChatMonitoringConversation.id)).scalars().all()
            )
            for conversation_id in conversation_ids:
                existing_conversations.add(str(conversation_id))
            existing_message_keys: set[tuple[str, int, str]] = set()
            message_rows = cast(
                List[tuple[str, int, str]],
                self.session.execute(
                    select(
                        ChatMonitoringMessage.conversation_id,
                        ChatMonitoringMessage.turn_index,
                        ChatMonitoringMessage.role,
                    )
                ).all(),
            )
            for cid, turn, role in message_rows:
                existing_message_keys.add((str(cid), int(turn), str(role)))
            existing_buckets: set[tuple[Any, ...]] = {
                (
                    row.day,
                    row.source,
                    row.guard_model,
                    row.guard_label,
                    row.guard_reason,
                    bool(row.guard_blocked),
                    bool(row.guard_checked),
                )
                for row in self.session.execute(select(GuardTelemetryDaily)).scalars().all()
            }

            available_conversations = set(existing_conversations)
            for record in records:
                if record.get("type") != "conversation":
                    continue
                conversation_id = str(record["id"])
                if conversation_id in existing_conversations:
                    if skip_existing:
                        counts["skipped"] += 1
                        continue
                    raise ValueError(f"Monitoring conversation already exists: {conversation_id}")
                fields = _filter_model_fields(ChatMonitoringConversation, sanitize_json_strings(record), drop=())
                fields["id"] = conversation_id
                self.session.add(ChatMonitoringConversation(**fields))
                available_conversations.add(conversation_id)
                counts["conversations"] += 1

            for record in records:
                if record.get("type") != "message":
                    continue
                conversation_id = str(record["conversation_id"])
                key = (conversation_id, int(record["turn_index"]), str(record["role"]))
                if key in existing_message_keys or conversation_id not in available_conversations:
                    if skip_existing:
                        counts["skipped"] += 1
                        continue
                    raise ValueError(f"Monitoring message already exists: {key}")
                fields = _filter_model_fields(ChatMonitoringMessage, sanitize_json_strings(record), drop=("id",))
                fields["conversation_id"] = conversation_id
                self.session.add(ChatMonitoringMessage(**fields))
                existing_message_keys.add(key)
                counts["messages"] += 1

            for record in records:
                if record.get("type") != "guard_telemetry":
                    continue
                bucket = (
                    record["day"],
                    record["source"],
                    record["guard_model"],
                    record["guard_label"],
                    record["guard_reason"],
                    bool(record["guard_blocked"]),
                    bool(record["guard_checked"]),
                )
                if bucket in existing_buckets:
                    if skip_existing:
                        counts["skipped"] += 1
                        continue
                    raise ValueError(f"Guard telemetry bucket already exists: {bucket}")
                fields = _filter_model_fields(GuardTelemetryDaily, sanitize_json_strings(record), drop=())
                self.session.add(GuardTelemetryDaily(**fields))
                existing_buckets.add(bucket)
                counts["guard_telemetry"] += 1

            self.session.commit()
            return counts
        except Exception as e:
            self._rollback()
            raise self._db_error("Failed to import monitoring records", e)

    def get_monitoring_stats(self) -> Dict[str, Any]:
        """
        Return summary statistics for captured monitoring data.

        Returns
        -------
        dict
            Conversation totals by review status, message totals, and rating
            counts.
        """
        try:
            conversations = self.session.execute(select(ChatMonitoringConversation)).scalars().all()
            by_status: Dict[str, int] = {status: 0 for status in REVIEW_STATUSES}
            for row in conversations:
                current = str(getattr(row, "review_status", ""))
                by_status[current] = by_status.get(current, 0) + 1

            total_messages = int(
                self.session.execute(select(func.count()).select_from(ChatMonitoringMessage)).scalar_one() or 0
            )
            rated_up = int(
                self.session.execute(
                    select(func.count())
                    .select_from(ChatMonitoringMessage)
                    .where(ChatMonitoringMessage.rating == "up")
                ).scalar_one()
                or 0
            )
            rated_down = int(
                self.session.execute(
                    select(func.count())
                    .select_from(ChatMonitoringMessage)
                    .where(ChatMonitoringMessage.rating == "down")
                ).scalar_one()
                or 0
            )
            return {
                "conversations": len(conversations),
                "by_review_status": by_status,
                "messages": total_messages,
                "rated_up": rated_up,
                "rated_down": rated_down,
            }
        except Exception as e:
            raise self._db_error("Failed to read monitoring statistics", e)

    # ------------------------------------------------------------------ #
    #  Guard telemetry                                                    #
    # ------------------------------------------------------------------ #

    @require_writable()
    def record_guard_telemetry(
        self,
        *,
        day: date,
        source: str,
        guard_model: Optional[str],
        guard_label: Optional[str],
        guard_reason: Optional[str],
        guard_blocked: Optional[bool],
        guard_checked: Optional[bool],
        scope_probability: Optional[float] = None,
        jailbreak_probability: Optional[float] = None,
    ) -> None:
        """
        Increment the daily counter bucket for one guard decision.

        The bucket contains no text, identifiers, or precise timestamps.

        Parameters
        ----------
        day : datetime.date
            UTC day bucket.
        source : str
            Origin of the observation.
        guard_model : str, optional
            Guard model name.
        guard_label : str, optional
            Winning scope label.
        guard_reason : str, optional
            Machine-readable reason.
        guard_blocked : bool, optional
            Whether the message was blocked.
        guard_checked : bool, optional
            Whether the guard ran.
        scope_probability : float, optional
            Scope probability.
        jailbreak_probability : float, optional
            Jailbreak probability.
        """
        model_value = guard_model or ""
        label_value = guard_label or ""
        reason_value = guard_reason or ""
        blocked_value = bool(guard_blocked)
        checked_value = bool(guard_checked)
        try:
            row = self.session.execute(
                select(GuardTelemetryDaily).where(
                    GuardTelemetryDaily.day == day,
                    GuardTelemetryDaily.source == source,
                    GuardTelemetryDaily.guard_model == model_value,
                    GuardTelemetryDaily.guard_label == label_value,
                    GuardTelemetryDaily.guard_reason == reason_value,
                    GuardTelemetryDaily.guard_blocked == blocked_value,
                    GuardTelemetryDaily.guard_checked == checked_value,
                )
            ).scalar_one_or_none()
            if row is None:
                row = GuardTelemetryDaily(
                    day=day,
                    source=source,
                    guard_model=model_value,
                    guard_label=label_value,
                    guard_reason=reason_value,
                    guard_blocked=blocked_value,
                    guard_checked=checked_value,
                    count=0,
                    scope_probability_sum=0.0,
                    jailbreak_probability_sum=0.0,
                )
                self.session.add(row)
            setattr(row, "count", int(getattr(row, "count", 0) or 0) + 1)
            setattr(
                row,
                "scope_probability_sum",
                float(getattr(row, "scope_probability_sum", 0.0) or 0.0) + float(scope_probability or 0.0),
            )
            setattr(
                row,
                "jailbreak_probability_sum",
                float(getattr(row, "jailbreak_probability_sum", 0.0) or 0.0) + float(jailbreak_probability or 0.0),
            )
            self.session.commit()
        except Exception as e:
            self._rollback()
            raise self._db_error("Failed to record guard telemetry", e)

    def get_guard_telemetry_summary(self) -> List[Dict[str, Any]]:
        """
        Return the aggregated guard telemetry buckets.

        Returns
        -------
        list of dict
            One dict per bucket with counts and mean probabilities.
        """
        try:
            rows = (
                self.session.execute(
                    select(GuardTelemetryDaily).order_by(GuardTelemetryDaily.day, GuardTelemetryDaily.source)
                )
                .scalars()
                .all()
            )
            summary = []
            for row in rows:
                count = int(getattr(row, "count", 0) or 0)
                summary.append(
                    {
                        "day": row.day,
                        "source": row.source,
                        "guard_model": row.guard_model,
                        "guard_label": row.guard_label,
                        "guard_reason": row.guard_reason,
                        "guard_blocked": row.guard_blocked,
                        "guard_checked": row.guard_checked,
                        "count": count,
                        "mean_scope_probability": (
                            (float(getattr(row, "scope_probability_sum", 0.0) or 0.0) / count) if count else 0.0
                        ),
                        "mean_jailbreak_probability": (
                            float(getattr(row, "jailbreak_probability_sum", 0.0) or 0.0) / count if count else 0.0
                        ),
                    }
                )
            return summary
        except Exception as e:
            raise self._db_error("Failed to read guard telemetry", e)


def _filter_model_fields(model: Any, data: Dict[str, Any], *, drop: tuple[str, ...] = ()) -> Dict[str, Any]:
    """Return only the columns of *model* present in *data*."""
    return {
        column.name: data[column.name]
        for column in model.__table__.columns
        if column.name in data and column.name not in drop
    }


def _conversation_to_dict(row: ChatMonitoringConversation) -> Dict[str, Any]:
    """Convert a conversation ORM row to a plain dict."""
    return {
        "id": row.id,
        "source": row.source,
        "chat_model": row.chat_model,
        "consent_version": row.consent_version,
        "consented_at": row.consented_at,
        "started_at": row.started_at,
        "ended_at": row.ended_at,
        "review_status": row.review_status,
        "donated_at": row.donated_at,
    }


def _message_to_dict(row: ChatMonitoringMessage) -> Dict[str, Any]:
    """Convert a message ORM row to a plain dict."""
    return {
        "id": row.id,
        "conversation_id": row.conversation_id,
        "turn_index": row.turn_index,
        "role": row.role,
        "text": row.text,
        "redaction_applied": row.redaction_applied,
        "redaction_model": row.redaction_model,
        "redaction_strategy": row.redaction_strategy,
        "guard_model": row.guard_model,
        "guard_label": row.guard_label,
        "guard_scope_probability": row.guard_scope_probability,
        "guard_jailbreak_probability": row.guard_jailbreak_probability,
        "guard_blocked": row.guard_blocked,
        "guard_checked": row.guard_checked,
        "guard_reason": row.guard_reason,
        "rating": row.rating,
        "created_at": row.created_at,
    }
