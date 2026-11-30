"""
Consent-gated persistence helpers for monitoring chat data.

These helpers are shared by the web UI and CLI.  They redact text before it is
written, never persist the original, and emit only aggregate guard telemetry.
"""

import logging
from datetime import datetime, timezone
from typing import Any, Dict, Optional

from abstracts_explorer.monitoring.constants import DEFAULT_MONITORING_CONSENT_VERSION
from abstracts_explorer.monitoring.pii import RedactionResult, get_pii_anonymizer
from abstracts_explorer.config import get_config

logger = logging.getLogger(__name__)


def redact_text(text: str, *, seed: str = "", config: Any = None) -> RedactionResult:
    """
    Anonymize monitoring text according to the active configuration.

    Parameters
    ----------
    text : str
        Text to anonymize.
    seed : str, optional
        Conversation seed for consistent surrogate replacement.
    config : Any, optional
        Configuration object.  Defaults to :func:`get_config`.

    Returns
    -------
    RedactionResult
        Anonymized text and metadata.
    """
    config = config or get_config()
    if not getattr(config, "pii_redaction_enabled", True):
        return RedactionResult(text=text, applied=False, model=None, strategy="disabled")
    return get_pii_anonymizer(config).anonymize(text, seed=seed)


def persist_chat_turn(
    database: Any,
    *,
    conversation_id: str,
    user_message: str,
    assistant_message: str,
    guard: Optional[Dict[str, Any]] = None,
    guard_model: Optional[str] = None,
    consent_version: str = DEFAULT_MONITORING_CONSENT_VERSION,
    source: str = "web",
    chat_model: Optional[str] = None,
    config: Any = None,
) -> int:
    """
    Persist one user/assistant turn with redacted text and guard metadata.

    Parameters
    ----------
    database : DatabaseManager
        Open database manager.
    conversation_id : str
        Conversation UUID.
    user_message : str
        Original user message (redacted before storage).
    assistant_message : str
        Original assistant message (redacted before storage).
    guard : dict, optional
        Guard decision metadata for the user message.
    guard_model : str, optional
        Guard model name.
    consent_version : str, optional
        Consent version accepted by the user.
    source : str, optional
        Origin of the conversation.
    chat_model : str, optional
        Chat model name.
    config : Any, optional
        Configuration object.

    Returns
    -------
    int
        The zero-based turn index that was stored.
    """
    config = config or get_config()
    user_redaction = redact_text(user_message, seed=conversation_id, config=config)
    assistant_redaction = redact_text(assistant_message, seed=conversation_id, config=config)

    database.ensure_monitoring_conversation(
        conversation_id,
        consent_version=consent_version,
        source=source,
        chat_model=chat_model,
    )
    turn_index = database.next_monitoring_turn_index(conversation_id)
    database.add_monitoring_message(
        conversation_id,
        turn_index,
        "user",
        user_redaction.text,
        redaction_applied=user_redaction.applied,
        redaction_model=user_redaction.model,
        redaction_strategy=user_redaction.strategy,
        guard=guard,
        guard_model=guard_model,
    )
    database.add_monitoring_message(
        conversation_id,
        turn_index,
        "assistant",
        assistant_redaction.text,
        redaction_applied=assistant_redaction.applied,
        redaction_model=assistant_redaction.model,
        redaction_strategy=assistant_redaction.strategy,
    )
    database.finish_monitoring_turn(conversation_id)
    return turn_index


def record_guard_telemetry(
    database: Any,
    *,
    guard: Optional[Dict[str, Any]],
    guard_model: Optional[str] = None,
    source: str = "web",
    config: Any = None,
) -> None:
    """
    Record a text-free aggregate guard observation when telemetry is enabled.

    Parameters
    ----------
    database : DatabaseManager
        Open database manager.
    guard : dict, optional
        Guard decision metadata.
    guard_model : str, optional
        Guard model name.
    source : str, optional
        Origin of the observation.
    config : Any, optional
        Configuration object.
    """
    config = config or get_config()
    if not getattr(config, "guard_telemetry_enabled", False):
        return
    if not guard:
        return
    try:
        database.record_guard_telemetry(
            day=datetime.now(timezone.utc).date(),
            source=source,
            guard_model=guard_model,
            guard_label=guard.get("label"),
            guard_reason=guard.get("reason"),
            guard_blocked=guard.get("blocked"),
            guard_checked=guard.get("checked"),
            scope_probability=guard.get("scope_probability"),
            jailbreak_probability=guard.get("jailbreak_probability"),
        )
    except Exception as exc:  # pragma: no cover - telemetry must never break chat
        logger.warning("Failed to record guard telemetry: %s", exc)
