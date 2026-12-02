"""
Pydantic models for JSONL data exports and Laya training rows.
"""

from datetime import date, datetime
from typing import Annotated, Any, Literal, Union

from pydantic import BaseModel, ConfigDict, Field, TypeAdapter


class _Record(BaseModel):
    """Base model that ignores unknown fields for forward compatibility."""

    model_config = ConfigDict(extra="ignore")


class ConversationRecord(_Record):
    """One monitoring conversation."""

    type: Literal["conversation"] = "conversation"
    id: str
    source: str
    chat_model: str | None = None
    consent_version: str
    consented_at: datetime
    started_at: datetime
    ended_at: datetime | None = None
    review_status: str
    donated_at: datetime


class MessageRecord(_Record):
    """One redacted monitoring message."""

    type: Literal["message"] = "message"
    conversation_id: str
    turn_index: int
    role: Literal["user", "assistant"]
    text: str
    redaction_applied: bool
    redaction_model: str | None = None
    redaction_strategy: str | None = None
    guard_model: str | None = None
    guard_label: str | None = None
    guard_scope_probability: float | None = None
    guard_jailbreak_probability: float | None = None
    guard_blocked: bool | None = None
    guard_checked: bool | None = None
    guard_reason: str | None = None
    rating: Literal["up", "down"] | None = None
    created_at: datetime


class GuardTelemetryRecord(_Record):
    """One text-free guard telemetry bucket."""

    type: Literal["guard_telemetry"] = "guard_telemetry"
    day: date
    source: str
    guard_model: str
    guard_label: str
    guard_reason: str
    guard_blocked: bool
    guard_checked: bool
    count: int
    scope_probability_sum: float
    jailbreak_probability_sum: float


MonitoringRecord = Annotated[
    Union[ConversationRecord, MessageRecord, GuardTelemetryRecord],
    Field(discriminator="type"),
]
monitoring_record_adapter = TypeAdapter(MonitoringRecord)  # type: ignore[arg-type]


class ChatDonationRecord(_Record):
    """One donated chat transcript."""

    type: Literal["chat_donation"] = "chat_donation"
    rating: Literal["up", "down"]
    transcript: list[dict[str, Any]]
    donated_at: datetime


class ValidationDataRecord(_Record):
    """One donated interesting-paper rating."""

    type: Literal["validation_data"] = "validation_data"
    paper_uid: str
    priority: int
    search_term: str | None = None
    donated_at: datetime


FeedbackRecord = Annotated[
    Union[ChatDonationRecord, ValidationDataRecord],
    Field(discriminator="type"),
]
feedback_record_adapter = TypeAdapter(FeedbackRecord)  # type: ignore[arg-type]


class ExportMeta(_Record):
    """Sidecar metadata for a JSONL export file."""

    version: int
    dataset: Literal["monitoring", "feedback"]
    exported_at: datetime
    records: dict[str, int]


class ChoiceQuestion(_Record):
    """A Laya choice question."""

    type: Literal["choice"] = "choice"
    instructions: str
    criteria: dict[str, str] | list[str]


class ScoreQuestion(_Record):
    """A Laya ordinal score question."""

    type: Literal["score"] = "score"
    instructions: str
    criteria: list[str]


class NoulQuestion(_Record):
    """A Laya yes/no (noul) question."""

    type: Literal["noul"] = "noul"
    instructions: str
    criteria: dict[str, str] | None = None


LayaQuestion = Annotated[Union[ChoiceQuestion, ScoreQuestion, NoulQuestion], Field(discriminator="type")]


class LayaTrainingRow(_Record):
    """One row in Laya's fine-tuning JSONL format."""

    state: str | dict[str, Any] | list[Any]
    questions: dict[str, LayaQuestion]
    expected: dict[str, str | bool | int | float]


class TrainingMeta(_Record):
    """Sidecar metadata for a Laya training export file."""

    version: int
    dataset: str
    exported_at: datetime
    rows: int
    questions: list[str]
