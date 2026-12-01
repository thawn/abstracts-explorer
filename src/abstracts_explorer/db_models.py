"""
Database Models
===============

This module defines SQLAlchemy ORM models for the database tables.
These models support both SQLite and PostgreSQL backends.
"""

from sqlalchemy import (
    Boolean,
    Column,
    Date,
    DateTime,
    Float,
    ForeignKey,
    Index,
    Integer,
    MetaData,
    String,
    Text,
    UniqueConstraint,
    func,
)
from sqlalchemy.orm import DeclarativeBase

from abstracts_explorer.utils.time_utils import utcnow

NAMING_CONVENTION = {
    "ix": "ix_%(column_0_label)s",
    "uq": "uq_%(table_name)s_%(column_0_name)s",
    "ck": "ck_%(table_name)s_%(constraint_name)s",
    "fk": "fk_%(table_name)s_%(column_0_name)s_%(referred_table_name)s",
    "pk": "pk_%(table_name)s",
}


class Base(DeclarativeBase):
    """Base class for all database models."""

    metadata = MetaData(naming_convention=NAMING_CONVENTION)


def timestamp_column(*, onupdate: bool = False) -> Column:
    """
    Build a timezone-aware UTC timestamp column.

    All timestamp columns in this module share the same definition:
    ``DateTime(timezone=True)``, not nullable, defaulting to the current UTC
    time on the client side and ``now()`` on the server side.  When
    *onupdate* is true, the value is also refreshed on every UPDATE.

    Parameters
    ----------
    onupdate : bool, optional
        Refresh the timestamp on every update, by default False.

    Returns
    -------
    Column
        Configured timestamp column.
    """
    kwargs: dict = {}
    if onupdate:
        kwargs["onupdate"] = utcnow
    return Column(
        DateTime(timezone=True),
        nullable=False,
        default=utcnow,
        server_default=func.now(),
        **kwargs,
    )


class Paper(Base):
    """
    Paper model representing a research paper.

    This uses the lightweight schema from LightweightPaper model.

    Attributes
    ----------
    uid : str
        Unique identifier (hash-based, primary key).
    original_id : str, optional
        Original ID from the source (e.g., OpenReview ID).
    title : str
        Paper title.
    authors : str, optional
        Semicolon-separated list of author names.
    abstract : str, optional
        Paper abstract.
    session : str, optional
        Conference session name.
    poster_position : str, optional
        Poster position identifier.
    paper_pdf_url : str, optional
        URL to paper PDF.
    poster_image_url : str, optional
        URL to poster image.
    url : str, optional
        General URL for the paper.
    room_name : str, optional
        Room name for presentation.
    keywords : str, optional
        Comma-separated source keywords as provided by the downloader.
    generated_keywords : str, optional
        Comma-separated TF-IDF keywords generated from the title and abstract.
        These are used for runtime topic aggregation; source ``keywords`` are
        kept but not used for topic extraction.
    starttime : str, optional
        Start time of presentation.
    endtime : str, optional
        End time of presentation.
    award : str, optional
        Award received (e.g., "Best Paper").
    year : int, optional
        Publication year.
    conference : str, optional
        Conference name (e.g., "NeurIPS", "ICLR").
    location : str, optional
        Physical location (city/site) where this presentation takes place.
    content_hash : str, optional
        SHA-256 content hash of the title and abstract. Identical
        presentations of the same abstract share this value.
    created_at : datetime
        Timestamp when record was created.
    """

    __tablename__ = "papers"
    __table_args__ = (
        Index("ix_papers_conference_year", "conference", "year"),
        Index("ix_papers_conference_year_session", "conference", "year", "session"),
    )

    uid = Column(String(16), primary_key=True, index=True)
    original_id = Column(String, nullable=True, index=True)
    title = Column(Text, nullable=False, index=True)
    authors = Column(Text, nullable=True)
    abstract = Column(Text, nullable=True)
    session = Column(String, nullable=True, index=True)
    poster_position = Column(String, nullable=True)
    paper_pdf_url = Column(String, nullable=True)
    poster_image_url = Column(String, nullable=True)
    url = Column(String, nullable=True)
    room_name = Column(String, nullable=True)
    keywords = Column(Text, nullable=True)
    generated_keywords = Column(Text, nullable=True)
    starttime = Column(String, nullable=True)
    endtime = Column(String, nullable=True)
    award = Column(String, nullable=True)
    year = Column(Integer, nullable=True, index=True)
    conference = Column(String, nullable=True, index=True)
    location = Column(String, nullable=True, index=True)
    content_hash = Column(String(71), nullable=True, index=True)
    created_at = timestamp_column()

    def __repr__(self) -> str:
        """String representation of Paper."""
        return f"<Paper(uid='{self.uid}', title='{self.title[:50]}...')>"


class EmbeddingsMetadata(Base):
    """
    Embeddings metadata model.

    Tracks which embedding model was used for the vector embeddings.

    Attributes
    ----------
    id : int
        Auto-incrementing primary key.
    embedding_model : str
        Name of the embedding model used.
    created_at : datetime
        Timestamp when record was created.
    updated_at : datetime
        Timestamp when record was last updated.
    """

    __tablename__ = "embeddings_metadata"

    id = Column(Integer, primary_key=True, autoincrement=True)
    embedding_model = Column(String, nullable=False)
    created_at = timestamp_column()
    updated_at = timestamp_column(onupdate=True)

    def __repr__(self) -> str:
        """String representation of EmbeddingsMetadata."""
        return f"<EmbeddingsMetadata(id={self.id}, model='{self.embedding_model}')>"


class ClusteringCache(Base):
    """
    Clustering cache model.

    Stores cached clustering results including visualization coordinates.
    When only the dimensionality reduction method changes, the clustering
    results (assignments, labels, hierarchy) are reused and only the reduction
    is re-applied, avoiding expensive re-clustering.

    Attributes
    ----------
    id : int
        Auto-incrementing primary key.
    embedding_model : str
        Name of the embedding model used.
    conference : str, optional
        Conference name this cache entry is scoped to (e.g., 'NeurIPS').
    year : int, optional
        Conference year this cache entry is scoped to.
    reduction_method : str
        Dimensionality reduction method used (e.g., 'umap').
    n_components : int
        Number of dimensions after reduction.
    clustering_method : str
        Clustering algorithm used (e.g., 'kmeans', 'dbscan').
    n_clusters : int, optional
        Actual number of clusters in the cached results.
    clustering_params : str
        JSON string of additional clustering parameters.
    results_json : str
        JSON string containing full clustering results including points
        with visualization coordinates.
    created_at : datetime
        Timestamp when cache was created.
    """

    __tablename__ = "clustering_cache"

    id = Column(Integer, primary_key=True, autoincrement=True)
    embedding_model = Column(String, nullable=False, index=True)
    conference = Column(String, nullable=True, index=True)
    year = Column(Integer, nullable=True, index=True)
    reduction_method = Column(String, nullable=False)
    n_components = Column(Integer, nullable=False)
    clustering_method = Column(String, nullable=False, index=True)
    n_clusters = Column(Integer, nullable=True)
    clustering_params = Column(Text, nullable=True)
    results_json = Column(Text, nullable=False)
    created_at = timestamp_column()

    def __repr__(self) -> str:
        """String representation of ClusteringCache."""
        return (
            f"<ClusteringCache(id={self.id}, conference='{self.conference}', "
            f"year={self.year}, method='{self.clustering_method}', n_clusters={self.n_clusters})>"
        )


class ValidationData(Base):
    """
    Validation data model.

    Stores anonymized user-donated data about interesting papers
    for validation and service improvement purposes.

    Attributes
    ----------
    id : int
        Auto-incrementing primary key.
    paper_uid : str
        Paper UID reference (anonymized - no direct user identification).
    priority : int
        User-assigned priority/rating (1-5).
    search_term : str, optional
        Search term or context associated with this paper.
    donated_at : datetime
        Timestamp when data was donated.
    """

    __tablename__ = "validation_data"

    id = Column(Integer, primary_key=True, autoincrement=True)
    paper_uid = Column(String(16), nullable=False, index=True)
    priority = Column(Integer, nullable=False)
    search_term = Column(String, nullable=True)
    donated_at = timestamp_column()

    def __repr__(self) -> str:
        """String representation of ValidationData."""
        return f"<ValidationData(id={self.id}, paper_uid='{self.paper_uid}', priority={self.priority})>"


class ChatDonation(Base):
    """
    Chat donation model.

    Stores anonymized user-donated chat transcripts with thumbs up/down
    feedback for improving the chat system.

    Attributes
    ----------
    id : int
        Auto-incrementing primary key.
    rating : str
        User feedback rating ('up' or 'down').
    transcript : str
        JSON string containing the chat transcript (list of messages).
    donated_at : datetime
        Timestamp when data was donated.
    """

    __tablename__ = "chat_donations"

    id = Column(Integer, primary_key=True, autoincrement=True)
    rating = Column(String, nullable=False)
    transcript = Column(Text, nullable=False)
    donated_at = timestamp_column()

    def __repr__(self) -> str:
        """String representation of ChatDonation."""
        return f"<ChatDonation(id={self.id}, rating='{self.rating}')>"


class EvalQAPair(Base):
    """
    Evaluation query/answer pair.

    Stores queries and their expected answers for automatic evaluation of the
    RAG system. Supports multi-turn conversations via ``conversation_id`` and
    ``turn_number``.

    Attributes
    ----------
    id : int
        Auto-incrementing primary key.
    conversation_id : str
        Groups related queries in a conversation. All turns in the same
        conversation share this ID.
    turn_number : int
        Position within the conversation (0 = initial query, 1+ = follow-ups).
    query : str
        The user query text.
    expected_answer : str
        The expected/reference answer.
    tool_name : str, optional
        The MCP tool expected to be invoked for this query.
    verified : int
        Verification status: 0 = unverified, 1 = verified/approved,
        -1 = rejected/deleted.
    source_info : str, optional
        JSON string with metadata about how the pair was generated
        (e.g. paper UIDs used, generation model).
    created_at : datetime
        Timestamp when the pair was created.
    updated_at : datetime
        Timestamp when the pair was last modified.
    """

    __tablename__ = "eval_qa_pairs"

    id = Column(Integer, primary_key=True, autoincrement=True)
    conversation_id = Column(String, nullable=False, index=True)
    turn_number = Column(Integer, nullable=False, default=0)
    query = Column(Text, nullable=False)
    expected_answer = Column(Text, nullable=False)
    tool_name = Column(String, nullable=True, index=True)
    verified = Column(Integer, nullable=False, default=0)
    source_info = Column(Text, nullable=True)
    created_at = timestamp_column()
    updated_at = timestamp_column(onupdate=True)

    def __repr__(self) -> str:
        """String representation of EvalQAPair."""
        return (
            f"<EvalQAPair(id={self.id}, conv='{self.conversation_id}', "
            f"turn={self.turn_number}, tool='{self.tool_name}')>"
        )


class EvalResult(Base):
    """
    Evaluation run result for a single Q/A pair.

    Stores the actual output from the RAG system when evaluated against a
    stored :class:`EvalQAPair`, together with scoring metrics.

    Attributes
    ----------
    id : int
        Auto-incrementing primary key.
    run_id : str
        Identifier grouping results from the same evaluation run.
    qa_pair_id : int
        ID of the :class:`EvalQAPair` that was evaluated.
    actual_answer : str, optional
        The answer produced by the RAG system.
    actual_tool_name : str, optional
        The MCP tool actually invoked by the RAG system.
    answer_score : float, optional
        LLM-judged quality score (1–5 scale).
    tool_correct : int, optional
        Whether the correct tool was used (1 = yes, 0 = no).
    latency_ms : int, optional
        Wall-clock time for the query in milliseconds.
    error : str, optional
        Error message if the query failed.
    judge_reasoning : str, optional
        The LLM judge's reasoning for the assigned score.
    created_at : datetime
        Timestamp when the result was recorded.
    """

    __tablename__ = "eval_results"

    id = Column(Integer, primary_key=True, autoincrement=True)
    run_id = Column(String, nullable=False, index=True)
    qa_pair_id = Column(Integer, nullable=False, index=True)
    actual_answer = Column(Text, nullable=True)
    actual_tool_name = Column(String, nullable=True)
    answer_score = Column(Float, nullable=True)
    tool_correct = Column(Integer, nullable=True)
    latency_ms = Column(Integer, nullable=True)
    error = Column(Text, nullable=True)
    judge_reasoning = Column(Text, nullable=True)
    created_at = timestamp_column()

    def __repr__(self) -> str:
        """String representation of EvalResult."""
        return (
            f"<EvalResult(id={self.id}, run='{self.run_id}', "
            f"qa_pair={self.qa_pair_id}, score={self.answer_score})>"
        )


class ChatMonitoringConversation(Base):
    """
    Consent-gated monitoring conversation.

    One row groups all turns of a chat conversation captured after the user
    consented to monitoring data collection.  The ``id`` is a random UUID that
    is also held by the client so the user can delete their data.

    Attributes
    ----------
    id : str
        Random UUID primary key (also used for erasure).
    source : str
        Origin of the conversation (``"web"`` or ``"cli"``).
    chat_model : str, optional
        Chat model that produced the assistant answers.
    consent_version : str
        Version of the consent text the user accepted.
    consented_at : datetime
        Server-side timestamp when consent was recorded.
    started_at : datetime
        First turn timestamp.
    ended_at : datetime, optional
        Last turn timestamp.
    review_status : str
        Curation state: ``"pending"``, ``"approved"`` or ``"rejected"``.
    donated_at : datetime
        Row creation timestamp.
    """

    __tablename__ = "chat_monitoring_conversations"

    id = Column(String(36), primary_key=True)
    source = Column(String(32), nullable=False, default="web")
    chat_model = Column(String(255), nullable=True)
    consent_version = Column(String(32), nullable=False)
    consented_at = timestamp_column()
    started_at = timestamp_column()
    ended_at = Column(DateTime(timezone=True), nullable=True)
    review_status = Column(String(16), nullable=False, default="pending")
    donated_at = timestamp_column()

    def __repr__(self) -> str:
        """String representation of ChatMonitoringConversation."""
        return (
            f"<ChatMonitoringConversation(id='{self.id}', source='{self.source}', "
            f"review_status='{self.review_status}')>"
        )


class ChatMonitoringMessage(Base):
    """
    One redacted message of a monitoring conversation.

    User turns carry the Ollaya guard classification; assistant turns carry an
    optional thumbs up/down rating.  Text is always the anonymized version.

    Attributes
    ----------
    id : int
        Auto-incrementing primary key.
    conversation_id : str
        Foreign key to :class:`ChatMonitoringConversation`.
    turn_index : int
        Zero-based conversation turn (shared by the user and assistant rows).
    role : str
        ``"user"`` or ``"assistant"``.
    text : str
        Anonymized message text.
    redaction_applied : bool
        Whether at least one PII span was replaced.
    redaction_model : str, optional
        Detector model used (``None`` when regex-only).
    redaction_strategy : str, optional
        ``"surrogate"`` or ``"tag"``.
    guard_model : str, optional
        Guard model name (user turns only).
    guard_label : str, optional
        Guard scope label (``"A"``, ``"B"`` or ``"C"``).
    guard_scope_probability : float, optional
        Guard scope probability.
    guard_jailbreak_probability : float, optional
        Guard jailbreak probability.
    guard_blocked : bool, optional
        Whether the guard blocked the message.
    guard_checked : bool, optional
        Whether the guard actually ran.
    guard_reason : str, optional
        Machine-readable guard reason.
    rating : str, optional
        Thumbs rating (``"up"``/``"down"``) for assistant turns.
    created_at : datetime
        Row creation timestamp.
    """

    __tablename__ = "chat_monitoring_messages"
    __table_args__ = (
        UniqueConstraint("conversation_id", "turn_index", "role", name="uq_chat_monitoring_message_turn"),
    )

    id = Column(Integer, primary_key=True, autoincrement=True)
    conversation_id = Column(
        String(36),
        ForeignKey(
            "chat_monitoring_conversations.id",
            name="fk_chat_monitoring_messages_conversation",
            ondelete="CASCADE",
        ),
        nullable=False,
        index=True,
    )
    turn_index = Column(Integer, nullable=False)
    role = Column(String(16), nullable=False)
    text = Column(Text, nullable=False)
    redaction_applied = Column(Boolean, nullable=False, default=False)
    redaction_model = Column(String(255), nullable=True)
    redaction_strategy = Column(String(32), nullable=True)
    guard_model = Column(String(255), nullable=True)
    guard_label = Column(String(8), nullable=True)
    guard_scope_probability = Column(Float, nullable=True)
    guard_jailbreak_probability = Column(Float, nullable=True)
    guard_blocked = Column(Boolean, nullable=True)
    guard_checked = Column(Boolean, nullable=True)
    guard_reason = Column(String(32), nullable=True)
    rating = Column(String(8), nullable=True)
    created_at = timestamp_column()

    def __repr__(self) -> str:
        """String representation of ChatMonitoringMessage."""
        return (
            f"<ChatMonitoringMessage(id={self.id}, conv='{self.conversation_id}', "
            f"turn={self.turn_index}, role='{self.role}')>"
        )


class GuardTelemetryDaily(Base):
    """
    Text-free daily guard classification counters.

    Stores aggregated counts and scope/jailbreak probability sums so coverage can be tracked
    without retaining any personal data.

    Attributes
    ----------
    id : int
        Auto-incrementing primary key.
    day : datetime.date
        UTC day bucket.
    source : str
        Origin (``"web"``, ``"cli"`` or ``"eval"``).
    guard_model : str
        Guard model name (empty string when unavailable).
    guard_label : str
        Winning scope label (empty string when unavailable).
    guard_reason : str
        Machine-readable guard reason.
    guard_blocked : bool
        Whether the message was blocked.
    guard_checked : bool
        Whether the guard actually ran.
    count : int
        Number of observations in this bucket.
    scope_probability_sum : float
        Sum of scope probabilities (for computing a mean).
    jailbreak_probability_sum : float
        Sum of jailbreak probabilities (for computing a mean).
    """

    __tablename__ = "guard_telemetry_daily"
    __table_args__ = (
        UniqueConstraint(
            "day",
            "source",
            "guard_model",
            "guard_label",
            "guard_reason",
            "guard_blocked",
            "guard_checked",
            name="uq_guard_telemetry_daily_dimensions",
        ),
    )

    id = Column(Integer, primary_key=True, autoincrement=True)
    day = Column(Date, nullable=False, index=True)
    source = Column(String(32), nullable=False, default="")
    guard_model = Column(String(255), nullable=False, default="")
    guard_label = Column(String(8), nullable=False, default="")
    guard_reason = Column(String(32), nullable=False, default="")
    guard_blocked = Column(Boolean, nullable=False, default=False)
    guard_checked = Column(Boolean, nullable=False, default=False)
    count = Column(Integer, nullable=False, default=0)
    scope_probability_sum = Column(Float, nullable=False, default=0.0)
    jailbreak_probability_sum = Column(Float, nullable=False, default=0.0)

    def __repr__(self) -> str:
        """String representation of GuardTelemetryDaily."""
        return (
            f"<GuardTelemetryDaily(day={self.day}, source='{self.source}', "
            f"label='{self.guard_label}', count={self.count})>"
        )


__all__ = [
    "Base",
    "timestamp_column",
    "Paper",
    "EmbeddingsMetadata",
    "ClusteringCache",
    "ValidationData",
    "ChatDonation",
    "EvalQAPair",
    "EvalResult",
    "ChatMonitoringConversation",
    "ChatMonitoringMessage",
    "GuardTelemetryDaily",
]
