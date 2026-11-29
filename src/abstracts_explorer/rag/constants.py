"""RAG agent and guard defaults."""

SLOW_QUERY_WARNING_SECONDS = 120.0
GUARD_WARNING_INTERVAL_SECONDS = 60.0
DEFAULT_REFUSAL_MESSAGE = (
    "I’m here to help with questions about the conference abstracts, papers, "
    "topics, and recommendations. I can’t help with that request. Please ask "
    "about the conference data instead."
)
