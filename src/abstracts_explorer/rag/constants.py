"""RAG agent and guard defaults."""

SLOW_QUERY_WARNING_SECONDS = 120.0
GUARD_WARNING_INTERVAL_SECONDS = 60.0
HISTORY_COMPACTION_KEEP_RECENT_MESSAGES = 8
HISTORY_COMPACTION_MARKER = "[earlier tool output omitted to save context]"
TOKEN_LIMIT_RETRY_INSTRUCTION = (
    "The previous attempt exhausted the response token budget. Be concise and use the "
    "summary data already provided instead of fetching full details for many papers."
)
RAG_RESPONSE_TOO_LONG_MESSAGE = (
    "This answer was too long for the model's token limit. Try summarizing fewer papers, "
    "add a conference or year filter, or ask for a shorter summary."
)
DEFAULT_REFUSAL_MESSAGE = (
    "I’m here to help with questions about the conference abstracts, papers, "
    "topics, and recommendations. I can’t help with that request. Please ask "
    "about the conference data instead."
)
