"""Shared constants for the web UI HTTP API.

Every ``/api/*`` error response uses the envelope
``{"error": "<message>", "code": "<stable_code>"}``.  The ``ERROR_*`` constants
in this module define the stable code vocabulary; clients and tests should
match on those values rather than on human-readable messages.
"""

from typing import Dict, Optional

# Stable error codes (part of the public HTTP API contract).
ERROR_BAD_REQUEST = "bad_request"
ERROR_INVALID_JSON = "invalid_json"
ERROR_MISSING_BODY = "missing_body"
ERROR_UNSUPPORTED_MEDIA_TYPE = "unsupported_media_type"
ERROR_PAYLOAD_TOO_LARGE = "payload_too_large"
ERROR_NOT_FOUND = "not_found"
ERROR_METHOD_NOT_ALLOWED = "method_not_allowed"
ERROR_CONFLICT = "conflict"
ERROR_READ_ONLY = "read_only"
ERROR_RATE_LIMITED = "rate_limited"
ERROR_UPSTREAM_RATE_LIMITED = "upstream_rate_limited"
ERROR_UPSTREAM_TIMEOUT = "upstream_timeout"
ERROR_UPSTREAM_UNAVAILABLE = "upstream_unavailable"
ERROR_UPSTREAM_ERROR = "upstream_error"
ERROR_TOOL_ERROR = "tool_error"
ERROR_INTERNAL = "internal_error"

# Default code for an HTTP status when no explicit code is supplied.
DEFAULT_ERROR_CODES: Dict[int, str] = {
    400: ERROR_BAD_REQUEST,
    403: ERROR_READ_ONLY,
    404: ERROR_NOT_FOUND,
    405: ERROR_METHOD_NOT_ALLOWED,
    409: ERROR_CONFLICT,
    413: ERROR_PAYLOAD_TOO_LARGE,
    415: ERROR_UNSUPPORTED_MEDIA_TYPE,
    429: ERROR_RATE_LIMITED,
    500: ERROR_INTERNAL,
    502: ERROR_UPSTREAM_ERROR,
    503: ERROR_UPSTREAM_UNAVAILABLE,
    504: ERROR_UPSTREAM_TIMEOUT,
}


def default_error_code(status_code: int) -> str:
    """
    Return the stable error code for an HTTP status.

    Parameters
    ----------
    status_code : int
        HTTP status code.

    Returns
    -------
    str
        Stable error code; falls back to ``bad_request`` for 4xx and
        ``internal_error`` for everything else.
    """
    if status_code in DEFAULT_ERROR_CODES:
        return DEFAULT_ERROR_CODES[status_code]
    return ERROR_BAD_REQUEST if 400 <= status_code < 500 else ERROR_INTERNAL


# Default distance threshold for semantic search (L2 distance in embedding space).
# Lower values are stricter (fewer, more similar results).
DEFAULT_SEARCH_DISTANCE_THRESHOLD = 1.2

# User-facing fallback messages for upstream failures.
TIMEOUT_ERROR_MESSAGE = (
    "The AI service took too long to respond. Please try again. "
    "If this keeps happening, try a shorter question or fewer papers."
)
UNAVAILABLE_ERROR_MESSAGE = "The AI service is temporarily unavailable. Please try again in a moment."
GENERIC_ERROR_MESSAGE = "Something went wrong while processing your request. Please try again."

# Input caps shared by API routes.
MAX_FILTER_ITEMS = 100
MAX_QUERY_LENGTH = 2000
MAX_CHAT_MESSAGE_LENGTH = 8000
MAX_PRIORITY_ENTRIES = 1000
MAX_SEARCH_TERM_LENGTH = 500
MAX_TRANSCRIPT_MESSAGES = 200
MAX_TRANSCRIPT_CHARS = 20000
MAX_CLUSTER_RESULTS = 1000
MAX_BATCH_PAPER_IDS = 1000
MAX_CHAT_CONTEXT_PAPERS = 100
MAX_CONFERENCE_LENGTH = 200
MAX_LOCATION_LENGTH = 200
MAX_PAPER_UID_LENGTH = 256
MAX_DISTANCE = 10000.0
MIN_YEAR = 1900
MAX_YEAR = 2100
MAX_RATING = 5
MIN_RATING = 0

EXPORT_SORT_ORDERS = frozenset({"search-rating-poster", "rating-poster-search", "poster-search-rating"})

# Rate limiting and in-memory chat session storage.
RATE_LIMIT_MAX_CLIENTS = 4096
CHAT_SESSION_CACHE_MAX = 1024
CHAT_HISTORY_SWEEP_INTERVAL_SECONDS = 3600
DEFAULT_CHAT_HISTORY_TTL_SECONDS = 86400

# Transport/caching constants.
GZIP_MIN_BYTES = 64 * 1024
METADATA_CACHE_TTL_SECONDS = 60
METADATA_CACHE_ENDPOINTS = frozenset(
    {
        "available-filters",
        "filters",
        "stats",
        "papers-per-year",
        "embedding-model-check",
    }
)
METADATA_CACHE_PATHS = frozenset(f"/api/{name}" for name in METADATA_CACHE_ENDPOINTS)

# Web request profiling.
PROFILING_EXTENSION_KEY = "abstracts_profiling"
PROFILING_SKIP_PREFIXES = ("/static/",)
PROFILING_SKIP_PATHS = frozenset({"/health", "/favicon.ico"})


def error_code_or_default(status_code: int, code: Optional[str]) -> str:
    """
    Return ``code`` when provided, otherwise the default code for a status.

    Parameters
    ----------
    status_code : int
        HTTP status code.
    code : str or None
        Explicit stable error code.

    Returns
    -------
    str
        Explicit or status-derived stable error code.
    """
    return code or default_error_code(status_code)
