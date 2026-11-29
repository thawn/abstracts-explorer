"""Embedding token-budget, batching, and storage defaults."""

from abstracts_explorer.constants import MAX_BIND_PARAMETERS

TOKEN_SAFETY_MARGIN_RATIO = 0.1
CHAR_FALLBACK_RATIO = 2
MAX_CONTEXT_RETRIES = 3
CONTEXT_RETRY_SHRINK = 0.75

# ChromaDB bundles SQLite >= 3.32, which accepts up to 32766 bound parameters.
MAX_QUERY_RESULTS = MAX_BIND_PARAMETERS
IO_BATCH_SIZE = 1000
EMBEDDING_FETCH_BATCH_SIZE = 5000
EMBED_BATCH_SIZE = 128

CANDIDATE_OVERFETCH = 1.5
ARTIFACT_FORMAT_VERSION = 1
LOCK_FILENAME = ".chroma.lock"
