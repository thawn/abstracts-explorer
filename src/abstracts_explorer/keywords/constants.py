"""TF-IDF keyword generation and extraction defaults."""

from typing import Tuple

MAX_KEYWORDS = 8
MAX_FEATURES = 2000
NGRAM_RANGE: Tuple[int, int] = (1, 2)
BATCH_SIZE = 1000

# Runtime extraction from search-result and ORCID fallback inputs.
TFIDF_MAX_FEATURES = 500
TFIDF_SMALL_CORPUS_THRESHOLD = 3
TFIDF_MIN_DF_SMALL = 1
TFIDF_MIN_DF_REGULAR = 2
