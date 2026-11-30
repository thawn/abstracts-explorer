"""
Database package.

``DatabaseManager`` is composed from per-responsibility mixins (papers,
search, catalog, caches, donations, evaluation, monitoring, transfer) and re-exported
here together with the errors and module-level helpers.  The public import
surface remains ``abstracts_explorer.db``.
"""

from abstracts_explorer.db_models import Base
from abstracts_explorer.db.errors import (
    DatabaseError,
    EmbeddingModelConflictError,
    normalize_model_name,
)
from abstracts_explorer.db.filters import PaperFilters
from abstracts_explorer.db.manager import DatabaseManager
from abstracts_explorer.db.search import (
    DistanceSearchOptions,
    KeywordSearchOptions,
    PaperMatch,
    SearchOptions,
)
from abstracts_explorer.db.migrations import (
    MigrationStatus,
    current_revision,
    downgrade_to,
    get_status,
    head_revision,
    pending_revisions,
    run_migrations,
    stamp_revision,
    verify_schema,
)
from abstracts_explorer.db.session import (
    mask_database_url,
    reset_metadata_cache,
    reset_schema_cache,
)
from abstracts_explorer.utils.read_only import ReadOnlyError

__all__ = [
    "Base",
    "DatabaseError",
    "DatabaseManager",
    "EmbeddingModelConflictError",
    "MigrationStatus",
    "ReadOnlyError",
    "PaperFilters",
    "PaperMatch",
    "SearchOptions",
    "KeywordSearchOptions",
    "DistanceSearchOptions",
    "current_revision",
    "downgrade_to",
    "get_status",
    "head_revision",
    "normalize_model_name",
    "mask_database_url",
    "pending_revisions",
    "reset_metadata_cache",
    "reset_schema_cache",
    "run_migrations",
    "stamp_revision",
    "verify_schema",
]
