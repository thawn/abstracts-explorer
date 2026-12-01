"""
Tests for the registry module.

Tests the oras-based registry client, DatabaseManager export/import methods,
EmbeddingsManager export/import methods, and CLI command integration.
"""

import argparse
import json
import sqlite3
from unittest.mock import MagicMock, Mock, patch

import pytest

from abstracts_explorer._version import __version__
from abstracts_explorer.config import get_config
from abstracts_explorer.db import DatabaseError, DatabaseManager
from abstracts_explorer.plugin import LightweightPaper
from abstracts_explorer.oci_registry import (
    EmbeddingModelMismatchError,
    RegistryClient,
    RegistryError,
    _build_tag,
    _sanitize_str_for_oci_tag,
)
from tests.conftest import get_env_test_path, set_test_db

# Sanitized version string used in expected tag assertions
_VER = _sanitize_str_for_oci_tag(__version__)

# ---------------------------------------------------------------------------
# Helper utilities
# ---------------------------------------------------------------------------


def _make_sample_papers():
    """Create sample LightweightPaper objects for testing."""
    return [
        LightweightPaper(
            title="Paper One",
            authors=["Author A"],
            abstract="Abstract for paper one",
            session="Session 1",
            poster_position="A1",
            year=2024,
            conference="neurips",
        ),
        LightweightPaper(
            title="Paper Two",
            authors=["Author B", "Author C"],
            abstract="Abstract for paper two",
            session="Session 2",
            poster_position="B2",
            year=2024,
            conference="iclr",
        ),
        LightweightPaper(
            title="Paper Three",
            authors=["Author D"],
            abstract="Abstract for paper three",
            session="Session 3",
            poster_position="C3",
            year=2025,
            conference="neurips",
        ),
    ]


def _populate_test_db(db_path):
    """Create and populate a test database with papers only (no clustering cache).

    Use :func:`_populate_test_db_with_cache` when you also need clustering cache
    entries (e.g. for upload tests that require a non-empty clustering cache).
    """
    set_test_db(db_path)
    db = DatabaseManager()
    db.create_tables()
    db.add_papers(_make_sample_papers())
    return db


def _populate_test_db_with_cache(db_path):
    """Create and populate a test database with papers AND clustering cache, return the DatabaseManager."""
    from abstracts_explorer.db_models import ClusteringCache

    db = _populate_test_db(db_path)
    papers = _make_sample_papers()
    for conf, yr in {(p.conference, p.year) for p in papers}:
        db._session.add(
            ClusteringCache(
                embedding_model="test-model",
                reduction_method="pca",
                n_components=2,
                clustering_method="kmeans",
                n_clusters=2,
                conference=conf,
                year=yr,
                results_json=json.dumps({"points": []}),
            )
        )
    db._session.commit()
    return db


def _make_clustering_cache_file(path, entries=None):
    """Create a minimal clustering cache JSON file for testing."""
    data = {"entries": entries or []}
    path.write_text(json.dumps(data))
    return path


class TestSanitizeStrForOciTag:
    """Tests for the _sanitize_str_for_oci_tag helper (model names and version strings)."""

    def test_simple_model(self):
        """Simple model name passes through."""
        assert _sanitize_str_for_oci_tag("text-embedding-ada-002") == "text-embedding-ada-002"

    def test_uppercase(self):
        """Value is lowercased."""
        assert _sanitize_str_for_oci_tag("Text-Embedding-ADA-002") == "text-embedding-ada-002"

    def test_special_chars(self):
        """Non-allowed characters are replaced with hyphens."""
        assert _sanitize_str_for_oci_tag("model/name:v1") == "model-name-v1"

    def test_collapsed_hyphens(self):
        """Consecutive hyphens are collapsed."""
        assert _sanitize_str_for_oci_tag("my--model") == "my-model"

    def test_dots_underscores_preserved(self):
        """Dots and underscores are kept."""
        assert _sanitize_str_for_oci_tag("model_v1.2") == "model_v1.2"

    def test_simple_version(self):
        """Simple release version passes through unchanged."""
        assert _sanitize_str_for_oci_tag("1.0.0") == "1.0.0"

    def test_dev_version(self):
        """Dev pre-release version passes through unchanged."""
        assert _sanitize_str_for_oci_tag("0.1.dev2") == "0.1.dev2"

    def test_local_segment_plus_replaced(self):
        """PEP 440 '+' local-version separator is replaced with '-'."""
        assert _sanitize_str_for_oci_tag("0.1.dev2+g2abcfb2a2") == "0.1.dev2-g2abcfb2a2"

    def test_version_uppercase_lowercased(self):
        """Version string is lowercased."""
        assert _sanitize_str_for_oci_tag("1.0.0.Post1") == "1.0.0.post1"


class TestBuildTag:
    """Tests for the _build_tag helper."""

    def test_simple_tag(self):
        """Tag is built from conference, year, embedding model and version."""
        assert _build_tag("neurips", 2024, embedding_model="model-a", version="1.0.0") == "neurips-2024_model-a_1.0.0"

    def test_case_normalization(self):
        """Conference name is lowercased."""
        assert _build_tag("NeurIPS", 2024, embedding_model="model-a", version="1.0.0") == "neurips-2024_model-a_1.0.0"

    def test_special_characters(self):
        """Special characters are replaced with hyphens."""
        assert (
            _build_tag("ML4PS/workshop", 2025, embedding_model="model-a", version="1.0.0")
            == "ml4ps-workshop-2025_model-a_1.0.0"
        )

    def test_conference_only_tag(self):
        """Tag without year contains conference, model and version."""
        assert _build_tag("neurips", embedding_model="model-a", version="1.0.0") == "neurips_model-a_1.0.0"

    def test_conference_only_tag_normalized(self):
        """Conference-only tag is lowercased and sanitized."""
        assert (
            _build_tag("ML4PS/workshop", embedding_model="model-a", version="1.0.0") == "ml4ps-workshop_model-a_1.0.0"
        )

    def test_tag_with_embedding_model(self):
        """Embedding model is appended after underscore separator."""
        assert _build_tag("neurips", 2024, embedding_model="text-embedding-ada-002", version="1.0.0") == (
            "neurips-2024_text-embedding-ada-002_1.0.0"
        )

    def test_tag_conference_only_with_model(self):
        """Conference-only tag includes the embedding model and version."""
        assert (
            _build_tag("neurips", embedding_model="text-embedding-ada-002", version="1.0.0")
            == "neurips_text-embedding-ada-002_1.0.0"
        )

    def test_version_with_local_segment(self):
        """Dev version with local segment (PEP 440 '+') is sanitized."""
        assert _build_tag("neurips", 2024, embedding_model="model-a", version="0.1.dev2+g2abcfb2a2") == (
            "neurips-2024_model-a_0.1.dev2-g2abcfb2a2"
        )

    def test_default_version_uses_package_version(self):
        """When version is not given, the package __version__ is used."""
        tag = _build_tag("neurips", 2024, embedding_model="model-a")
        expected_version = _sanitize_str_for_oci_tag(__version__)
        assert tag == f"neurips-2024_model-a_{expected_version}"


# ---------------------------------------------------------------------------
# Tests: _is_conference_level_tag
# ---------------------------------------------------------------------------


class TestIsConferenceLevelTag:
    """Tests for RegistryClient._is_conference_level_tag."""

    def test_conference_only_tag(self):
        """Conference-only tag (no year) is a conference-level tag."""
        assert RegistryClient._is_conference_level_tag("neurips_model-a_1.0.0") is True

    def test_year_specific_tag(self):
        """Tag with a 4-digit year suffix is NOT a conference-level tag."""
        assert RegistryClient._is_conference_level_tag("neurips-2024_model-a_1.0.0") is False

    def test_year_specific_tag_other_year(self):
        """Any 4-digit year suffix marks a year-specific tag."""
        assert RegistryClient._is_conference_level_tag("chi-2026_model_0.4.1") is False

    def test_conference_with_hyphen_no_year(self):
        """Conference name containing a hyphen but no year is still conference-level."""
        assert RegistryClient._is_conference_level_tag("ml4ps-workshop_model_0.4.1") is True

    def test_tag_without_underscore(self):
        """Legacy tag without underscore separator and no year is treated as conference-level."""
        assert RegistryClient._is_conference_level_tag("neurips") is True

    def test_legacy_tag_with_year_no_underscore(self):
        """Legacy year-specific tag without underscore is correctly identified."""
        assert RegistryClient._is_conference_level_tag("neurips-2024") is False

    def test_three_digit_suffix_is_conference_level(self):
        """A 3-digit numeric suffix does NOT make a tag year-specific."""
        assert RegistryClient._is_conference_level_tag("neurips-123_model_1.0.0") is True

    def test_five_digit_suffix_is_conference_level(self):
        """A 5-digit numeric suffix does NOT make a tag year-specific."""
        assert RegistryClient._is_conference_level_tag("neurips-12345_model_1.0.0") is True


# ---------------------------------------------------------------------------
# Tests: RegistryClient initialisation
# ---------------------------------------------------------------------------


class TestRegistryClient:
    """Tests for RegistryClient construction."""

    def test_init_valid_repository(self):
        """Client initializes correctly with valid repository."""
        with patch("oras.client.OrasClient"):
            client = RegistryClient("ghcr.io/thawn/abstracts-data", token="test-token")

        assert client.registry == "ghcr.io"
        assert client.name == "thawn/abstracts-data"
        assert client.repository == "ghcr.io/thawn/abstracts-data"
        assert client.token == "test-token"

    def test_init_invalid_repository(self):
        """RegistryError raised for invalid repository format."""
        with pytest.raises(RegistryError, match="Invalid repository format"):
            RegistryClient("invalid")

    def test_init_empty_parts(self):
        """RegistryError raised for repository with empty parts."""
        with pytest.raises(RegistryError, match="Invalid repository format"):
            RegistryClient("/name")

    def test_init_token_from_env(self, monkeypatch):
        """Token is read from GITHUB_TOKEN environment variable."""
        monkeypatch.setenv("GITHUB_TOKEN", "env-token")
        with patch("oras.client.OrasClient"):
            client = RegistryClient("ghcr.io/thawn/abstracts-data")
        assert client.token == "env-token"

    def test_list_tags(self):
        """Tags are listed from registry."""
        with patch("oras.client.OrasClient") as MockOras:
            mock_oras = MockOras.return_value
            mock_oras.get_tags.return_value = ["neurips-2024", "iclr-2025"]
            client = RegistryClient("ghcr.io/thawn/abstracts-data", token="token")
            tags = client.list_tags()

        assert tags == ["neurips-2024", "iclr-2025"]

    def test_list_tags_error(self):
        """RegistryError raised when listing fails."""
        with patch("oras.client.OrasClient") as MockOras:
            mock_oras = MockOras.return_value
            mock_oras.get_tags.side_effect = Exception("network error")
            client = RegistryClient("ghcr.io/thawn/abstracts-data", token="token")

            with pytest.raises(RegistryError, match="Failed to list tags"):
                client.list_tags()

    def test_get_artifact_info(self):
        """Artifact info includes annotations and layers."""
        manifest = {
            "annotations": {
                "com.abstracts-explorer.version": "1.0.0",
                "com.abstracts-explorer.conference": "neurips",
                "com.abstracts-explorer.year": "2024",
            },
            "layers": [
                {
                    "mediaType": "application/octet-stream",
                    "size": 1024,
                    "annotations": {"org.opencontainers.image.title": "papers.db"},
                },
            ],
        }

        with patch("oras.client.OrasClient") as MockOras:
            mock_oras = MockOras.return_value
            mock_oras.get_manifest.return_value = manifest
            client = RegistryClient("ghcr.io/thawn/abstracts-data", token="token")
            info = client.get_artifact_info("neurips-2024")

        assert info["tag"] == "neurips-2024"
        assert info["annotations"]["com.abstracts-explorer.conference"] == "neurips"
        assert len(info["layers"]) == 1


# ---------------------------------------------------------------------------
# Tests: DatabaseManager export/import
# ---------------------------------------------------------------------------


class TestDatabaseExportImport:
    """Tests for DatabaseManager.export_papers_to_sqlite and import_papers_from_sqlite."""

    def test_export_papers_to_sqlite(self, tmp_path):
        """Papers for a specific conference+year are exported."""
        db = _populate_test_db(tmp_path / "source.db")
        try:
            export_path = tmp_path / "export.db"
            count = db.export_papers_to_sqlite(export_path, "neurips", 2024)
            assert count == 1  # Only 1 neurips paper for 2024
            assert export_path.exists()
        finally:
            db.close()

    def test_export_papers_different_year(self, tmp_path):
        """Papers for a different year are exported correctly."""
        db = _populate_test_db(tmp_path / "source.db")
        try:
            export_path = tmp_path / "export.db"
            count = db.export_papers_to_sqlite(export_path, "neurips", 2025)
            assert count == 1  # 1 neurips paper for 2025
        finally:
            db.close()

    def test_export_no_papers_returns_zero(self, tmp_path):
        """Export returns 0 when no papers match."""
        db = _populate_test_db(tmp_path / "source.db")
        try:
            export_path = tmp_path / "export.db"
            count = db.export_papers_to_sqlite(export_path, "icml", 2024)
            assert count == 0
        finally:
            db.close()

    def test_import_replaces_existing(self, tmp_path):
        """Import replaces existing papers for conference+year."""
        db = _populate_test_db(tmp_path / "source.db")
        try:
            export_path = tmp_path / "export.db"
            db.export_papers_to_sqlite(export_path, "neurips", 2024)

            # Import into same database (replaces)
            count = db.import_papers_from_sqlite(export_path, "neurips", 2024)
            assert count == 1

            # Verify the iclr papers still exist (different conference)
            # Note: clustering cache/hierarchical labels are cleared on import
            from abstracts_explorer.db_models import Paper

            total = db._session.query(Paper).count()
            # neurips 2024 (1 replaced) + iclr 2024 (1) + neurips 2025 (1) = 3
            assert total == 3
        finally:
            db.close()

    def test_import_from_export_roundtrip(self, tmp_path):
        """Export + import roundtrip preserves data."""
        # Create source
        db1 = _populate_test_db(tmp_path / "db1.db")
        try:
            export_path = tmp_path / "export.db"
            db1.export_papers_to_sqlite(export_path, "neurips", 2024)
        finally:
            db1.close()

        # Import into fresh database
        target_path = tmp_path / "target.db"
        set_test_db(target_path)
        db2 = DatabaseManager()
        db2.create_tables()
        try:
            count = db2.import_papers_from_sqlite(export_path, "neurips", 2024)
            assert count == 1

            from abstracts_explorer.db_models import Paper

            papers = db2._session.query(Paper).all()
            assert len(papers) == 1
            assert papers[0].conference == "neurips"
            assert papers[0].year == 2024
        finally:
            db2.close()

    def test_resolve_conference_name_from_db(self, tmp_path):
        """resolve_conference_name returns the DB-stored canonical name (case-insensitive match)."""
        # Populate with mixed-case conference name (e.g. "ML4PS")
        set_test_db(tmp_path / "db.db")
        db = DatabaseManager()
        db.create_tables()
        db.add_papers(
            [
                LightweightPaper(
                    title="Paper One",
                    authors=["Author A"],
                    abstract="Abstract",
                    session="Session 1",
                    poster_position="A1",
                    year=2025,
                    conference="ML4PS",
                ),
            ]
        )

        try:
            # Case-insensitive resolution should return stored canonical form
            assert db.resolve_conference_name("ml4ps") == "ML4PS"
            assert db.resolve_conference_name("ML4PS") == "ML4PS"
            assert db.resolve_conference_name("ML4PS") == "ML4PS"
            # Unknown conference raises DatabaseError
            from abstracts_explorer.db import DatabaseError

            with pytest.raises(DatabaseError, match="Failed to resolve conference name"):
                db.resolve_conference_name("unknown")
        finally:
            db.close()

    def test_resolve_conference_name_plugin_fallback(self, tmp_path):
        """resolve_conference_name falls back to plugin conference_name if not in DB."""
        set_test_db(tmp_path / "empty.db")
        db = DatabaseManager()
        db.create_tables()
        try:
            # DB is empty; should fall back to plugin that has "NeurIPS"
            resolved = db.resolve_conference_name("neurips")
            # Plugins define "NeurIPS" as the canonical name
            assert resolved == "NeurIPS"
        finally:
            db.close()

    def test_resolve_conference_name_db_error_still_uses_plugin_fallback(self, tmp_path):
        """A failing DB lookup is logged but does not block plugin fallback."""
        set_test_db(tmp_path / "empty.db")
        db = DatabaseManager()
        db.create_tables()
        try:
            with patch.object(db, "get_conferences", side_effect=DatabaseError("boom")):
                assert db.resolve_conference_name("neurips") == "NeurIPS"
        finally:
            db.close()

    def test_resolve_conference_name_chains_db_error(self, tmp_path):
        """The underlying DB error is attached as the cause of the resolution failure."""
        set_test_db(tmp_path / "empty.db")
        db = DatabaseManager()
        db.create_tables()
        try:
            original = DatabaseError("database unavailable")
            with patch.object(db, "get_conferences", side_effect=original):
                with pytest.raises(DatabaseError, match="Failed to resolve conference name") as excinfo:
                    db.resolve_conference_name("unknown-conf-xyz-999")
            assert excinfo.value.__cause__ is original
        finally:
            db.close()

    def test_import_with_resolved_conference_name(self, tmp_path):
        """Import works correctly when conference name is resolved before calling import."""
        from abstracts_explorer.db_models import Paper

        # Populate with mixed-case conference name (e.g. "ML4PS")
        set_test_db(tmp_path / "db.db")
        db = DatabaseManager()
        db.create_tables()
        db.add_papers(
            [
                LightweightPaper(
                    title="Paper One",
                    authors=["Author A"],
                    abstract="Abstract",
                    session="Session 1",
                    poster_position="A1",
                    year=2025,
                    conference="ML4PS",
                ),
            ]
        )

        try:
            # Export with mixed-case conference
            export_path = tmp_path / "export.db"
            db.export_papers_to_sqlite(export_path, "ML4PS", 2025)

            # Resolve conference name first (as CLI would do), then import with exact name
            resolved = db.resolve_conference_name("ml4ps")
            assert resolved == "ML4PS"

            count = db.import_papers_from_sqlite(export_path, resolved, 2025)
            assert count == 1

            # The paper should exist (imported fresh)
            papers = db._session.query(Paper).filter(Paper.year == 2025).all()
            assert len(papers) == 1
        finally:
            db.close()

    def test_import_duplicate_uid_uses_merge(self, tmp_path):
        """Import handles UID collisions via merge instead of raising UniqueViolation."""
        from abstracts_explorer.db_models import Paper

        # Create a paper with a known UID
        set_test_db(tmp_path / "source.db")
        db = DatabaseManager()
        db.create_tables()
        db.add_papers(
            [
                LightweightPaper(
                    title="Shared Paper",
                    authors=["Author A"],
                    abstract="Updated abstract",
                    session="Session 1",
                    poster_position="A1",
                    year=2025,
                    conference="NeurIPS",
                ),
            ]
        )
        try:
            # Export for NeurIPS/2025
            export_path = tmp_path / "export.db"
            db.export_papers_to_sqlite(export_path, "NeurIPS", 2025)
        finally:
            db.close()

        # Create a target DB with a paper having the same UID (same title+id+conf+year)
        set_test_db(tmp_path / "target.db")
        db2 = DatabaseManager()
        db2.create_tables()
        db2.add_papers(
            [
                LightweightPaper(
                    title="Shared Paper",
                    authors=["Author A"],
                    abstract="Original abstract",
                    session="Session 1",
                    poster_position="A1",
                    year=2025,
                    conference="NeurIPS",
                ),
            ]
        )
        try:
            # Import — same UID paper already exists, merge should update it
            count = db2.import_papers_from_sqlite(export_path, "NeurIPS", 2025)
            assert count == 1

            papers = db2._session.query(Paper).all()
            assert len(papers) == 1
            assert papers[0].abstract == "Updated abstract"
        finally:
            db2.close()

    def test_export_auto_connects(self, tmp_path):
        """Export connects lazily and creates an empty export."""
        set_test_db(tmp_path / "auto.db")
        db = DatabaseManager()
        export_path = tmp_path / "export.db"
        try:
            assert db.export_papers_to_sqlite(export_path, "neurips", 2024) == 0
            assert export_path.exists()
        finally:
            db.close()

    def test_import_rejects_empty_source_without_deleting_local_data(self, tmp_path):
        """An empty export must not wipe the destination conference/year."""
        target_path = tmp_path / "target.db"
        db = _populate_test_db(target_path)
        before = db.get_paper_count()
        try:
            empty_source_path = tmp_path / "empty-source.db"
            other_db = _populate_test_db(tmp_path / "other-source.db")
            assert other_db.export_papers_to_sqlite(empty_source_path, "neurips", 1999) == 0
            other_db.close()

            with pytest.raises(DatabaseError, match="contains no papers"):
                db.import_papers_from_sqlite(empty_source_path, "neurips", 2024)

            assert db.get_paper_count() == before
        finally:
            db.close()

    def test_import_auto_connects(self, tmp_path):
        """Import connects lazily before reporting source errors."""
        set_test_db(tmp_path / "auto.db")
        db = DatabaseManager()
        try:
            with pytest.raises(DatabaseError, match="Failed to import papers"):
                db.import_papers_from_sqlite(tmp_path / "missing.db", "neurips", 2024)
        finally:
            db.close()

    def test_import_embedding_model_mismatch(self, tmp_path):
        """Import raises EmbeddingModelConflictError when embedding models don't match."""
        from abstracts_explorer.db import EmbeddingModelConflictError
        from abstracts_explorer.db_models import EmbeddingsMetadata

        # Create source database with one embedding model
        db1 = _populate_test_db(tmp_path / "db1.db")
        try:
            db1._session.add(EmbeddingsMetadata(embedding_model="model-A"))
            db1._session.commit()
            export_path = tmp_path / "export.db"
            db1.export_papers_to_sqlite(export_path, "neurips", 2024)
        finally:
            db1.close()

        # Create target database with a different embedding model
        target_path = tmp_path / "target.db"
        db2 = _populate_test_db(target_path)
        try:
            db2._session.add(EmbeddingsMetadata(embedding_model="model-B"))
            db2._session.commit()

            with pytest.raises(EmbeddingModelConflictError) as exc_info:
                db2.import_papers_from_sqlite(export_path, "neurips", 2024)
            assert exc_info.value.local_model == "model-B"
            assert exc_info.value.remote_model == "model-A"
        finally:
            db2.close()

    def test_import_embedding_model_consistent(self, tmp_path):
        """Import succeeds when embedding models match."""
        from abstracts_explorer.db_models import EmbeddingsMetadata

        # Create source database
        db1 = _populate_test_db(tmp_path / "db1.db")
        try:
            db1._session.add(EmbeddingsMetadata(embedding_model="model-A"))
            db1._session.commit()
            export_path = tmp_path / "export.db"
            db1.export_papers_to_sqlite(export_path, "neurips", 2024)
        finally:
            db1.close()

        # Create target database with same model
        target_path = tmp_path / "target.db"
        db2 = _populate_test_db(target_path)
        try:
            db2._session.add(EmbeddingsMetadata(embedding_model="model-A"))
            db2._session.commit()

            count = db2.import_papers_from_sqlite(export_path, "neurips", 2024)
            assert count == 1
        finally:
            db2.close()

    def test_import_embedding_model_alias_prefix_ignored(self, tmp_path):
        """Import succeeds when models differ only by alias- prefix."""
        from abstracts_explorer.db_models import EmbeddingsMetadata

        # Create source database with alias-prefixed model
        db1 = _populate_test_db(tmp_path / "db1.db")
        try:
            db1._session.add(EmbeddingsMetadata(embedding_model="alias-qwen3-embeddings-8b"))
            db1._session.commit()
            export_path = tmp_path / "export.db"
            db1.export_papers_to_sqlite(export_path, "neurips", 2024)
        finally:
            db1.close()

        # Create target database with model without alias- prefix
        target_path = tmp_path / "target.db"
        db2 = _populate_test_db(target_path)
        try:
            db2._session.add(EmbeddingsMetadata(embedding_model="qwen3-embeddings-8b"))
            db2._session.commit()

            count = db2.import_papers_from_sqlite(export_path, "neurips", 2024)
            assert count == 1
        finally:
            db2.close()

    def test_import_embedding_metadata_not_overwritten(self, tmp_path):
        """Existing embedding metadata is preserved when consistent."""
        from abstracts_explorer.db_models import EmbeddingsMetadata

        # Create source database
        db1 = _populate_test_db(tmp_path / "db1.db")
        try:
            db1._session.add(EmbeddingsMetadata(embedding_model="model-A"))
            db1._session.commit()
            export_path = tmp_path / "export.db"
            db1.export_papers_to_sqlite(export_path, "neurips", 2024)
        finally:
            db1.close()

        # Create target database with same model
        target_path = tmp_path / "target.db"
        db2 = _populate_test_db(target_path)
        try:
            db2._session.add(EmbeddingsMetadata(embedding_model="model-A"))
            db2._session.commit()

            db2.import_papers_from_sqlite(export_path, "neurips", 2024)

            # Verify only one metadata row remains (the existing one)
            meta_count = db2._session.query(EmbeddingsMetadata).count()
            assert meta_count == 1
        finally:
            db2.close()

    def test_import_scoped_clustering_cache_deletion(self, tmp_path):
        """Only clustering cache entries matching conference+year are deleted on import."""
        from abstracts_explorer.db_models import ClusteringCache

        db = _populate_test_db(tmp_path / "db.db")
        try:
            # Add clustering cache: one for neurips/2024, one for iclr/2024

            db._session.add(
                ClusteringCache(
                    embedding_model="test-model",
                    reduction_method="pca",
                    n_components=2,
                    clustering_method="kmeans",
                    n_clusters=5,
                    conference="neurips",
                    year=2024,
                    results_json="{}",
                )
            )
            db._session.add(
                ClusteringCache(
                    embedding_model="test-model",
                    reduction_method="pca",
                    n_components=2,
                    clustering_method="kmeans",
                    n_clusters=5,
                    conference="iclr",
                    year=2024,
                    results_json="{}",
                )
            )
            db._session.commit()

            # Export neurips 2024
            export_path = tmp_path / "export.db"
            db.export_papers_to_sqlite(export_path, "neurips", 2024)

            # Import neurips 2024 - only the neurips entry should be deleted
            db.import_papers_from_sqlite(export_path, "neurips", 2024)

            remaining = db._session.query(ClusteringCache).all()
            # iclr entry should survive
            iclr_found = any(e.conference == "iclr" for e in remaining)
            assert iclr_found, "The iclr clustering cache entry should be preserved"
        finally:
            db.close()

    def test_import_unscoped_clustering_cache_preserved(self, tmp_path):
        """Clustering cache entries without conference/year are preserved on import."""
        from abstracts_explorer.db_models import ClusteringCache

        db = _populate_test_db(tmp_path / "db.db")
        try:
            # Add a global (unscoped) clustering cache entry
            db._session.add(
                ClusteringCache(
                    embedding_model="test-model",
                    reduction_method="pca",
                    n_components=2,
                    clustering_method="kmeans",
                    n_clusters=5,
                    conference=None,
                    year=None,
                    clustering_params=None,
                    results_json="{}",
                )
            )
            db._session.commit()

            export_path = tmp_path / "export.db"
            db.export_papers_to_sqlite(export_path, "neurips", 2024)
            db.import_papers_from_sqlite(export_path, "neurips", 2024)

            remaining = db._session.query(ClusteringCache).all()
            # Global entry should survive (no conference/year match)
            unscoped = [e for e in remaining if e.conference is None and e.year is None]
            assert len(unscoped) == 1, "Global clustering cache entry should be preserved"
        finally:
            db.close()

    def test_export_clustering_cache_to_json(self, tmp_path):
        """Matching clustering cache entries are exported as JSON."""
        from abstracts_explorer.db_models import ClusteringCache

        db = _populate_test_db(tmp_path / "db.db")
        try:
            import json as _json

            db._session.add(
                ClusteringCache(
                    embedding_model="test-model",
                    reduction_method="pca",
                    n_components=2,
                    clustering_method="kmeans",
                    n_clusters=5,
                    conference="neurips",
                    year=2024,
                    results_json=_json.dumps({"points": [{"id": "p1", "cluster": 0}]}),
                )
            )
            db._session.add(
                ClusteringCache(
                    embedding_model="test-model",
                    reduction_method="pca",
                    n_components=2,
                    clustering_method="kmeans",
                    n_clusters=5,
                    conference="iclr",
                    year=2024,
                    results_json=_json.dumps({"points": []}),
                )
            )
            db._session.commit()

            data = db.export_clustering_cache_to_json("neurips", 2024)
            assert len(data["entries"]) == 1
            entry = data["entries"][0]
            assert entry["embedding_model"] == "test-model"
            assert entry["clustering_method"] == "kmeans"
            assert entry["conference"] == "neurips"
            assert entry["year"] == 2024
            # JSON fields should be parsed objects, not strings
            assert entry["results_json"]["points"] == [{"id": "p1", "cluster": 0}]
            # id should not be in the export
            assert "id" not in entry
        finally:
            db.close()

    def test_export_clustering_cache_no_match(self, tmp_path):
        """Export returns empty entries when no matching cache exists."""
        db = _populate_test_db(tmp_path / "db.db")
        try:
            data = db.export_clustering_cache_to_json("neurips", 2024)
            assert data == {"entries": []}
        finally:
            db.close()

    def test_import_clustering_cache_from_json(self, tmp_path):
        """Clustering cache entries are imported from JSON data."""
        from abstracts_explorer.db_models import ClusteringCache

        db = _populate_test_db(tmp_path / "db.db")
        try:
            data = {
                "entries": [
                    {
                        "embedding_model": "test-model",
                        "reduction_method": "tsne",
                        "n_components": 2,
                        "clustering_method": "dbscan",
                        "n_clusters": None,
                        "conference": "neurips",
                        "year": 2024,
                        "results_json": {"points": [{"id": "p1"}]},
                        "created_at": "2025-01-01T00:00:00+00:00",
                    }
                ]
            }
            count = db.import_clustering_cache_from_json(data, "neurips", 2024)
            assert count == 1

            entries = db._session.query(ClusteringCache).all()
            assert len(entries) == 1
            assert entries[0].clustering_method == "dbscan"
            assert entries[0].embedding_model == "test-model"
            assert entries[0].conference == "neurips"
            assert entries[0].year == 2024
        finally:
            db.close()

    def test_import_clustering_cache_strips_nul_bytes(self, tmp_path):
        """NUL bytes in clustering JSON are removed before writing to the DB."""
        from abstracts_explorer.db_models import ClusteringCache

        db = _populate_test_db(tmp_path / "db.db")
        try:
            data = {
                "entries": [
                    {
                        "embedding_model": "model\x00x",
                        "reduction_method": "pca",
                        "n_components": 2,
                        "clustering_method": "kmeans",
                        "n_clusters": 1,
                        "conference": "neurips",
                        "year": 2024,
                        "results_json": {"points": [{"id": "p1", "title": "a\x00b"}]},
                        "created_at": "2025-01-01T00:00:00+00:00",
                    }
                ]
            }
            db.import_clustering_cache_from_json(data, "neurips", 2024)
            entry = db._session.query(ClusteringCache).one()
            assert "\x00" not in entry.embedding_model
            assert "\x00" not in entry.results_json
        finally:
            db.close()

    def test_export_clustering_cache_strips_nul_bytes(self, tmp_path):
        """NUL bytes stored in a legacy clustering row are removed on export."""
        import json as _json

        from abstracts_explorer.db_models import ClusteringCache

        db = _populate_test_db(tmp_path / "db.db")
        try:
            db._session.add(
                ClusteringCache(
                    embedding_model="test-model",
                    reduction_method="pca",
                    n_components=2,
                    clustering_method="kmeans",
                    n_clusters=1,
                    conference="neurips",
                    year=2024,
                    results_json=_json.dumps({"points": [{"id": "p1", "title": "a\x00b"}]}),
                )
            )
            db._session.commit()
            data = db.export_clustering_cache_to_json("neurips", 2024)
            assert data["entries"][0]["results_json"]["points"][0]["title"] == "ab"
        finally:
            db.close()

    def test_import_clustering_cache_overwrites_embedding_model(self, tmp_path):
        """overwrite_embedding_model replaces the model in every imported entry.

        This covers the --ignore-embedding-model-mismatch scenario: the remote
        artifact was built with a different embedding model.  After import the
        cache entries must use the local model name so get_clustering_cache()
        can find them.
        """
        from abstracts_explorer.db_models import ClusteringCache

        db = _populate_test_db(tmp_path / "db.db")
        try:
            data = {
                "entries": [
                    {
                        "embedding_model": "remote-model",
                        "reduction_method": "pca",
                        "n_components": 2,
                        "clustering_method": "kmeans",
                        "n_clusters": 3,
                        "conference": "neurips",
                        "year": 2024,
                        "results_json": {"points": []},
                        "created_at": "2025-01-01T00:00:00+00:00",
                    },
                    {
                        "embedding_model": "remote-model",
                        "reduction_method": "tsne",
                        "n_components": 2,
                        "clustering_method": "kmeans",
                        "n_clusters": 5,
                        "conference": "neurips",
                        "year": 2024,
                        "results_json": {"points": []},
                        "created_at": "2025-01-01T00:00:00+00:00",
                    },
                ]
            }
            count = db.import_clustering_cache_from_json(
                data, "neurips", 2024, overwrite_embedding_model="local-model"
            )
            assert count == 2

            entries = db._session.query(ClusteringCache).all()
            assert len(entries) == 2
            # All entries must carry the LOCAL model name, not the remote one
            for entry in entries:
                assert (
                    entry.embedding_model == "local-model"
                ), f"Expected 'local-model', got '{entry.embedding_model}'"
        finally:
            db.close()

    def test_import_clustering_cache_replaces_existing(self, tmp_path):
        """Import replaces existing matching cache entries."""
        from abstracts_explorer.db_models import ClusteringCache

        db = _populate_test_db(tmp_path / "db.db")
        try:
            # Add existing entry for neurips/2024
            db._session.add(
                ClusteringCache(
                    embedding_model="test-model",
                    reduction_method="pca",
                    n_components=2,
                    clustering_method="kmeans",
                    n_clusters=3,
                    conference="neurips",
                    year=2024,
                    results_json="{}",
                )
            )
            db._session.commit()
            assert db._session.query(ClusteringCache).count() == 1

            # Import new entry for neurips/2024 (should replace)
            data = {
                "entries": [
                    {
                        "embedding_model": "test-model",
                        "reduction_method": "tsne",
                        "n_components": 3,
                        "clustering_method": "kmeans",
                        "n_clusters": 5,
                        "conference": "neurips",
                        "year": 2024,
                        "results_json": {"points": []},
                        "created_at": "2025-06-01T00:00:00+00:00",
                    }
                ]
            }
            count = db.import_clustering_cache_from_json(data, "neurips", 2024)
            assert count == 1

            entries = db._session.query(ClusteringCache).all()
            assert len(entries) == 1
            assert entries[0].n_clusters == 5
            assert entries[0].reduction_method == "tsne"
        finally:
            db.close()

    def test_export_import_clustering_cache_roundtrip(self, tmp_path):
        """Export + import clustering cache roundtrip preserves data."""
        import json as _json

        from abstracts_explorer.db_models import ClusteringCache

        db = _populate_test_db(tmp_path / "db.db")
        try:
            db._session.add(
                ClusteringCache(
                    embedding_model="test-model",
                    reduction_method="pca",
                    n_components=2,
                    clustering_method="kmeans",
                    n_clusters=5,
                    conference="neurips",
                    year=2024,
                    results_json=_json.dumps({"points": [{"id": "p1", "cluster": 0}], "labels": {"0": "topic"}}),
                )
            )
            db._session.commit()

            # Export
            data = db.export_clustering_cache_to_json("neurips", 2024)
            assert len(data["entries"]) == 1

            # Clear existing entries
            db._session.query(ClusteringCache).delete()
            db._session.commit()
            assert db._session.query(ClusteringCache).count() == 0

            # Import
            count = db.import_clustering_cache_from_json(data, "neurips", 2024)
            assert count == 1

            entries = db._session.query(ClusteringCache).all()
            assert len(entries) == 1
            assert entries[0].conference == "neurips"
            assert entries[0].year == 2024
            results = _json.loads(entries[0].results_json)
            assert results["points"] == [{"id": "p1", "cluster": 0}]
            assert results["labels"] == {"0": "topic"}
        finally:
            db.close()

    def test_import_clustering_cache_with_explicit_id_entries(self, tmp_path):
        """Import replaces entries that were previously inserted with explicit IDs.

        This reproduces the scenario where old code inserted clustering cache rows with
        explicit primary-key values (bypassing the auto-increment sequence).  If the
        sequence is not re-synced after the deletes, a subsequent INSERT may try to use
        an ID still occupied by a non-matching row (e.g. for a different conference),
        causing a UniqueViolation on PostgreSQL.  The fix resets the sequence so that
        new inserts always receive a safe, non-conflicting ID.
        """
        from sqlalchemy import text as sa_text

        from abstracts_explorer.db_models import ClusteringCache

        db = _populate_test_db(tmp_path / "db.db")
        try:
            # Use raw SQL to bypass the ORM auto-increment and insert rows with
            # explicit IDs — this simulates entries that were imported by an older
            # version of the code that included explicit PKs.
            for row_id, conf, yr in [
                (1, "TestConf", 2024),
                (2, "TestConf", 2024),
                (3, "OtherConf", 2025),  # different conference — must NOT be deleted
            ]:
                db._session.execute(
                    sa_text(
                        "INSERT INTO clustering_cache "
                        "(id, embedding_model, conference, year, reduction_method, n_components, "
                        "clustering_method, results_json, created_at) "
                        "VALUES (:id, 'model', :conf, :yr, 'pca', 2, 'kmeans', '{}', '2024-01-01')"
                    ),
                    {
                        "id": row_id,
                        "conf": conf,
                        "yr": yr,
                    },
                )
            db._session.commit()
            assert db._session.query(ClusteringCache).count() == 3

            # Import 2 new entries for TestConf/2024 — should replace rows 1 & 2,
            # leave row 3 (OtherConf/2025) untouched, and never raise UniqueViolation.
            data = {
                "entries": [
                    {
                        "embedding_model": "model",
                        "reduction_method": "tsne",
                        "n_components": 2,
                        "clustering_method": "kmeans",
                        "n_clusters": 5,
                        "conference": "TestConf",
                        "year": 2024,
                        "results_json": {"points": []},
                        "created_at": "2025-06-01T00:00:00+00:00",
                    },
                    {
                        "embedding_model": "model",
                        "reduction_method": "umap",
                        "n_components": 2,
                        "clustering_method": "kmeans",
                        "n_clusters": 3,
                        "conference": "TestConf",
                        "year": 2024,
                        "results_json": {"points": []},
                        "created_at": "2025-06-01T00:00:00+00:00",
                    },
                ]
            }
            count = db.import_clustering_cache_from_json(data, "TestConf", 2024)
            assert count == 2

            all_entries = db._session.query(ClusteringCache).all()
            # Row 3 (OtherConf/2025) must still be present; the 2 new rows must exist.
            assert len(all_entries) == 3

            other_entries = [e for e in all_entries if e.conference == "OtherConf"]
            assert len(other_entries) == 1, "OtherConf/2025 entry should not have been deleted"

            test_entries = [e for e in all_entries if e.conference == "TestConf"]
            assert len(test_entries) == 2, "Two new TestConf/2024 entries should exist"
            reduction_methods = {e.reduction_method for e in test_entries}
            assert reduction_methods == {"tsne", "umap"}, "New entries should have updated reduction methods"
        finally:
            db.close()


# ---------------------------------------------------------------------------
# Tests: EmbeddingsManager export/import
# ---------------------------------------------------------------------------


class TestEmbeddingsExportImport:
    """Tests for EmbeddingsManager.export_embeddings and import_embeddings."""

    def test_export_embeddings(self):
        """Embeddings are exported by ID in the v1 format."""
        from abstracts_explorer.embeddings import EmbeddingsManager, hash_text

        mock_collection = MagicMock()
        mock_collection.get.return_value = {
            "ids": ["id1", "id2"],
            "documents": [hash_text("doc1"), hash_text("doc2")],
            "embeddings": [[0.1, 0.2], [0.3, 0.4]],
        }

        em = EmbeddingsManager.__new__(EmbeddingsManager)
        em._collection = mock_collection

        result = em.export_embeddings(["id1", "id2"])

        assert result["format_version"] == 1
        assert result["ids"] == ["id1", "id2"]
        assert result["embeddings"] == [[0.1, 0.2], [0.3, 0.4]]
        assert "metadatas" not in result
        assert mock_collection.get.call_args.kwargs["ids"] == ["id1", "id2"]

    def test_export_embeddings_converts_ndarray(self):
        """Numpy ndarrays in embeddings are converted to plain lists."""
        import json

        import numpy as np

        from abstracts_explorer.embeddings import EmbeddingsManager, hash_text

        mock_collection = MagicMock()
        mock_collection.get.return_value = {
            "ids": ["id1"],
            "documents": [hash_text("doc1")],
            "embeddings": [np.array([0.1, 0.2, 0.3])],
        }

        em = EmbeddingsManager.__new__(EmbeddingsManager)
        em._collection = mock_collection

        result = em.export_embeddings(["id1"])

        assert json.dumps(result)
        assert result["embeddings"] == [[0.1, 0.2, 0.3]]

    def test_import_embeddings(self):
        """Embeddings are imported and replace IDs are deleted first."""
        from abstracts_explorer.embeddings import EmbeddingsManager, hash_text

        mock_collection = MagicMock()

        em = EmbeddingsManager.__new__(EmbeddingsManager)
        em._collection = mock_collection

        data = {
            "format_version": 1,
            "ids": ["id1", "id2"],
            "documents": [hash_text("doc1"), hash_text("doc2")],
            "embeddings": [[0.1, 0.2], [0.3, 0.4]],
        }

        count = em.import_embeddings(data, replace_ids=["old1"])
        assert count == 2

        mock_collection.delete.assert_called_once_with(ids=["old1"])
        mock_collection.upsert.assert_called_once()

    def test_import_embeddings_empty(self):
        """Empty import returns 0."""
        from abstracts_explorer.embeddings import EmbeddingsManager

        mock_collection = MagicMock()

        em = EmbeddingsManager.__new__(EmbeddingsManager)
        em._collection = mock_collection

        data = {"format_version": 1, "ids": [], "documents": [], "embeddings": []}
        count = em.import_embeddings(data)
        assert count == 0


# ---------------------------------------------------------------------------
# Tests: Upload/Download orchestration
# ---------------------------------------------------------------------------


class TestUploadDownload:
    """Tests for high-level upload/download orchestration."""

    def test_upload_validates_papers(self, tmp_path):
        """Upload fails when no papers exist for conference+year."""
        _populate_test_db(tmp_path / "test.db")

        with patch("oras.client.OrasClient"):
            client = RegistryClient("ghcr.io/thawn/abstracts-data", token="token")

        with patch.object(RegistryClient, "_get_embedding_model_database", return_value="test-model"):
            with pytest.raises(RegistryError, match="No papers found"):
                client.upload(conference="icml", year=2024)

    def test_upload_validates_embeddings(self, tmp_path):
        """Upload fails when no embeddings exist for conference+year."""
        _populate_test_db(tmp_path / "test.db")

        with patch("oras.client.OrasClient"):
            client = RegistryClient("ghcr.io/thawn/abstracts-data", token="token")

        mock_em = MagicMock()
        mock_em.export_embeddings.return_value = {"ids": [], "documents": [], "metadatas": [], "embeddings": []}

        with (
            patch("abstracts_explorer.embeddings.EmbeddingsManager", return_value=mock_em),
            patch.object(RegistryClient, "_get_embedding_model_database", return_value="test-model"),
        ):
            with pytest.raises(RegistryError, match="No embeddings found"):
                client.upload(conference="neurips", year=2024)

    def test_upload_success(self, tmp_path):
        """Upload succeeds with valid data."""
        _populate_test_db_with_cache(tmp_path / "test.db")

        with patch("oras.client.OrasClient") as MockOras:
            mock_oras = MockOras.return_value
            mock_oras.push.return_value = Mock(status_code=201)
            client = RegistryClient("ghcr.io/thawn/abstracts-data", token="token")

        mock_em = MagicMock()
        mock_em.export_embeddings.return_value = {
            "ids": ["id1"],
            "documents": ["doc1"],
            "metadatas": [{"conference": "neurips", "year": "2024"}],
            "embeddings": [[0.1, 0.2]],
        }

        with (
            patch("abstracts_explorer.embeddings.EmbeddingsManager", return_value=mock_em),
            patch.object(RegistryClient, "_get_embedding_model_database", return_value="test-model"),
        ):
            summary = client.upload(conference="neurips", year=2024)

        assert summary["paper_count"] == 1
        assert summary["embedding_count"] == 1
        assert summary["tag"] == f"neurips-2024_test-model_{_VER}"
        assert summary["years"] == [2024]
        mock_oras.push.assert_called_once()

    def test_upload_validates_clustering_cache(self, tmp_path):
        """Upload fails when no clustering cache exists for conference+year."""
        set_test_db(tmp_path / "test.db")
        db = DatabaseManager()
        db.create_tables()
        db.add_papers(_make_sample_papers())  # papers only, no clustering cache
        db.close()

        with patch("oras.client.OrasClient"):
            client = RegistryClient("ghcr.io/thawn/abstracts-data", token="token")

        mock_em = MagicMock()
        mock_em.export_embeddings.return_value = {
            "ids": ["id1"],
            "documents": ["doc1"],
            "metadatas": [{}],
            "embeddings": [[0.1]],
        }

        with (
            patch("abstracts_explorer.embeddings.EmbeddingsManager", return_value=mock_em),
            patch.object(RegistryClient, "_get_embedding_model_database", return_value="test-model"),
        ):
            with pytest.raises(RegistryError, match="No clustering cache found"):
                client.upload(conference="neurips", year=2024)

    def test_upload_includes_clustering_cache(self, tmp_path):
        """Upload pushes clustering cache files alongside paper DB and embeddings."""
        db = _populate_test_db_with_cache(tmp_path / "test.db")
        db.close()

        with patch("oras.client.OrasClient") as MockOras:
            mock_oras = MockOras.return_value
            mock_oras.push.return_value = Mock(status_code=201)
            client = RegistryClient("ghcr.io/thawn/abstracts-data", token="token")

        mock_em = MagicMock()
        mock_em.export_embeddings.return_value = {
            "ids": ["id1"],
            "documents": ["doc1"],
            "metadatas": [{}],
            "embeddings": [[0.1, 0.2]],
        }

        set_test_db(tmp_path / "test.db")
        with (
            patch("abstracts_explorer.embeddings.EmbeddingsManager", return_value=mock_em),
            patch.object(RegistryClient, "_get_embedding_model_database", return_value="test-model"),
        ):
            summary = client.upload(conference="neurips", year=2024)

        assert summary["clustering_cache_count"] == 1

        # Verify push was called with 3 files (papers, embeddings, clustering)
        push_kwargs = mock_oras.push.call_args[1]
        pushed_files = push_kwargs.get("files", [])
        assert len(pushed_files) == 3
        assert any("clustering-2024.json" in f for f in pushed_files)

    def test_upload_custom_tag(self, tmp_path):
        """Upload uses custom tag when provided."""
        _populate_test_db_with_cache(tmp_path / "test.db")

        with patch("oras.client.OrasClient") as MockOras:
            mock_oras = MockOras.return_value
            mock_oras.push.return_value = Mock(status_code=201)
            client = RegistryClient("ghcr.io/thawn/abstracts-data", token="token")

        mock_em = MagicMock()
        mock_em.export_embeddings.return_value = {
            "ids": ["id1"],
            "documents": ["doc1"],
            "metadatas": [{}],
            "embeddings": [[0.1]],
        }

        with (
            patch("abstracts_explorer.embeddings.EmbeddingsManager", return_value=mock_em),
            patch.object(RegistryClient, "_get_embedding_model_database", return_value="test-model"),
        ):
            summary = client.upload(conference="neurips", year=2024, tag="custom-tag")

        assert summary["tag"] == "custom-tag"
        call_kwargs = mock_oras.push.call_args[1]
        assert "custom-tag" in call_kwargs["target"]

    def test_upload_progress_callback(self, tmp_path):
        """Progress callback is invoked during upload."""
        _populate_test_db_with_cache(tmp_path / "test.db")

        with patch("oras.client.OrasClient") as MockOras:
            mock_oras = MockOras.return_value
            mock_oras.push.return_value = Mock(status_code=201)
            client = RegistryClient("ghcr.io/thawn/abstracts-data", token="token")

        mock_em = MagicMock()
        mock_em.export_embeddings.return_value = {
            "ids": ["id1"],
            "documents": ["d"],
            "metadatas": [{}],
            "embeddings": [[0.1]],
        }

        messages = []
        with (
            patch("abstracts_explorer.embeddings.EmbeddingsManager", return_value=mock_em),
            patch.object(RegistryClient, "_get_embedding_model_database", return_value="test-model"),
        ):
            client.upload(
                conference="neurips",
                year=2024,
                progress_callback=messages.append,
            )

        assert len(messages) > 0
        assert any("Exporting" in m for m in messages)

    def test_upload_conference_only(self, tmp_path):
        """Upload without year uploads each year individually plus an all-years tag."""
        _populate_test_db_with_cache(tmp_path / "test.db")

        with patch("oras.client.OrasClient") as MockOras:
            mock_oras = MockOras.return_value
            mock_oras.push.return_value = Mock(status_code=201)
            client = RegistryClient("ghcr.io/thawn/abstracts-data", token="token")

        mock_em = MagicMock()
        mock_em.export_embeddings.return_value = {
            "ids": ["id1"],
            "documents": ["doc1"],
            "metadatas": [{}],
            "embeddings": [[0.1]],
        }

        with (
            patch("abstracts_explorer.embeddings.EmbeddingsManager", return_value=mock_em),
            patch.object(RegistryClient, "_get_embedding_model_database", return_value="test-model"),
        ):
            summary = client.upload(conference="neurips")

        assert summary["tag"] == f"neurips_test-model_{_VER}"
        assert sorted(summary["years"]) == [2024, 2025]
        # push is called once per year (individual tags) + once for the all-years tag
        assert mock_oras.push.call_count == 3
        pushed_targets = [call[1]["target"] for call in mock_oras.push.call_args_list]
        assert f"ghcr.io/thawn/abstracts-data:neurips-2024_test-model_{_VER}" in pushed_targets
        assert f"ghcr.io/thawn/abstracts-data:neurips-2025_test-model_{_VER}" in pushed_targets
        assert f"ghcr.io/thawn/abstracts-data:neurips_test-model_{_VER}" in pushed_targets
        assert "year_tags" in summary
        assert sorted(summary["year_tags"]) == [f"neurips-2024_test-model_{_VER}", f"neurips-2025_test-model_{_VER}"]

    def test_upload_conference_only_no_data(self, tmp_path):
        """Upload without year fails when no data exists."""
        _populate_test_db(tmp_path / "test.db")

        with patch("oras.client.OrasClient"):
            client = RegistryClient("ghcr.io/thawn/abstracts-data", token="token")

        with patch.object(RegistryClient, "_get_embedding_model_database", return_value="test-model"):
            with pytest.raises(RegistryError, match="No data found"):
                client.upload(conference="icml")

    def test_upload_conference_name_exact_match_required(self, tmp_path):
        """Upload uses the conference name exactly as passed; resolution is the caller's responsibility."""
        import json as _json

        from abstracts_explorer.db_models import ClusteringCache

        # Populate DB with mixed-case conference name "NeurIPS"
        set_test_db(tmp_path / "test.db")
        db = DatabaseManager()
        db.create_tables()
        db.add_papers(
            [
                LightweightPaper(
                    title="Paper One",
                    authors=["Author A"],
                    abstract="Abstract",
                    session="Session 1",
                    poster_position="A1",
                    year=2024,
                    conference="NeurIPS",
                )
            ]
        )
        db._session.add(
            ClusteringCache(
                embedding_model="test-model",
                reduction_method="pca",
                n_components=2,
                clustering_method="kmeans",
                n_clusters=2,
                conference="NeurIPS",
                year=2024,
                results_json=_json.dumps({"points": []}),
            )
        )
        db._session.commit()
        db.close()

        with patch("oras.client.OrasClient") as MockOras:
            mock_oras = MockOras.return_value
            mock_oras.push.return_value = Mock(status_code=201)
            client = RegistryClient("ghcr.io/thawn/abstracts-data", token="token")

        mock_em = MagicMock()
        mock_em.export_embeddings.return_value = {
            "ids": ["id1"],
            "documents": ["doc1"],
            "metadatas": [{}],
            "embeddings": [[0.1]],
        }

        with (
            patch("abstracts_explorer.embeddings.EmbeddingsManager", return_value=mock_em),
            patch.object(RegistryClient, "_get_embedding_model_database", return_value="test-model"),
        ):
            # CLI resolves "neurips" → "NeurIPS" before calling upload; pass exact name here
            summary = client.upload(conference="NeurIPS")

        assert summary["paper_count"] == 1
        assert "neurips" in summary["tag"]

    def test_upload_no_embedding_model(self, tmp_path):
        """Upload fails when no embedding model is available."""
        _populate_test_db(tmp_path / "test.db")

        with patch("oras.client.OrasClient"):
            client = RegistryClient("ghcr.io/thawn/abstracts-data", token="token")

        with patch.object(RegistryClient, "_get_embedding_model_database", return_value=None):
            with pytest.raises(RegistryError, match="No embedding model found"):
                client.upload(conference="neurips", year=2024)

    def test_download_conference_only(self, tmp_path):
        """Download without year imports all years in artifact."""
        set_test_db(tmp_path / "target.db")

        # Create fake multi-year pulled files
        source_db_path = tmp_path / "source.db"
        source_db = _populate_test_db(source_db_path)
        papers_2024 = tmp_path / "papers-2024.db"
        source_db.export_papers_to_sqlite(papers_2024, "neurips", 2024)
        papers_2025 = tmp_path / "papers-2025.db"
        source_db.export_papers_to_sqlite(papers_2025, "neurips", 2025)
        source_db.close()

        embeddings_2024 = tmp_path / "embeddings-2024.json"
        embeddings_2024.write_text(
            json.dumps({"ids": ["a"], "documents": ["d"], "metadatas": [{}], "embeddings": [[0.1]]})
        )
        embeddings_2025 = tmp_path / "embeddings-2025.json"
        embeddings_2025.write_text(
            json.dumps({"ids": ["b"], "documents": ["d"], "metadatas": [{}], "embeddings": [[0.2]]})
        )
        clustering_2024 = _make_clustering_cache_file(tmp_path / "clustering-2024.json")
        clustering_2025 = _make_clustering_cache_file(tmp_path / "clustering-2025.json")

        with patch("oras.client.OrasClient") as MockOras:
            mock_oras = MockOras.return_value
            mock_oras.pull.return_value = [
                str(papers_2024),
                str(embeddings_2024),
                str(clustering_2024),
                str(papers_2025),
                str(embeddings_2025),
                str(clustering_2025),
            ]
            client = RegistryClient("ghcr.io/thawn/abstracts-data", token="token")

        mock_em = MagicMock()
        mock_em.import_embeddings.return_value = 1

        set_test_db(tmp_path / "target.db")

        with patch("abstracts_explorer.embeddings.EmbeddingsManager", return_value=mock_em):
            summary = client.download(conference="neurips", embedding_model="test-model")

        assert sorted(summary["years"]) == [2024, 2025]
        assert summary["paper_count"] == 2  # 1 per year
        assert mock_em.import_embeddings.call_count == 2

    def test_download_success(self, tmp_path):
        """Download imports paper database and embeddings."""
        set_test_db(tmp_path / "target.db")

        # Create a fake paper db to be pulled
        source_db_path = tmp_path / "source.db"
        source_db = _populate_test_db(source_db_path)
        export_path = tmp_path / "papers-2024.db"
        source_db.export_papers_to_sqlite(export_path, "neurips", 2024)
        source_db.close()

        # Create fake embeddings file
        embeddings_data = {
            "ids": ["id1"],
            "documents": ["doc1"],
            "metadatas": [{"conference": "neurips", "year": "2024"}],
            "embeddings": [[0.1, 0.2]],
        }
        embeddings_path = tmp_path / "embeddings-2024.json"
        embeddings_path.write_text(json.dumps(embeddings_data))
        clustering_path = _make_clustering_cache_file(tmp_path / "clustering-2024.json")

        with patch("oras.client.OrasClient") as MockOras:
            mock_oras = MockOras.return_value
            mock_oras.pull.return_value = [str(export_path), str(embeddings_path), str(clustering_path)]
            client = RegistryClient("ghcr.io/thawn/abstracts-data", token="token")

        mock_em = MagicMock()
        mock_em.import_embeddings.return_value = 1

        # Reset target DB
        set_test_db(tmp_path / "target.db")

        with patch("abstracts_explorer.embeddings.EmbeddingsManager", return_value=mock_em):
            summary = client.download(conference="neurips", year=2024, embedding_model="test-model")

        assert summary["paper_count"] == 1
        assert summary["embedding_count"] == 1
        assert 2024 in summary["years"]
        mock_em.import_embeddings.assert_called_once()

    def test_download_with_clustering_cache(self, tmp_path):
        """Download imports clustering cache from separate JSON layer."""
        set_test_db(tmp_path / "target.db")

        # Create a fake paper db
        source_db_path = tmp_path / "source.db"
        source_db = _populate_test_db(source_db_path)
        export_path = tmp_path / "papers-2024.db"
        source_db.export_papers_to_sqlite(export_path, "neurips", 2024)
        source_db.close()

        # Create fake embeddings file
        embeddings_path = tmp_path / "embeddings-2024.json"
        embeddings_path.write_text(
            json.dumps({"ids": ["id1"], "documents": ["doc1"], "metadatas": [{}], "embeddings": [[0.1]]})
        )

        # Create fake clustering cache file
        cache_data = {
            "entries": [
                {
                    "embedding_model": "test-model",
                    "reduction_method": "pca",
                    "n_components": 2,
                    "clustering_method": "kmeans",
                    "n_clusters": 5,
                    "conference": "neurips",
                    "year": 2024,
                    "results_json": {"points": [{"id": "p1", "cluster": 0}]},
                    "created_at": "2025-01-01T00:00:00+00:00",
                }
            ]
        }
        clustering_path = tmp_path / "clustering-2024.json"
        clustering_path.write_text(json.dumps(cache_data))

        with patch("oras.client.OrasClient") as MockOras:
            mock_oras = MockOras.return_value
            mock_oras.pull.return_value = [str(export_path), str(embeddings_path), str(clustering_path)]
            client = RegistryClient("ghcr.io/thawn/abstracts-data", token="token")

        mock_em = MagicMock()
        mock_em.import_embeddings.return_value = 1

        set_test_db(tmp_path / "target.db")

        with patch("abstracts_explorer.embeddings.EmbeddingsManager", return_value=mock_em):
            summary = client.download(conference="neurips", year=2024, embedding_model="test-model")

        assert summary["paper_count"] == 1
        assert summary["embedding_count"] == 1
        assert summary["clustering_cache_count"] == 1

        # Verify the clustering cache was imported into the database
        from abstracts_explorer.db_models import ClusteringCache

        set_test_db(tmp_path / "target.db")
        db = DatabaseManager()
        db.create_tables()
        try:
            entries = db._session.query(ClusteringCache).all()
            assert len(entries) == 1
            assert entries[0].clustering_method == "kmeans"
        finally:
            db.close()

    def test_download_without_clustering_cache_raises_error(self, tmp_path):
        """Download without clustering cache layer raises RegistryError."""
        set_test_db(tmp_path / "target.db")

        source_db_path = tmp_path / "source.db"
        source_db = _populate_test_db(source_db_path)
        export_path = tmp_path / "papers-2024.db"
        source_db.export_papers_to_sqlite(export_path, "neurips", 2024)
        source_db.close()

        embeddings_path = tmp_path / "embeddings-2024.json"
        embeddings_path.write_text(
            json.dumps({"ids": ["id1"], "documents": ["doc1"], "metadatas": [{}], "embeddings": [[0.1]]})
        )

        # No clustering-2024.json — should raise an error
        with patch("oras.client.OrasClient") as MockOras:
            mock_oras = MockOras.return_value
            mock_oras.pull.return_value = [str(export_path), str(embeddings_path)]
            client = RegistryClient("ghcr.io/thawn/abstracts-data", token="token")

        set_test_db(tmp_path / "target.db")

        with pytest.raises(RegistryError, match="Incomplete data.*missing.*clustering cache"):
            client.download(conference="neurips", year=2024, embedding_model="test-model")

    def test_download_incomplete_data_raises_error(self, tmp_path):
        """Download raises RegistryError when artifact has paper DB but no embeddings."""
        set_test_db(tmp_path / "target.db")

        # Create only paper DB, no embeddings file
        source_db_path = tmp_path / "source.db"
        source_db = _populate_test_db(source_db_path)
        papers_2024 = tmp_path / "papers-2024.db"
        source_db.export_papers_to_sqlite(papers_2024, "neurips", 2024)
        source_db.close()

        with patch("oras.client.OrasClient") as MockOras:
            mock_oras = MockOras.return_value
            mock_oras.pull.return_value = [str(papers_2024)]
            client = RegistryClient("ghcr.io/thawn/abstracts-data", token="token")

        set_test_db(tmp_path / "target.db")

        with pytest.raises(RegistryError, match="Incomplete data.*missing.*embeddings"):
            client.download(conference="neurips", year=2024, embedding_model="test-model")

    def test_import_year_missing_paper_db(self, tmp_path):
        """_import_year raises RegistryError when paper DB file is missing."""
        set_test_db(tmp_path / "target.db")

        with patch("oras.client.OrasClient"):
            client = RegistryClient("ghcr.io/thawn/abstracts-data", token="token")

        embeddings_path = tmp_path / "embeddings-2024.json"
        embeddings_path.write_text(json.dumps({"ids": [], "documents": [], "metadatas": [], "embeddings": []}))
        cache_path = _make_clustering_cache_file(tmp_path / "clustering-2024.json")

        with pytest.raises(RegistryError, match="Incomplete data.*missing.*paper DB"):
            client._import_year(
                "neurips",
                2024,
                tmp_path / "papers-2024.db",
                embeddings_path,
                lambda m: None,
                clustering_cache_file=cache_path,
            )

    def test_import_year_missing_embeddings(self, tmp_path):
        """_import_year raises RegistryError when embeddings file is missing."""
        set_test_db(tmp_path / "target.db")

        source_db = _populate_test_db(tmp_path / "source.db")
        papers_2024 = tmp_path / "papers-2024.db"
        source_db.export_papers_to_sqlite(papers_2024, "neurips", 2024)
        source_db.close()

        with patch("oras.client.OrasClient"):
            client = RegistryClient("ghcr.io/thawn/abstracts-data", token="token")

        cache_path = _make_clustering_cache_file(tmp_path / "clustering-2024.json")

        with pytest.raises(RegistryError, match="Incomplete data.*missing.*embeddings"):
            client._import_year(
                "neurips",
                2024,
                papers_2024,
                tmp_path / "embeddings-2024.json",
                lambda m: None,
                clustering_cache_file=cache_path,
            )

    def test_import_year_rollback_on_embedding_failure(self, tmp_path):
        """Paper DB import is rolled back when embedding import fails."""
        set_test_db(tmp_path / "target.db")

        # Set up a fresh target database
        db = DatabaseManager()
        db.create_tables()
        db.close()

        # Create a valid paper DB export
        source_db = _populate_test_db(tmp_path / "source.db")
        papers_2024 = tmp_path / "papers-2024.db"
        source_db.export_papers_to_sqlite(papers_2024, "neurips", 2024)
        source_db.close()

        # Create embeddings file with valid JSON but make import fail
        embeddings_path = tmp_path / "embeddings-2024.json"
        embeddings_path.write_text(
            json.dumps(
                {
                    "ids": ["id1"],
                    "documents": ["doc1"],
                    "metadatas": [{"conference": "neurips", "year": "2024"}],
                    "embeddings": [[0.1]],
                }
            )
        )

        set_test_db(tmp_path / "target.db")

        with patch("oras.client.OrasClient"):
            client = RegistryClient("ghcr.io/thawn/abstracts-data", token="token")

        # Make EmbeddingsManager.import_embeddings raise an error
        with patch("abstracts_explorer.embeddings.EmbeddingsManager") as MockEM:
            MockEM.return_value.import_embeddings.side_effect = Exception("ChromaDB failure")
            cache_path = _make_clustering_cache_file(tmp_path / "clustering-2024.json")

            with pytest.raises(RegistryError, match="Embedding import failed.*rolled back"):
                client._import_year(
                    "neurips",
                    2024,
                    papers_2024,
                    embeddings_path,
                    lambda m: None,
                    clustering_cache_file=cache_path,
                )

        # Verify that paper DB was rolled back (no neurips/2024 papers in target)
        from abstracts_explorer.db_models import Paper

        set_test_db(tmp_path / "target.db")
        db = DatabaseManager()
        db.create_tables()
        try:
            from sqlalchemy import and_, select

            stmt = select(Paper).where(and_(Paper.conference == "neurips", Paper.year == 2024))
            papers = db._session.execute(stmt).scalars().all()
            assert len(papers) == 0, "Papers should be rolled back after embedding import failure"
        finally:
            db.close()

    def test_upload_includes_embedding_model(self, tmp_path):
        """Upload manifest includes the embedding model annotation."""
        _populate_test_db_with_cache(tmp_path / "test.db")

        with patch("oras.client.OrasClient") as MockOras:
            mock_oras = MockOras.return_value
            mock_oras.push.return_value = Mock(status_code=201)
            client = RegistryClient("ghcr.io/thawn/abstracts-data", token="token")

        mock_em = MagicMock()
        mock_em.export_embeddings.return_value = {
            "ids": ["id1"],
            "documents": ["doc1"],
            "metadatas": [{"conference": "neurips", "year": "2024"}],
            "embeddings": [[0.1, 0.2]],
        }

        # Mock the embedding model lookup
        with (
            patch("abstracts_explorer.embeddings.EmbeddingsManager", return_value=mock_em),
            patch.object(RegistryClient, "_get_embedding_model_database", return_value="text-embedding-ada-002"),
        ):
            summary = client.upload(conference="neurips", year=2024)

        assert summary["tag"] == f"neurips-2024_text-embedding-ada-002_{_VER}"
        # Verify embedding model is in the manifest annotations
        push_kwargs = mock_oras.push.call_args[1]
        annotations = push_kwargs.get("manifest_annotations", {})
        assert annotations.get("com.abstracts-explorer.embedding-model") == "text-embedding-ada-002"
        # disable_path_validation must be True so temp-dir blobs are accepted
        assert push_kwargs.get("disable_path_validation") is True

    def test_upload_all_conferences(self, tmp_path):
        """upload_all uploads data for all conferences."""
        _populate_test_db_with_cache(tmp_path / "test.db")

        with patch("oras.client.OrasClient") as MockOras:
            mock_oras = MockOras.return_value
            mock_oras.push.return_value = Mock(status_code=201)
            client = RegistryClient("ghcr.io/thawn/abstracts-data", token="token")

        mock_em = MagicMock()
        mock_em.export_embeddings.return_value = {
            "ids": ["id1"],
            "documents": ["doc1"],
            "metadatas": [{}],
            "embeddings": [[0.1]],
        }

        with (
            patch("abstracts_explorer.embeddings.EmbeddingsManager", return_value=mock_em),
            patch.object(RegistryClient, "_get_embedding_model_database", return_value="test-model"),
        ):
            summaries = client.upload_all(progress_callback=lambda m: None)

        # We have neurips and iclr in our test data
        conferences = sorted(s["conference"] for s in summaries)
        assert "iclr" in conferences
        assert "neurips" in conferences

    def test_upload_all_no_conferences(self, tmp_path):
        """upload_all raises RegistryError when no conferences exist."""
        set_test_db(tmp_path / "empty.db")
        db = DatabaseManager()
        db.create_tables()
        db.close()

        with patch("oras.client.OrasClient"):
            client = RegistryClient("ghcr.io/thawn/abstracts-data", token="token")

        with pytest.raises(RegistryError, match="No conference data found"):
            client.upload_all()

    def test_download_all_conferences(self, tmp_path):
        """download_all downloads conference-level tags from registry."""
        set_test_db(tmp_path / "target.db")

        # Create fake pulled files for each download
        source_db = _populate_test_db(tmp_path / "source.db")

        # For iclr tag (alphabetically first)
        papers_i = tmp_path / "pull_i" / "papers-2024.db"
        papers_i.parent.mkdir()
        source_db.export_papers_to_sqlite(papers_i, "iclr", 2024)
        emb_i = tmp_path / "pull_i" / "embeddings-2024.json"
        emb_i.write_text(json.dumps({"ids": ["b"], "documents": ["d"], "metadatas": [{}], "embeddings": [[0.2]]}))
        cache_i = _make_clustering_cache_file(tmp_path / "pull_i" / "clustering-2024.json")

        # For neurips tag
        papers_n = tmp_path / "pull_n" / "papers-2024.db"
        papers_n.parent.mkdir()
        source_db.export_papers_to_sqlite(papers_n, "neurips", 2024)
        emb_n = tmp_path / "pull_n" / "embeddings-2024.json"
        emb_n.write_text(json.dumps({"ids": ["a"], "documents": ["d"], "metadatas": [{}], "embeddings": [[0.1]]}))
        cache_n = _make_clustering_cache_file(tmp_path / "pull_n" / "clustering-2024.json")
        source_db.close()

        mock_em = MagicMock()
        mock_em.import_embeddings.return_value = 1

        set_test_db(tmp_path / "target.db")

        with patch("oras.client.OrasClient") as MockOras:
            mock_oras = MockOras.return_value
            mock_oras.get_tags.return_value = [
                "neurips_text-embedding-ada-002",
                "iclr_text-embedding-ada-002",
            ]
            # get_manifest returns annotations for each tag
            mock_oras.get_manifest.side_effect = [
                {
                    "annotations": {
                        "com.abstracts-explorer.conference": "iclr",
                        "com.abstracts-explorer.years": "2024",
                    }
                },
                {
                    "annotations": {
                        "com.abstracts-explorer.conference": "neurips",
                        "com.abstracts-explorer.years": "2024",
                    }
                },
            ]
            # Side effect returns files in order of download (sorted tags: iclr..., neurips...)
            mock_oras.pull.side_effect = [
                [str(papers_i), str(emb_i), str(cache_i)],  # first call: iclr
                [str(papers_n), str(emb_n), str(cache_n)],  # second call: neurips
            ]
            client = RegistryClient("ghcr.io/thawn/abstracts-data", token="token")

            with patch("abstracts_explorer.embeddings.EmbeddingsManager", return_value=mock_em):
                summaries = client.download_all(progress_callback=lambda m: None)

        assert len(summaries) == 2
        assert mock_em.import_embeddings.call_count == 2

    def test_download_all_skips_year_specific_tags(self, tmp_path):
        """download_all skips year-specific tags and only downloads conference-level tags."""
        set_test_db(tmp_path / "target.db")

        with patch("oras.client.OrasClient") as MockOras:
            mock_oras = MockOras.return_value
            # Mix of year-specific and conference-level tags
            mock_oras.get_tags.return_value = [
                "neurips-2024_model-a_0.4.1",
                "neurips-2025_model-a_0.4.1",
                "neurips_model-a_0.4.1",
                "iclr-2024_model-a_0.4.1",
                "iclr_model-a_0.4.1",
            ]
            client = RegistryClient("ghcr.io/thawn/abstracts-data", token="token")

        summary = {"conference": "neurips", "paper_count": 0, "embedding_count": 0, "years": []}
        with patch.object(client, "get_artifact_info", return_value={"annotations": {}}):
            with patch.object(client, "download", return_value=summary) as mock_dl:
                client.download_all()

        # Only 2 conference-level tags should be downloaded, not the 3 year-specific ones
        assert mock_dl.call_count == 2
        downloaded_tags = [call.kwargs["tag"] for call in mock_dl.call_args_list]
        assert "neurips_model-a_0.4.1" in downloaded_tags
        assert "iclr_model-a_0.4.1" in downloaded_tags
        assert "neurips-2024_model-a_0.4.1" not in downloaded_tags
        assert "neurips-2025_model-a_0.4.1" not in downloaded_tags
        assert "iclr-2024_model-a_0.4.1" not in downloaded_tags

    def test_download_all_only_year_tags_raises(self, tmp_path):
        """download_all raises RegistryError when only year-specific tags exist."""
        with patch("oras.client.OrasClient") as MockOras:
            mock_oras = MockOras.return_value
            mock_oras.get_tags.return_value = [
                "neurips-2024_model-a_0.4.1",
                "iclr-2024_model-a_0.4.1",
            ]
            client = RegistryClient("ghcr.io/thawn/abstracts-data", token="token")

        with pytest.raises(RegistryError, match="No conference-level tags"):
            client.download_all()

    def test_download_all_no_tags(self, tmp_path):
        """download_all raises RegistryError when no tags exist."""
        with patch("oras.client.OrasClient") as MockOras:
            mock_oras = MockOras.return_value
            mock_oras.get_tags.return_value = []
            client = RegistryClient("ghcr.io/thawn/abstracts-data", token="token")

        with pytest.raises(RegistryError, match="No tags found"):
            client.download_all()

    def test_download_all_forwards_ignore_mismatch_flag(self, tmp_path):
        """download_all forwards ignore_embedding_model_mismatch to each download() call."""
        set_test_db(tmp_path / "target.db")

        with patch("oras.client.OrasClient") as MockOras:
            mock_oras = MockOras.return_value
            mock_oras.get_tags.return_value = [
                "neurips_model-a",
                "iclr_model-a",
            ]
            client = RegistryClient("ghcr.io/thawn/abstracts-data", token="token")

        summary = {"conference": "neurips", "paper_count": 0, "embedding_count": 0}
        with patch.object(client, "get_artifact_info", return_value={"annotations": {}}):
            with patch.object(client, "download", return_value=summary) as mock_dl:
                client.download_all(ignore_embedding_model_mismatch=True)

        assert mock_dl.call_count == 2
        for call in mock_dl.call_args_list:
            assert call.kwargs["ignore_embedding_model_mismatch"] is True

    def test_download_all_default_ignore_mismatch_false(self, tmp_path):
        """download_all passes ignore_embedding_model_mismatch=False by default."""
        set_test_db(tmp_path / "target.db")

        with patch("oras.client.OrasClient") as MockOras:
            mock_oras = MockOras.return_value
            mock_oras.get_tags.return_value = ["neurips_model-a"]
            client = RegistryClient("ghcr.io/thawn/abstracts-data", token="token")

        summary = {"conference": "neurips", "paper_count": 0, "embedding_count": 0}
        with patch.object(client, "get_artifact_info", return_value={"annotations": {}}):
            with patch.object(client, "download", return_value=summary) as mock_dl:
                client.download_all()

        mock_dl.assert_called_once()
        assert mock_dl.call_args.kwargs["ignore_embedding_model_mismatch"] is False

    def test_cli_upload_all_conferences(self, tmp_path, capsys, monkeypatch):
        """CLI upload with --conference all invokes upload_all."""
        from abstracts_explorer.cli import registry_upload_command

        args = argparse.Namespace(
            repository="ghcr.io/thawn/abstracts-data",
            token="test-token",
            conference="all",
            year=None,
            tag=None,
        )

        with patch("abstracts_explorer.oci_registry.RegistryClient") as MockClient:
            mock_instance = MockClient.return_value
            mock_instance.upload_all.return_value = [
                {"conference": "neurips", "tag": "neurips", "paper_count": 3, "embedding_count": 3, "years": [2024]},
                {"conference": "iclr", "tag": "iclr", "paper_count": 2, "embedding_count": 2, "years": [2025]},
            ]
            result = registry_upload_command(args)

        assert result == 0
        captured = capsys.readouterr()
        assert "Upload complete" in captured.out
        assert "2 conference(s)" in captured.out

    def test_cli_download_all_conferences(self, tmp_path, capsys, monkeypatch):
        """CLI download with --conference all invokes download_all."""
        from abstracts_explorer.cli import registry_download_command

        args = argparse.Namespace(
            repository="ghcr.io/thawn/abstracts-data",
            token="test-token",
            conference="all",
            year=None,
            tag=None,
            yes=True,
        )

        with patch("abstracts_explorer.oci_registry.RegistryClient") as MockClient:
            mock_instance = MockClient.return_value
            mock_instance.download_all.return_value = [
                {"conference": "neurips", "paper_count": 3, "embedding_count": 3},
                {"conference": "iclr", "paper_count": 2, "embedding_count": 2},
            ]
            result = registry_download_command(args)

        assert result == 0
        captured = capsys.readouterr()
        assert "Download complete" in captured.out
        assert "2 artifact(s)" in captured.out

    def test_cli_download_all_embedding_model_mismatch(self, capsys):
        """CLI download --conference all returns 1 and prints guidance on EmbeddingModelMismatchError."""
        from abstracts_explorer.cli import registry_download_command

        args = argparse.Namespace(
            repository="ghcr.io/thawn/abstracts-data",
            token="test-token",
            conference="all",
            year=None,
            tag=None,
            yes=True,
            embedding_model="local-model",
            ignore_embedding_model_mismatch=False,
        )

        mismatch = EmbeddingModelMismatchError("local-model", "remote-model")
        with patch("abstracts_explorer.oci_registry.RegistryClient") as MockClient:
            mock_instance = MockClient.return_value
            mock_instance.download_all.side_effect = mismatch

            result = registry_download_command(args)

        assert result == 1
        captured = capsys.readouterr()
        assert "remote-model" in captured.err
        assert "--ignore-embedding-model-mismatch" in captured.err


# ---------------------------------------------------------------------------
# Tests: CLI commands
# ---------------------------------------------------------------------------


class TestCLICommands:
    """Tests for CLI registry commands."""

    def test_registry_upload_no_repository(self, capsys, monkeypatch):
        """Upload fails when no repository is specified."""
        monkeypatch.delenv("REGISTRY_REPOSITORY", raising=False)
        monkeypatch.delenv("GITHUB_TOKEN", raising=False)
        get_config(reload=True, env_path=get_env_test_path())

        from abstracts_explorer.cli import registry_upload_command

        args = argparse.Namespace(
            repository=None,
            token=None,
            conference="neurips",
            year=2024,
            tag=None,
        )

        result = registry_upload_command(args)
        assert result == 1
        captured = capsys.readouterr()
        assert "Repository not specified" in captured.err

    def test_registry_upload_no_token(self, capsys, monkeypatch):
        """Upload fails when no token is specified."""
        monkeypatch.delenv("GITHUB_TOKEN", raising=False)
        monkeypatch.setenv("REGISTRY_REPOSITORY", "ghcr.io/thawn/abstracts-data")
        get_config(reload=True, env_path=get_env_test_path())

        from abstracts_explorer.cli import registry_upload_command

        args = argparse.Namespace(
            repository="ghcr.io/thawn/abstracts-data",
            token=None,
            conference="neurips",
            year=2024,
            tag=None,
        )

        result = registry_upload_command(args)
        assert result == 1
        captured = capsys.readouterr()
        assert "Authentication token not specified" in captured.err

    def test_registry_download_no_repository(self, capsys, monkeypatch):
        """Download fails when no repository is specified."""
        monkeypatch.delenv("REGISTRY_REPOSITORY", raising=False)
        monkeypatch.delenv("GITHUB_TOKEN", raising=False)
        get_config(reload=True, env_path=get_env_test_path())

        from abstracts_explorer.cli import registry_download_command

        args = argparse.Namespace(
            repository=None,
            token=None,
            conference="neurips",
            year=2024,
            tag=None,
            yes=False,
        )

        result = registry_download_command(args)
        assert result == 1
        captured = capsys.readouterr()
        assert "Repository not specified" in captured.err

    def test_registry_download_no_token_succeeds(self, capsys, monkeypatch):
        """Download succeeds without a token (public registries require no auth for reads)."""
        monkeypatch.delenv("GITHUB_TOKEN", raising=False)
        get_config(reload=True, env_path=get_env_test_path())

        from abstracts_explorer.cli import registry_download_command

        args = argparse.Namespace(
            repository="ghcr.io/thawn/abstracts-data",
            token=None,
            conference="neurips",
            year=2024,
            tag=None,
            yes=True,
            embedding_model=None,
            ignore_embedding_model_mismatch=False,
        )

        with patch("abstracts_explorer.oci_registry.RegistryClient") as MockClient:
            mock_instance = MockClient.return_value
            mock_instance.download.return_value = {
                "tag": "neurips-2024",
                "paper_count": 3,
                "embedding_count": 3,
                "clustering_cache_count": 2,
                "years": [2024],
            }

            result = registry_download_command(args)

        assert result == 0
        captured = capsys.readouterr()
        assert "Download complete" in captured.out
        # RegistryClient should have been called without a real token
        MockClient.assert_called_once()
        call_kwargs = MockClient.call_args.kwargs
        assert call_kwargs["repository"] == "ghcr.io/thawn/abstracts-data"
        assert call_kwargs.get("token") in (None, "")  # token is None or empty string

    def test_registry_download_no_warning_when_no_existing_data(self, tmp_path, capsys):
        """Download skips the replace warning and prompt when the local DB is empty."""
        set_test_db(tmp_path / "empty.db")

        from abstracts_explorer.cli import registry_download_command

        args = argparse.Namespace(
            repository="ghcr.io/thawn/abstracts-data",
            token="test-token",
            conference="neurips",
            year=2024,
            tag=None,
            yes=False,
            embedding_model=None,
            ignore_embedding_model_mismatch=False,
        )

        with patch("abstracts_explorer.oci_registry.RegistryClient") as MockClient:
            mock_instance = MockClient.return_value
            mock_instance.download.return_value = {
                "tag": "neurips-2024",
                "conference": "neurips",
                "years": [2024],
                "paper_count": 3,
                "embedding_count": 3,
                "metadata": {},
            }
            with patch("builtins.input") as mock_input:
                result = registry_download_command(args)

        assert result == 0
        mock_input.assert_not_called()
        mock_instance.download.assert_called_once()
        captured = capsys.readouterr()
        assert "Warning: This will replace existing data" not in captured.out

    def test_registry_download_warns_when_existing_data(self, tmp_path, capsys):
        """Download warns and asks for confirmation when matching local data exists."""
        db = _populate_test_db(tmp_path / "existing.db")
        db.close()

        from abstracts_explorer.cli import registry_download_command

        args = argparse.Namespace(
            repository="ghcr.io/thawn/abstracts-data",
            token="test-token",
            conference="neurips",
            year=2024,
            tag=None,
            yes=False,
            embedding_model=None,
            ignore_embedding_model_mismatch=False,
        )

        with patch("abstracts_explorer.oci_registry.RegistryClient") as MockClient:
            mock_instance = MockClient.return_value
            with patch("builtins.input", return_value="n") as mock_input:
                result = registry_download_command(args)

        assert result == 1
        mock_input.assert_called_once()
        mock_instance.download.assert_not_called()
        captured = capsys.readouterr()
        assert "Warning: This will replace existing data for neurips/2024!" in captured.out

    def test_registry_download_no_warning_for_different_year(self, tmp_path, capsys):
        """Download does not warn when local data exists only for another year."""
        db = _populate_test_db(tmp_path / "existing.db")
        db.close()

        from abstracts_explorer.cli import registry_download_command

        args = argparse.Namespace(
            repository="ghcr.io/thawn/abstracts-data",
            token="test-token",
            conference="neurips",
            year=2023,
            tag=None,
            yes=False,
            embedding_model=None,
            ignore_embedding_model_mismatch=False,
        )

        with patch("abstracts_explorer.oci_registry.RegistryClient") as MockClient:
            mock_instance = MockClient.return_value
            mock_instance.download.return_value = {
                "tag": "neurips-2023",
                "conference": "neurips",
                "years": [2023],
                "paper_count": 1,
                "embedding_count": 1,
                "metadata": {},
            }
            with patch("builtins.input") as mock_input:
                result = registry_download_command(args)

        assert result == 0
        mock_input.assert_not_called()
        mock_instance.download.assert_called_once()
        captured = capsys.readouterr()
        assert "Warning: This will replace existing data" not in captured.out

    def test_registry_download_all_warns_when_any_data_exists(self, tmp_path, capsys):
        """Download --conference all warns when any local data exists."""
        db = _populate_test_db(tmp_path / "existing.db")
        db.close()

        from abstracts_explorer.cli import registry_download_command

        args = argparse.Namespace(
            repository="ghcr.io/thawn/abstracts-data",
            token="test-token",
            conference="all",
            year=None,
            tag=None,
            yes=False,
            embedding_model=None,
            ignore_embedding_model_mismatch=False,
        )

        with patch("abstracts_explorer.oci_registry.RegistryClient") as MockClient:
            mock_instance = MockClient.return_value
            with patch("builtins.input", return_value="n") as mock_input:
                result = registry_download_command(args)

        assert result == 1
        mock_input.assert_called_once()
        mock_instance.download_all.assert_not_called()
        captured = capsys.readouterr()
        assert "Warning: This will replace existing data for all conferences!" in captured.out

    def test_registry_download_all_no_warning_when_empty(self, tmp_path, capsys):
        """Download --conference all skips the warning and prompt when the local DB is empty."""
        set_test_db(tmp_path / "empty.db")

        from abstracts_explorer.cli import registry_download_command

        args = argparse.Namespace(
            repository="ghcr.io/thawn/abstracts-data",
            token="test-token",
            conference="all",
            year=None,
            tag=None,
            yes=False,
            embedding_model=None,
            ignore_embedding_model_mismatch=False,
        )

        with patch("abstracts_explorer.oci_registry.RegistryClient") as MockClient:
            mock_instance = MockClient.return_value
            mock_instance.download_all.return_value = []
            with patch("builtins.input") as mock_input:
                result = registry_download_command(args)

        assert result == 0
        mock_input.assert_not_called()
        mock_instance.download_all.assert_called_once()
        captured = capsys.readouterr()
        assert "Warning: This will replace existing data" not in captured.out

    def test_registry_download_existing_data_check_failure_is_fail_safe(self):
        """A failed local data check returns True so the caller still confirms."""
        from abstracts_explorer.cli import _registry_download_has_existing_data

        with patch("abstracts_explorer.cli.registry_commands.DatabaseManager") as MockDatabase:
            MockDatabase.return_value.__enter__.return_value.get_conference_years_from_db.side_effect = DatabaseError(
                "boom"
            )

            assert _registry_download_has_existing_data("neurips", 2024) is True

    def test_registry_list_no_repository(self, capsys, monkeypatch):
        """List fails when no repository is specified."""
        monkeypatch.delenv("REGISTRY_REPOSITORY", raising=False)
        monkeypatch.delenv("GITHUB_TOKEN", raising=False)
        get_config(reload=True, env_path=get_env_test_path())

        from abstracts_explorer.cli import registry_list_command

        args = argparse.Namespace(
            repository=None,
            token=None,
            tag=None,
        )

        result = registry_list_command(args)
        assert result == 1
        captured = capsys.readouterr()
        assert "Repository not specified" in captured.err

    def test_registry_upload_success(self, tmp_path, capsys, monkeypatch):
        """Upload succeeds with valid arguments."""
        from abstracts_explorer.cli import registry_upload_command

        args = argparse.Namespace(
            repository="ghcr.io/thawn/abstracts-data",
            token="test-token",
            conference="neurips",
            year=2024,
            tag=None,
        )

        with patch("abstracts_explorer.oci_registry.RegistryClient") as MockClient:
            mock_instance = MockClient.return_value
            mock_instance.upload.return_value = {
                "tag": "neurips-2024",
                "paper_count": 3,
                "embedding_count": 3,
                "years": [2024],
            }

            result = registry_upload_command(args)

        assert result == 0
        captured = capsys.readouterr()
        assert "Upload complete" in captured.out

    def test_registry_list_tags(self, capsys, monkeypatch):
        """List command shows available tags."""
        from abstracts_explorer.cli import registry_list_command

        args = argparse.Namespace(
            repository="ghcr.io/thawn/abstracts-data",
            token="test-token",
            tag=None,
        )

        with patch("abstracts_explorer.oci_registry.RegistryClient") as MockClient:
            mock_instance = MockClient.return_value
            mock_instance.list_tags.return_value = ["neurips-2024", "iclr-2025"]

            result = registry_list_command(args)

        assert result == 0
        captured = capsys.readouterr()
        assert "neurips-2024" in captured.out
        assert "iclr-2025" in captured.out

    def test_registry_list_specific_tag(self, capsys, monkeypatch):
        """List command with --tag shows artifact details."""
        from abstracts_explorer.cli import registry_list_command

        args = argparse.Namespace(
            repository="ghcr.io/thawn/abstracts-data",
            token="test-token",
            tag="neurips-2024",
        )

        with patch("abstracts_explorer.oci_registry.RegistryClient") as MockClient:
            mock_instance = MockClient.return_value
            mock_instance.get_artifact_info.return_value = {
                "tag": "neurips-2024",
                "annotations": {
                    "com.abstracts-explorer.version": "1.0.0",
                    "com.abstracts-explorer.conference": "neurips",
                    "com.abstracts-explorer.years": "2024",
                    "com.abstracts-explorer.paper-count": "100",
                    "com.abstracts-explorer.embedding-count": "100",
                },
                "layers": [],
            }

            result = registry_list_command(args)

        assert result == 0
        captured = capsys.readouterr()
        assert "1.0.0" in captured.out
        assert "neurips" in captured.out

    def test_registry_list_error(self, capsys, monkeypatch):
        """List command handles registry errors gracefully."""
        from abstracts_explorer.cli import registry_list_command

        args = argparse.Namespace(
            repository="ghcr.io/thawn/abstracts-data",
            token="test-token",
            tag=None,
        )

        with patch("abstracts_explorer.oci_registry.RegistryClient") as MockClient:
            mock_instance = MockClient.return_value
            mock_instance.list_tags.side_effect = RegistryError("Connection failed")

            result = registry_list_command(args)

        assert result == 1
        captured = capsys.readouterr()
        assert "Registry error" in captured.err

    def test_main_dispatch_registry_upload(self):
        """Main dispatches to registry upload command."""
        from abstracts_explorer.cli import main

        with patch(
            "sys.argv",
            [
                "abstracts-explorer",
                "registry",
                "push",
                "-r",
                "ghcr.io/o/r",
                "--token",
                "tok",
                "-c",
                "n",
                "--year",
                "24",
            ],
        ):
            with patch("abstracts_explorer.cli.main.registry_upload_command", return_value=0) as mock_cmd:
                result = main()

        assert result == 0
        mock_cmd.assert_called_once()

    def test_main_dispatch_registry_download(self):
        """Main dispatches to registry download command."""
        from abstracts_explorer.cli import main

        with patch(
            "sys.argv",
            [
                "abstracts-explorer",
                "registry",
                "pull",
                "-r",
                "ghcr.io/o/r",
                "--token",
                "tok",
                "-c",
                "n",
                "--year",
                "24",
            ],
        ):
            with patch("abstracts_explorer.cli.main.registry_download_command", return_value=0) as mock_cmd:
                result = main()

        assert result == 0
        mock_cmd.assert_called_once()

    def test_main_dispatch_registry_list(self):
        """Main dispatches to registry list command."""
        from abstracts_explorer.cli import main

        with patch("sys.argv", ["abstracts-explorer", "registry", "list", "-r", "ghcr.io/o/r"]):
            with patch("abstracts_explorer.cli.main.registry_list_command", return_value=0) as mock_cmd:
                result = main()

        assert result == 0
        mock_cmd.assert_called_once()

    def test_main_dispatch_registry_no_subcommand(self, capsys):
        """Registry without subcommand shows help."""
        from abstracts_explorer.cli import main

        with patch("sys.argv", ["abstracts-explorer", "registry"]):
            result = main()

        assert result == 1

    def test_registry_upload_conference_case_insensitive(self, capsys):
        """Upload treats conference name as case-insensitive (e.g. 'ALL' == 'all')."""
        from abstracts_explorer.cli import registry_upload_command

        args = argparse.Namespace(
            repository="ghcr.io/thawn/abstracts-data",
            token="test-token",
            conference="ALL",
            year=None,
            tag=None,
        )

        with patch("abstracts_explorer.oci_registry.RegistryClient") as MockClient:
            mock_instance = MockClient.return_value
            mock_instance.upload_all.return_value = []

            result = registry_upload_command(args)

        assert result == 0
        mock_instance.upload_all.assert_called_once()

    def test_registry_download_conference_case_insensitive(self, capsys):
        """Download treats conference name as case-insensitive (e.g. 'ALL' == 'all')."""
        from abstracts_explorer.cli import registry_download_command

        args = argparse.Namespace(
            repository="ghcr.io/thawn/abstracts-data",
            token="test-token",
            conference="ALL",
            year=None,
            tag=None,
            yes=True,
            embedding_model=None,
        )

        with patch("abstracts_explorer.oci_registry.RegistryClient") as MockClient:
            mock_instance = MockClient.return_value
            mock_instance.download_all.return_value = []

            result = registry_download_command(args)

        assert result == 0
        mock_instance.download_all.assert_called_once()

    def test_registry_download_all_ignore_mismatch_flag_forwarded(self, capsys):
        """CLI --ignore-embedding-model-mismatch flag is forwarded to download_all() when --conference all."""
        from abstracts_explorer.cli import registry_download_command

        args = argparse.Namespace(
            repository="ghcr.io/thawn/abstracts-data",
            token="test-token",
            conference="all",
            year=None,
            tag=None,
            yes=True,
            embedding_model=None,
            ignore_embedding_model_mismatch=True,
        )

        with patch("abstracts_explorer.oci_registry.RegistryClient") as MockClient:
            mock_instance = MockClient.return_value
            mock_instance.download_all.return_value = []

            result = registry_download_command(args)

        assert result == 0
        mock_instance.download_all.assert_called_once()
        call_kwargs = mock_instance.download_all.call_args.kwargs
        assert call_kwargs["ignore_embedding_model_mismatch"] is True

    def test_embedding_model_mismatch_error_attributes(self):
        """EmbeddingModelMismatchError carries local_model and remote_model."""

        err = EmbeddingModelMismatchError("model-a", "model-b")
        assert err.local_model == "model-a"
        assert err.remote_model == "model-b"
        assert "model-a" in str(err)
        assert "model-b" in str(err)

    def test_import_year_raises_mismatch_error(self, tmp_path):
        """_import_year raises EmbeddingModelMismatchError when embedding models differ."""
        from abstracts_explorer.db import EmbeddingModelConflictError

        set_test_db(tmp_path / "target.db")

        paper_db_path = tmp_path / "papers-2024.db"
        paper_db_path.touch()  # Just needs to exist for pre-flight check
        embeddings_path = tmp_path / "embeddings-2024.json"
        embeddings_path.write_text(json.dumps({"ids": [], "documents": [], "metadatas": [], "embeddings": []}))
        cache_path = _make_clustering_cache_file(tmp_path / "clustering-2024.json")

        with patch("oras.client.OrasClient"):
            client = RegistryClient("ghcr.io/thawn/abstracts-data", token="token")

        with patch(
            "abstracts_explorer.db.DatabaseManager.import_papers_from_sqlite",
            side_effect=EmbeddingModelConflictError("model-a", "model-b"),
        ):
            with pytest.raises(EmbeddingModelMismatchError) as exc_info:
                client._import_year(
                    "neurips",
                    2024,
                    paper_db_path,
                    embeddings_path,
                    lambda m: None,
                    clustering_cache_file=cache_path,
                )

        assert exc_info.value.local_model == "model-a"
        assert exc_info.value.remote_model == "model-b"

    def _make_artifact_paper_db(self, path, embedding_model: str) -> None:
        """Create a SQLite DB file with the real schema and an embeddings_metadata row for testing."""
        from tests.conftest import set_test_db

        set_test_db(path)
        with DatabaseManager() as db:
            db.create_tables()
            db.set_embedding_model(embedding_model)

    def test_import_year_raises_mismatch_when_db_empty_and_model_differs(self, tmp_path):
        """_import_year raises EmbeddingModelMismatchError when local DB is empty but artifact model differs."""
        set_test_db(tmp_path / "target.db")

        paper_db_path = tmp_path / "papers-2024.db"
        self._make_artifact_paper_db(paper_db_path, "artifact-model-b")
        embeddings_path = tmp_path / "embeddings-2024.json"
        embeddings_path.write_text(json.dumps({"ids": [], "documents": [], "metadatas": [], "embeddings": []}))
        cache_path = _make_clustering_cache_file(tmp_path / "clustering-2024.json")

        with patch("oras.client.OrasClient"):
            client = RegistryClient("ghcr.io/thawn/abstracts-data", token="token")

        with pytest.raises(EmbeddingModelMismatchError) as exc_info:
            client._import_year(
                "neurips",
                2024,
                paper_db_path,
                embeddings_path,
                lambda m: None,
                embedding_model="configured-model-a",
                clustering_cache_file=cache_path,
            )

        assert exc_info.value.local_model == "configured-model-a"
        assert exc_info.value.remote_model == "artifact-model-b"

    def test_import_year_ignores_mismatch_when_flag_set_and_db_empty(self, tmp_path):
        """_import_year proceeds without raising when ignore flag is set and local DB is empty."""
        set_test_db(tmp_path / "target.db")

        paper_db_path = tmp_path / "papers-2024.db"
        self._make_artifact_paper_db(paper_db_path, "artifact-model-b")
        embeddings_path = tmp_path / "embeddings-2024.json"
        embeddings_path.write_text(json.dumps({"ids": [], "documents": [], "metadatas": [], "embeddings": []}))
        cache_path = _make_clustering_cache_file(tmp_path / "clustering-2024.json")

        with patch("oras.client.OrasClient"):
            client = RegistryClient("ghcr.io/thawn/abstracts-data", token="token")

        with patch("abstracts_explorer.db.DatabaseManager.import_papers_from_sqlite", return_value=0):
            with patch("abstracts_explorer.embeddings.EmbeddingsManager.import_embeddings", return_value=0):
                with patch("abstracts_explorer.db.DatabaseManager.import_clustering_cache_from_json", return_value=0):
                    result = client._import_year(
                        "neurips",
                        2024,
                        paper_db_path,
                        embeddings_path,
                        lambda m: None,
                        embedding_model="configured-model-a",
                        ignore_embedding_model_mismatch=True,
                        clustering_cache_file=cache_path,
                    )

        assert result["paper_count"] == 0
        assert result["embedding_count"] == 0

    def test_import_year_replaces_artifact_model_when_mismatch_ignored(self, tmp_path):
        """_import_year rewrites artifact DB model when ignore flag is set so downstream checks pass."""
        set_test_db(tmp_path / "target.db")

        paper_db_path = tmp_path / "papers-2024.db"
        self._make_artifact_paper_db(paper_db_path, "artifact-model-b")
        embeddings_path = tmp_path / "embeddings-2024.json"
        embeddings_path.write_text(json.dumps({"ids": [], "documents": [], "metadatas": [], "embeddings": []}))
        cache_path = _make_clustering_cache_file(tmp_path / "clustering-2024.json")

        with patch("oras.client.OrasClient"):
            client = RegistryClient("ghcr.io/thawn/abstracts-data", token="token")

        with patch("abstracts_explorer.db.DatabaseManager.import_papers_from_sqlite", return_value=0):
            with patch("abstracts_explorer.embeddings.EmbeddingsManager.import_embeddings", return_value=0):
                with patch("abstracts_explorer.db.DatabaseManager.import_clustering_cache_from_json", return_value=0):
                    client._import_year(
                        "neurips",
                        2024,
                        paper_db_path,
                        embeddings_path,
                        lambda m: None,
                        embedding_model="configured-model-a",
                        ignore_embedding_model_mismatch=True,
                        clustering_cache_file=cache_path,
                    )

        # Verify the artifact DB was patched
        updated_model = RegistryClient._read_artifact_embedding_model(paper_db_path)
        assert updated_model == "configured-model-a"

    def test_import_year_ignore_mismatch_patches_embeddings_json(self, tmp_path):
        """Regression: ignoring a mismatch must patch the embeddings artifact so the real import passes."""
        from abstracts_explorer.embeddings import EmbeddingsManager

        set_test_db(tmp_path / "target.db")

        paper_db_path = tmp_path / "papers-2024.db"
        self._make_artifact_paper_db(paper_db_path, "artifact-model-b")
        embeddings_path = tmp_path / "embeddings-2024.json"
        self._make_embeddings_artifact(embeddings_path, "artifact-model-b")
        cache_path = _make_clustering_cache_file(tmp_path / "clustering-2024.json")

        # A bare EmbeddingsManager whose real import_embeddings() performs the
        # model check, without needing a live ChromaDB.
        real_em = EmbeddingsManager.__new__(EmbeddingsManager)
        real_em.model_name = "configured-model-a"
        real_em._collection = MagicMock()
        real_em._store_embeddings = MagicMock()
        real_em._client = None
        real_em._openai_client = None

        with patch("oras.client.OrasClient"):
            client = RegistryClient("ghcr.io/thawn/abstracts-data", token="token")

        with patch("abstracts_explorer.db.DatabaseManager.import_papers_from_sqlite", return_value=0):
            with patch("abstracts_explorer.embeddings.EmbeddingsManager", return_value=real_em):
                with patch("abstracts_explorer.db.DatabaseManager.import_clustering_cache_from_json", return_value=0):
                    result = client._import_year(
                        "neurips",
                        2024,
                        paper_db_path,
                        embeddings_path,
                        lambda m: None,
                        embedding_model="configured-model-a",
                        ignore_embedding_model_mismatch=True,
                        clustering_cache_file=cache_path,
                    )

        assert result["embedding_count"] == 0
        assert RegistryClient._read_artifact_embeddings_model(embeddings_path) == "configured-model-a"

    def test_import_year_raises_on_embeddings_json_mismatch(self, tmp_path):
        """_import_year raises before importing when the embeddings JSON model differs."""
        set_test_db(tmp_path / "target.db")

        paper_db_path = tmp_path / "papers-2024.db"
        self._make_artifact_paper_db(paper_db_path, "artifact-model-b")
        embeddings_path = tmp_path / "embeddings-2024.json"
        self._make_embeddings_artifact(embeddings_path, "artifact-model-b")
        cache_path = _make_clustering_cache_file(tmp_path / "clustering-2024.json")

        with patch("oras.client.OrasClient"):
            client = RegistryClient("ghcr.io/thawn/abstracts-data", token="token")

        with pytest.raises(EmbeddingModelMismatchError) as exc_info:
            client._import_year(
                "neurips",
                2024,
                paper_db_path,
                embeddings_path,
                lambda m: None,
                embedding_model="configured-model-a",
                clustering_cache_file=cache_path,
            )

        assert exc_info.value.local_model == "configured-model-a"
        assert exc_info.value.remote_model == "artifact-model-b"

    def test_import_year_no_mismatch_when_models_match(self, tmp_path):
        """_import_year succeeds when models match."""
        set_test_db(tmp_path / "target.db")

        paper_db_path = tmp_path / "papers-2024.db"
        self._make_artifact_paper_db(paper_db_path, "same-model")
        embeddings_path = tmp_path / "embeddings-2024.json"
        embeddings_path.write_text(json.dumps({"ids": [], "documents": [], "metadatas": [], "embeddings": []}))
        cache_path = _make_clustering_cache_file(tmp_path / "clustering-2024.json")

        with patch("oras.client.OrasClient"):
            client = RegistryClient("ghcr.io/thawn/abstracts-data", token="token")

        with patch("abstracts_explorer.db.DatabaseManager.import_papers_from_sqlite", return_value=0):
            with patch("abstracts_explorer.embeddings.EmbeddingsManager.import_embeddings", return_value=0):
                with patch("abstracts_explorer.db.DatabaseManager.import_clustering_cache_from_json", return_value=0):
                    result = client._import_year(
                        "neurips",
                        2024,
                        paper_db_path,
                        embeddings_path,
                        lambda m: None,
                        embedding_model="same-model",
                        clustering_cache_file=cache_path,
                    )

        assert result["paper_count"] == 0
        assert result["embedding_count"] == 0

    # ------------------------------------------------------------------
    # _check_embedding_model / _read_artifact_embedding_model /
    # _replace_artifact_embedding_model tests
    # ------------------------------------------------------------------

    def test_read_artifact_embedding_model(self, tmp_path):
        """_read_artifact_embedding_model returns the model from the artifact DB."""
        paper_db = tmp_path / "papers.db"
        self._make_artifact_paper_db(paper_db, "test-model")

        assert RegistryClient._read_artifact_embedding_model(paper_db) == "test-model"

    def test_read_artifact_embedding_model_legacy_db(self, tmp_path):
        """_read_artifact_embedding_model returns None for a legacy DB without embeddings_metadata."""
        paper_db = tmp_path / "papers.db"

        with sqlite3.connect(str(paper_db)) as conn:
            conn.execute("CREATE TABLE dummy (id INTEGER)")

        assert RegistryClient._read_artifact_embedding_model(paper_db) is None

    def test_replace_artifact_embedding_model(self, tmp_path):
        """_replace_artifact_embedding_model overwrites the model in the artifact DB."""
        paper_db = tmp_path / "papers.db"
        self._make_artifact_paper_db(paper_db, "old-model")

        RegistryClient._replace_artifact_embedding_model(paper_db, "new-model")

        assert RegistryClient._read_artifact_embedding_model(paper_db) == "new-model"

    def test_check_embedding_model_raises_on_mismatch(self, tmp_path):
        """_check_embedding_model raises EmbeddingModelMismatchError when models differ."""
        paper_db = tmp_path / "papers.db"
        self._make_artifact_paper_db(paper_db, "artifact-model")

        with pytest.raises(EmbeddingModelMismatchError) as exc_info:
            RegistryClient._check_embedding_model(paper_db, "config-model", False, lambda m: None)

        assert exc_info.value.local_model == "config-model"
        assert exc_info.value.remote_model == "artifact-model"

    def test_check_embedding_model_replaces_when_ignored(self, tmp_path):
        """_check_embedding_model replaces artifact model when ignore flag is set."""
        paper_db = tmp_path / "papers.db"
        self._make_artifact_paper_db(paper_db, "artifact-model")

        RegistryClient._check_embedding_model(paper_db, "config-model", True, lambda m: None)

        assert RegistryClient._read_artifact_embedding_model(paper_db) == "config-model"

    def test_check_embedding_model_no_op_when_models_match(self, tmp_path):
        """_check_embedding_model does nothing when models match."""
        paper_db = tmp_path / "papers.db"
        self._make_artifact_paper_db(paper_db, "same-model")

        # Should not raise
        RegistryClient._check_embedding_model(paper_db, "same-model", False, lambda m: None)

    def test_check_embedding_model_no_op_for_legacy(self, tmp_path):
        """_check_embedding_model does nothing for legacy artifacts without metadata."""
        paper_db = tmp_path / "papers.db"

        with sqlite3.connect(str(paper_db)) as conn:
            conn.execute("CREATE TABLE dummy (id INTEGER)")

        # Should not raise
        RegistryClient._check_embedding_model(paper_db, "config-model", False, lambda m: None)

    def _make_embeddings_artifact(self, path, embedding_model: str) -> None:
        """Write a minimal embeddings artifact JSON carrying the given model."""
        path.write_text(
            json.dumps(
                {
                    "format_version": 1,
                    "model": embedding_model,
                    "ids": [],
                    "documents": [],
                    "embeddings": [],
                }
            )
        )

    def test_read_artifact_embeddings_model(self, tmp_path):
        """_read_artifact_embeddings_model returns the model from the embeddings JSON."""
        embeddings = tmp_path / "embeddings-2024.json"
        self._make_embeddings_artifact(embeddings, "artifact-model")

        assert RegistryClient._read_artifact_embeddings_model(embeddings) == "artifact-model"

    def test_read_artifact_embeddings_model_missing(self, tmp_path):
        """_read_artifact_embeddings_model returns None when the file is absent or has no model."""
        missing = tmp_path / "missing.json"
        assert RegistryClient._read_artifact_embeddings_model(missing) is None

        legacy = tmp_path / "legacy.json"
        legacy.write_text(json.dumps({"format_version": 1, "ids": [], "documents": [], "embeddings": []}))
        assert RegistryClient._read_artifact_embeddings_model(legacy) is None

    def test_replace_artifact_embeddings_model(self, tmp_path):
        """_replace_artifact_embeddings_model rewrites the model in the embeddings JSON."""
        embeddings = tmp_path / "embeddings-2024.json"
        self._make_embeddings_artifact(embeddings, "old-model")

        RegistryClient._replace_artifact_embeddings_model(embeddings, "new-model")

        assert RegistryClient._read_artifact_embeddings_model(embeddings) == "new-model"

    def test_check_embedding_model_raises_on_embeddings_json_mismatch(self, tmp_path):
        """_check_embedding_model inspects the embeddings JSON, not just the paper DB."""
        paper_db = tmp_path / "papers.db"
        self._make_artifact_paper_db(paper_db, "config-model")
        embeddings = tmp_path / "embeddings-2024.json"
        self._make_embeddings_artifact(embeddings, "artifact-model")

        with pytest.raises(EmbeddingModelMismatchError) as exc_info:
            RegistryClient._check_embedding_model(
                paper_db, "config-model", False, lambda m: None, embeddings_file=embeddings
            )

        assert exc_info.value.local_model == "config-model"
        assert exc_info.value.remote_model == "artifact-model"

    def test_check_embedding_model_patches_embeddings_json_when_ignored(self, tmp_path):
        """_check_embedding_model rewrites the embeddings JSON when the mismatch is ignored."""
        paper_db = tmp_path / "papers.db"
        self._make_artifact_paper_db(paper_db, "config-model")
        embeddings = tmp_path / "embeddings-2024.json"
        self._make_embeddings_artifact(embeddings, "artifact-model")

        RegistryClient._check_embedding_model(
            paper_db, "config-model", True, lambda m: None, embeddings_file=embeddings
        )

        assert RegistryClient._read_artifact_embeddings_model(embeddings) == "config-model"

    def test_download_raises_mismatch_when_db_empty_and_no_manifest_model(self, tmp_path):
        """download() raises EmbeddingModelMismatchError from artifact paper DB when manifest has no model label."""
        set_test_db(tmp_path / "target.db")

        paper_db_path = tmp_path / "papers-2024.db"
        self._make_artifact_paper_db(paper_db_path, "artifact-model-b")
        embeddings_path = tmp_path / "embeddings-2024.json"
        embeddings_path.write_text(json.dumps({"ids": [], "documents": [], "metadatas": [], "embeddings": []}))
        cache_path = _make_clustering_cache_file(tmp_path / "clustering-2024.json")

        pulled_files = [str(paper_db_path), str(embeddings_path), str(cache_path)]

        with patch("oras.client.OrasClient"):
            client = RegistryClient("ghcr.io/thawn/abstracts-data", token="token")

        with patch.object(client, "_get_manifest_embedding_model", return_value=None):
            with patch.object(client._client, "pull", return_value=pulled_files):
                # Manifest has no model (legacy) → falls through to _import_year() check on paper DB
                with pytest.raises(EmbeddingModelMismatchError) as exc_info:
                    client.download(
                        conference="neurips",
                        year=2024,
                        tag="neurips-2024_model-a",
                        embedding_model="configured-model-a",
                    )

        assert exc_info.value.local_model == "configured-model-a"
        assert exc_info.value.remote_model == "artifact-model-b"

    def test_download_mismatch_single_conference_shows_error(self, tmp_path, capsys):
        """Download shows error and suggests --ignore-embedding-model-mismatch for single conference mismatch."""
        from abstracts_explorer.cli import registry_download_command

        set_test_db(tmp_path / "empty.db")

        args = argparse.Namespace(
            repository="ghcr.io/thawn/abstracts-data",
            token="test-token",
            conference="neurips",
            year=2024,
            tag=None,
            yes=True,
            embedding_model="model-c",
        )

        mismatch = EmbeddingModelMismatchError("model-c", "model-b")

        with patch("abstracts_explorer.oci_registry.RegistryClient") as MockClient:
            mock_instance = MockClient.return_value
            mock_instance.download.side_effect = mismatch

            result = registry_download_command(args)

        captured = capsys.readouterr()
        assert result == 1
        assert "model-b" in captured.err
        assert "--ignore-embedding-model-mismatch" in captured.err

    def test_download_ignore_embedding_model_mismatch_proceeds(self, tmp_path, capsys):
        """Download proceeds when --ignore-embedding-model-mismatch is set and models differ."""
        from abstracts_explorer.cli import registry_download_command

        set_test_db(tmp_path / "empty.db")

        args = argparse.Namespace(
            repository="ghcr.io/thawn/abstracts-data",
            token="test-token",
            conference="neurips",
            year=2024,
            tag=None,
            yes=True,
            embedding_model="model-a",
            ignore_embedding_model_mismatch=True,
        )

        success_summary = {
            "tag": "neurips-2024_model-a",
            "conference": "NeurIPS",
            "years": [2024],
            "paper_count": 5,
            "embedding_count": 5,
            "metadata": {},
        }

        with patch("abstracts_explorer.oci_registry.RegistryClient") as MockClient:
            mock_instance = MockClient.return_value
            mock_instance.download.return_value = success_summary

            result = registry_download_command(args)

        assert result == 0
        call_kwargs = mock_instance.download.call_args.kwargs
        # CLI resolves "neurips" → "NeurIPS" via plugin fallback before calling download
        assert call_kwargs["conference"] == "NeurIPS"
        assert call_kwargs["year"] == 2024
        assert call_kwargs["tag"] is None
        assert call_kwargs["embedding_model"] == "model-a"
        assert call_kwargs["ignore_embedding_model_mismatch"] is True

    def test_download_ignore_mismatch_flag_passed_to_client(self, tmp_path, capsys):
        """When --ignore-embedding-model-mismatch is set, the flag is passed to client.download()."""
        from abstracts_explorer.cli import registry_download_command

        set_test_db(tmp_path / "empty.db")

        args = argparse.Namespace(
            repository="ghcr.io/thawn/abstracts-data",
            token="test-token",
            conference="neurips",
            year=2024,
            tag=None,
            yes=True,
            embedding_model="model-a",
            ignore_embedding_model_mismatch=True,
        )

        with patch("abstracts_explorer.oci_registry.RegistryClient") as MockClient:
            mock_instance = MockClient.return_value
            mock_instance.download.return_value = {
                "tag": "neurips-2024_model-a",
                "conference": "neurips",
                "years": [2024],
                "paper_count": 0,
                "embedding_count": 0,
                "metadata": {},
            }

            registry_download_command(args)

        call_kwargs = mock_instance.download.call_args.kwargs
        assert call_kwargs["ignore_embedding_model_mismatch"] is True

    def test_download_ignore_mismatch_flag_default_false(self, tmp_path, capsys):
        """When --ignore-embedding-model-mismatch is not set, false is passed to client.download()."""
        from abstracts_explorer.cli import registry_download_command

        set_test_db(tmp_path / "empty.db")

        args = argparse.Namespace(
            repository="ghcr.io/thawn/abstracts-data",
            token="test-token",
            conference="neurips",
            year=2024,
            tag=None,
            yes=True,
            embedding_model="model-a",
            # no ignore_embedding_model_mismatch attribute — should default to False
        )

        with patch("abstracts_explorer.oci_registry.RegistryClient") as MockClient:
            mock_instance = MockClient.return_value
            mock_instance.download.return_value = {
                "tag": "neurips-2024_model-a",
                "conference": "neurips",
                "years": [2024],
                "paper_count": 0,
                "embedding_count": 0,
                "metadata": {},
            }

            registry_download_command(args)

        call_kwargs = mock_instance.download.call_args.kwargs
        assert call_kwargs["ignore_embedding_model_mismatch"] is False

    # ------------------------------------------------------------------
    # _find_best_matching_tag tests
    # ------------------------------------------------------------------

    def test_find_best_matching_tag_exact_match_returned(self):
        """Returns the exact tag when it exists in the registry."""
        with patch("oras.client.OrasClient"):
            client = RegistryClient("ghcr.io/thawn/abstracts-data", token="token")

        available = ["neurips-2024_my-model_0.4.0", "neurips-2024_my-model_0.4.1"]
        with patch.object(client._client, "get_tags", return_value=available):
            result = client._find_best_matching_tag("neurips-2024_my-model_0.4.1")

        assert result == "neurips-2024_my-model_0.4.1"

    def test_find_best_matching_tag_resolves_version_mismatch(self):
        """Resolves a tag with the wrong version to the highest available version."""
        with patch("oras.client.OrasClient"):
            client = RegistryClient("ghcr.io/thawn/abstracts-data", token="token")

        available = ["neurips-2024_my-model_0.4.0", "neurips-2024_my-model_0.4.1"]
        with patch.object(client._client, "get_tags", return_value=available):
            result = client._find_best_matching_tag("neurips-2024_my-model_0.5.0")

        assert result == "neurips-2024_my-model_0.4.1"

    def test_find_best_matching_tag_no_prefix_match_returns_original(self):
        """Returns the original tag when no prefix-matching tag exists."""
        with patch("oras.client.OrasClient"):
            client = RegistryClient("ghcr.io/thawn/abstracts-data", token="token")

        available = ["iclr-2024_other-model_0.4.0"]
        with patch.object(client._client, "get_tags", return_value=available):
            result = client._find_best_matching_tag("neurips-2024_my-model_0.5.0")

        assert result == "neurips-2024_my-model_0.5.0"

    def test_find_best_matching_tag_list_failure_returns_original(self):
        """Returns the original tag when listing tags fails."""
        with patch("oras.client.OrasClient"):
            client = RegistryClient("ghcr.io/thawn/abstracts-data", token="token")

        with patch.object(client._client, "get_tags", side_effect=Exception("network error")):
            result = client._find_best_matching_tag("neurips-2024_my-model_0.5.0")

        assert result == "neurips-2024_my-model_0.5.0"

    def test_find_best_matching_tag_model_with_underscore(self):
        """Correctly resolves a tag where the model name contains underscores."""
        with patch("oras.client.OrasClient"):
            client = RegistryClient("ghcr.io/thawn/abstracts-data", token="token")

        available = ["neurips-2024_my_model_name_0.4.0", "neurips-2024_my_model_name_0.4.1"]
        with patch.object(client._client, "get_tags", return_value=available):
            result = client._find_best_matching_tag("neurips-2024_my_model_name_0.5.0")

        assert result == "neurips-2024_my_model_name_0.4.1"

    def test_find_best_matching_tag_model_mismatch_allowed_resolves(self):
        """Resolves to a different-model tag with the same conference/year when allowed."""
        with patch("oras.client.OrasClient"):
            client = RegistryClient("ghcr.io/thawn/abstracts-data", token="token")

        available = ["agu-2024_alias-qwen3-8b-embeddings_1.0.0rc5"]
        with patch.object(client._client, "get_tags", return_value=available):
            result = client._find_best_matching_tag(
                "agu-2024_qwen3-embedding-8b_1.0.0rc6",
                allow_embedding_model_mismatch=True,
            )

        assert result == "agu-2024_alias-qwen3-8b-embeddings_1.0.0rc5"

    def test_find_best_matching_tag_model_mismatch_disallowed_raises(self):
        """Raises EmbeddingModelMismatchError for a different-model tag when not allowed."""
        with patch("oras.client.OrasClient"):
            client = RegistryClient("ghcr.io/thawn/abstracts-data", token="token")

        available = ["agu-2024_alias-qwen3-8b-embeddings_1.0.0rc5"]
        with patch.object(client._client, "get_tags", return_value=available):
            with patch.object(
                client,
                "_get_manifest_embedding_model",
                return_value="alias-qwen3-8b-embeddings",
            ):
                with pytest.raises(EmbeddingModelMismatchError) as exc_info:
                    client._find_best_matching_tag("agu-2024_qwen3-embedding-8b_1.0.0rc6")

        assert exc_info.value.local_model == "qwen3-embedding-8b"
        assert exc_info.value.remote_model == "alias-qwen3-8b-embeddings"

    def test_find_best_matching_tag_model_mismatch_stays_within_year(self):
        """Does not fall back across years even when the model differs."""
        with patch("oras.client.OrasClient"):
            client = RegistryClient("ghcr.io/thawn/abstracts-data", token="token")

        available = ["agu-2025_alias-qwen3-8b-embeddings_1.0.0rc5"]
        with patch.object(client._client, "get_tags", return_value=available):
            result = client._find_best_matching_tag(
                "agu-2024_qwen3-embedding-8b_1.0.0rc6",
                allow_embedding_model_mismatch=True,
            )

        assert result == "agu-2024_qwen3-embedding-8b_1.0.0rc6"

    def test_download_ignore_mismatch_resolves_different_model_tag(self, tmp_path):
        """download() pulls a different-model tag when --ignore-embedding-model-mismatch is set."""
        set_test_db(tmp_path / "target.db")

        paper_db_path = tmp_path / "papers-2024.db"
        paper_db_path.touch()
        embeddings_path = tmp_path / "embeddings-2024.json"
        embeddings_path.write_text(json.dumps({"ids": [], "documents": [], "metadatas": [], "embeddings": []}))
        cache_path = _make_clustering_cache_file(tmp_path / "clustering-2024.json")
        pulled_files = [str(paper_db_path), str(embeddings_path), str(cache_path)]

        available_tags = ["agu-2024_alias-qwen3-8b-embeddings_1.0.0rc5"]

        with patch("oras.client.OrasClient"):
            client = RegistryClient("ghcr.io/thawn/abstracts-data", token="token")

        mock_pull = MagicMock(return_value=pulled_files)
        with patch.object(client._client, "get_tags", return_value=available_tags):
            with patch.object(client, "_get_manifest_embedding_model", return_value=None):
                with patch.object(client._client, "pull", mock_pull):
                    with patch.object(
                        client,
                        "_import_year",
                        return_value={"paper_count": 0, "embedding_count": 0, "clustering_cache_count": 0},
                    ):
                        client.download(
                            conference="AGU",
                            year=2024,
                            embedding_model="qwen3-embedding-8b",
                            ignore_embedding_model_mismatch=True,
                        )

        pull_target = mock_pull.call_args.kwargs.get("target") or mock_pull.call_args.args[0]
        assert pull_target.endswith("agu-2024_alias-qwen3-8b-embeddings_1.0.0rc5")

    def test_download_resolves_version_mismatch_before_pull(self, tmp_path):
        """download() resolves the tag version before pulling when exact tag is not in registry."""
        set_test_db(tmp_path / "target.db")

        paper_db_path = tmp_path / "papers-2024.db"
        paper_db_path.touch()
        embeddings_path = tmp_path / "embeddings-2024.json"
        embeddings_path.write_text(json.dumps({"ids": [], "documents": [], "metadatas": [], "embeddings": []}))
        cache_path = _make_clustering_cache_file(tmp_path / "clustering-2024.json")

        available_tags = ["neurips-2024_my-model_0.4.1"]
        pulled_files = [str(paper_db_path), str(embeddings_path), str(cache_path)]

        with patch("oras.client.OrasClient"):
            client = RegistryClient("ghcr.io/thawn/abstracts-data", token="token")

        mock_pull = MagicMock(return_value=pulled_files)
        mock_manifest = MagicMock(return_value=None)
        with patch.object(client._client, "get_tags", return_value=available_tags):
            with patch.object(client, "_get_manifest_embedding_model", mock_manifest):
                with patch.object(client._client, "pull", mock_pull):
                    with patch.object(
                        client,
                        "_import_year",
                        return_value={"paper_count": 0, "embedding_count": 0, "clustering_cache_count": 0},
                    ):
                        client.download(
                            conference="neurips",
                            year=2024,
                            tag="neurips-2024_my-model_0.5.0",
                            embedding_model="my-model",
                        )

        # pull() must have been called with the resolved tag (0.4.1), not the original (0.5.0)
        pull_target = mock_pull.call_args.kwargs.get("target") or mock_pull.call_args.args[0]
        assert "0.4.1" in pull_target
        assert "0.5.0" not in pull_target

        # _get_manifest_embedding_model must also have been called with the resolved tag
        manifest_target = mock_manifest.call_args.args[0]
        assert "0.4.1" in manifest_target
        assert "0.5.0" not in manifest_target

    def test_download_raises_mismatch_from_manifest_before_pull(self, tmp_path):
        """download() raises EmbeddingModelMismatchError from manifest labels BEFORE pulling any data."""
        set_test_db(tmp_path / "target.db")

        with patch("oras.client.OrasClient"):
            client = RegistryClient("ghcr.io/thawn/abstracts-data", token="token")

        mock_pull = MagicMock(return_value=[])
        with patch.object(client, "_get_manifest_embedding_model", return_value="artifact-model-b"):
            with patch.object(client._client, "pull", mock_pull):
                with pytest.raises(EmbeddingModelMismatchError) as exc_info:
                    client.download(
                        conference="neurips",
                        year=2024,
                        tag="neurips-2024_model-a",
                        embedding_model="configured-model-a",
                    )

        # pull() must NOT have been called — mismatch detected from manifest before download
        mock_pull.assert_not_called()
        assert exc_info.value.local_model == "configured-model-a"
        assert exc_info.value.remote_model == "artifact-model-b"

    def test_download_raises_mismatch_when_artifact_model_differs(self, tmp_path):
        """download() raises EmbeddingModelMismatchError when artifact embedding model differs from configured."""
        set_test_db(tmp_path / "target.db")

        with patch("oras.client.OrasClient"):
            client = RegistryClient("ghcr.io/thawn/abstracts-data", token="token")

        with patch.object(client, "_get_manifest_embedding_model", return_value="artifact-model-b"):
            with pytest.raises(EmbeddingModelMismatchError) as exc_info:
                client.download(
                    conference="neurips",
                    year=2024,
                    tag="neurips-2024_model-a",
                    embedding_model="configured-model-a",
                )

        assert exc_info.value.local_model == "configured-model-a"
        assert exc_info.value.remote_model == "artifact-model-b"

    def test_download_ignore_mismatch_does_not_raise(self, tmp_path):
        """download() does not raise when ignore_embedding_model_mismatch=True and manifest model differs."""
        set_test_db(tmp_path / "target.db")

        paper_db_path = tmp_path / "papers-2024.db"
        paper_db_path.touch()
        embeddings_path = tmp_path / "embeddings-2024.json"
        embeddings_path.write_text(json.dumps({"ids": [], "documents": [], "metadatas": [], "embeddings": []}))
        cache_path = _make_clustering_cache_file(tmp_path / "clustering-2024.json")

        pulled_files = [str(paper_db_path), str(embeddings_path), str(cache_path)]

        with patch("oras.client.OrasClient"):
            client = RegistryClient("ghcr.io/thawn/abstracts-data", token="token")

        with patch.object(client, "_get_manifest_embedding_model", return_value="artifact-model-b"):
            with patch.object(client._client, "pull", return_value=pulled_files):
                with patch.object(
                    client,
                    "_import_year",
                    return_value={"paper_count": 0, "embedding_count": 0, "clustering_cache_count": 0},
                ):
                    result = client.download(
                        conference="neurips",
                        year=2024,
                        tag="neurips-2024_model-a",
                        embedding_model="configured-model-a",
                        ignore_embedding_model_mismatch=True,
                    )

        assert result["paper_count"] == 0

    def test_download_no_mismatch_check_when_no_manifest_model(self, tmp_path):
        """download() skips model check when manifest has no embedding model label (legacy artifact)."""
        set_test_db(tmp_path / "target.db")

        paper_db_path = tmp_path / "papers-2024.db"
        paper_db_path.touch()
        embeddings_path = tmp_path / "embeddings-2024.json"
        embeddings_path.write_text(json.dumps({"ids": [], "documents": [], "metadatas": [], "embeddings": []}))
        cache_path = _make_clustering_cache_file(tmp_path / "clustering-2024.json")

        pulled_files = [str(paper_db_path), str(embeddings_path), str(cache_path)]

        with patch("oras.client.OrasClient"):
            client = RegistryClient("ghcr.io/thawn/abstracts-data", token="token")

        with patch.object(client, "_get_manifest_embedding_model", return_value=None):
            with patch.object(client._client, "pull", return_value=pulled_files):
                with patch.object(
                    client,
                    "_import_year",
                    return_value={"paper_count": 0, "embedding_count": 0, "clustering_cache_count": 0},
                ):
                    # Should not raise even though configured model differs from artifact (no manifest model label)
                    result = client.download(
                        conference="neurips",
                        year=2024,
                        tag="neurips-2024_model-a",
                        embedding_model="configured-model-a",
                    )

        assert result["paper_count"] == 0


# ---------------------------------------------------------------------------
# Tests for _parse_version_from_tag
# ---------------------------------------------------------------------------


class TestParseVersionFromTag:
    """Tests for the _parse_version_from_tag helper."""

    def test_simple_semver(self):
        from abstracts_explorer.oci_registry import _parse_version_from_tag
        from packaging.version import Version

        assert _parse_version_from_tag("neurips-2024_model_0.4.1") == Version("0.4.1")

    def test_conference_only_tag(self):
        from abstracts_explorer.oci_registry import _parse_version_from_tag
        from packaging.version import Version

        assert _parse_version_from_tag("neurips_text-embedding-ada-002_1.0.0") == Version("1.0.0")

    def test_no_underscore_returns_none(self):
        from abstracts_explorer.oci_registry import _parse_version_from_tag

        assert _parse_version_from_tag("neurips-2024") is None

    def test_invalid_version_returns_none(self):
        from abstracts_explorer.oci_registry import _parse_version_from_tag

        assert _parse_version_from_tag("neurips-2024_model_not-a-version") is None

    def test_dev_version(self):
        from abstracts_explorer.oci_registry import _parse_version_from_tag
        from packaging.version import Version

        result = _parse_version_from_tag("neurips_model_0.4.1.dev2")
        assert result == Version("0.4.1.dev2")

    def test_dev_version_with_local_segment_sanitized(self):
        """OCI-sanitized dev+local versions ('+' replaced with '-') must round-trip correctly."""
        from abstracts_explorer.oci_registry import _parse_version_from_tag
        from packaging.version import Version

        # "0.4.6.dev16+g7005b7837" is sanitized to "0.4.6.dev16-g7005b7837" in OCI tags.
        result = _parse_version_from_tag("ml4ps-neurips-2022_alias-qwen3-8b-embeddings_0.4.6.dev16-g7005b7837")
        assert result == Version("0.4.6.dev16+g7005b7837")

    def test_dev_version_local_segment_compares_below_release(self):
        """Sanitized dev+local versions must compare as < the corresponding release."""
        from abstracts_explorer.oci_registry import _parse_version_from_tag
        from packaging.version import Version

        v = _parse_version_from_tag("ml4ps-neurips-2022_model_0.4.6.dev16-g7005b7837")
        assert v is not None
        assert v < Version("0.5.0")  # must be picked up by --below-version 0.5.0

    def test_model_with_underscores(self):
        from abstracts_explorer.oci_registry import _parse_version_from_tag
        from packaging.version import Version

        # Version is always the *last* _-separated component
        result = _parse_version_from_tag("neurips-2024_text_embedding_ada_002_0.3.0")
        assert result == Version("0.3.0")


# ---------------------------------------------------------------------------
# Tests for RegistryClient.delete_old_versions
# ---------------------------------------------------------------------------


def _make_pkg_version(version_id, tags):
    """Build a minimal GitHub Packages API version entry."""
    return {"id": version_id, "name": f"sha256:abc{version_id}", "metadata": {"container": {"tags": tags}}}


class TestDeleteOldVersions:
    """Tests for RegistryClient.delete_old_versions."""

    def _make_client(self):
        with patch("oras.client.OrasClient"):
            return RegistryClient("ghcr.io/thawn/abstracts-data", token="test-token")

    def test_deletes_versions_below_threshold(self):
        client = self._make_client()
        pkg_versions = [
            _make_pkg_version(1, ["neurips-2024_model_0.3.0"]),
            _make_pkg_version(2, ["neurips-2024_model_0.4.0"]),
            _make_pkg_version(3, ["neurips-2024_model_0.5.0"]),
        ]
        with patch.object(client, "_list_github_package_versions", return_value=pkg_versions):
            with patch.object(client, "_delete_github_package_version") as mock_delete:
                deleted = client.delete_old_versions(below_version="0.4.0")

        assert len(deleted) == 1
        assert deleted[0]["version_id"] == 1
        mock_delete.assert_called_once_with("thawn", "abstracts-data", 1)

    def test_dry_run_does_not_delete(self):
        client = self._make_client()
        pkg_versions = [
            _make_pkg_version(1, ["neurips-2024_model_0.3.0"]),
            _make_pkg_version(2, ["neurips-2024_model_0.5.0"]),
        ]
        with patch.object(client, "_list_github_package_versions", return_value=pkg_versions):
            with patch.object(client, "_delete_github_package_version") as mock_delete:
                deleted = client.delete_old_versions(below_version="0.4.0", dry_run=True)

        assert len(deleted) == 1
        mock_delete.assert_not_called()

    def test_conference_filter_limits_scope(self):
        client = self._make_client()
        pkg_versions = [
            _make_pkg_version(1, ["neurips-2024_model_0.3.0"]),
            _make_pkg_version(2, ["iclr-2024_model_0.3.0"]),
        ]
        with patch.object(client, "_list_github_package_versions", return_value=pkg_versions):
            with patch.object(client, "_delete_github_package_version") as mock_delete:
                deleted = client.delete_old_versions(below_version="0.4.0", conference="neurips")

        assert len(deleted) == 1
        assert deleted[0]["version_id"] == 1
        mock_delete.assert_called_once_with("thawn", "abstracts-data", 1)

    def test_untagged_versions_skipped(self):
        client = self._make_client()
        pkg_versions = [
            _make_pkg_version(1, []),  # untagged
            _make_pkg_version(2, ["neurips-2024_model_0.3.0"]),
        ]
        with patch.object(client, "_list_github_package_versions", return_value=pkg_versions):
            with patch.object(client, "_delete_github_package_version") as mock_del:
                deleted = client.delete_old_versions(below_version="0.4.0")

        # Only version 2 should be deleted; version 1 is untagged
        assert len(deleted) == 1
        assert deleted[0]["version_id"] == 2
        mock_del.assert_called_once_with("thawn", "abstracts-data", 2)

    def test_no_matching_versions_returns_empty(self):
        client = self._make_client()
        pkg_versions = [
            _make_pkg_version(1, ["neurips-2024_model_0.5.0"]),
        ]
        with patch.object(client, "_list_github_package_versions", return_value=pkg_versions):
            with patch.object(client, "_delete_github_package_version") as mock_delete:
                deleted = client.delete_old_versions(below_version="0.4.0")

        assert deleted == []
        mock_delete.assert_not_called()

    def test_invalid_below_version_raises_value_error(self):
        client = self._make_client()
        with pytest.raises(ValueError, match="Invalid version"):
            client.delete_old_versions(below_version="not-a-version")

    def test_progress_callback_called(self):
        client = self._make_client()
        messages = []
        pkg_versions = [_make_pkg_version(1, ["neurips-2024_model_0.3.0"])]
        with patch.object(client, "_list_github_package_versions", return_value=pkg_versions):
            with patch.object(client, "_delete_github_package_version"):
                client.delete_old_versions(
                    below_version="0.4.0",
                    progress_callback=messages.append,
                )
        assert any("Fetching" in m for m in messages)
        assert any("Done" in m for m in messages)

    def test_non_ghcr_registry_raises(self):
        with patch("oras.client.OrasClient"):
            client = RegistryClient("docker.io/thawn/abstracts-data", token="tok")
        with pytest.raises(RegistryError, match="ghcr.io"):
            client.delete_old_versions(below_version="0.4.0")

    def test_conference_level_tags_matched(self):
        """Conference-level tags (no year suffix) should also be matched."""
        client = self._make_client()
        pkg_versions = [
            _make_pkg_version(1, ["neurips_model_0.3.0"]),  # conference-level tag
        ]
        with patch.object(client, "_list_github_package_versions", return_value=pkg_versions):
            with patch.object(client, "_delete_github_package_version") as mock_delete:
                deleted = client.delete_old_versions(below_version="0.4.0")

        assert len(deleted) == 1
        mock_delete.assert_called_once()

    def test_tags_with_unparseable_version_skipped(self):
        """Tags without a valid version component are ignored (not deleted)."""
        client = self._make_client()
        pkg_versions = [
            _make_pkg_version(1, ["neurips-2024"]),  # no model/version suffix
            _make_pkg_version(2, ["neurips-2024_model_0.3.0"]),
        ]
        with patch.object(client, "_list_github_package_versions", return_value=pkg_versions):
            with patch.object(client, "_delete_github_package_version") as mock_del:
                deleted = client.delete_old_versions(below_version="0.4.0")

        # Only version 2 has a parseable version < 0.4.0
        assert len(deleted) == 1
        assert deleted[0]["version_id"] == 2
        mock_del.assert_called_once_with("thawn", "abstracts-data", 2)


def _safe_data_manifest():
    """Return a minimal valid abstracts-explorer ORAS manifest."""
    return {
        "mediaType": "application/vnd.oci.image.manifest.v1+json",
        "annotations": {
            "com.abstracts-explorer.conference": "neurips",
            "com.abstracts-explorer.version": "0.4.0",
        },
    }


class TestDeleteUntaggedVersions:
    """Tests for the ``include_untagged`` option of ``delete_old_versions``."""

    def _make_client(self):
        with patch("oras.client.OrasClient"):
            return RegistryClient("ghcr.io/thawn/abstracts-data", token="test-token")

    def test_include_untagged_deletes_untagged_and_old(self):
        client = self._make_client()
        client._client.get_manifest.return_value = _safe_data_manifest()
        pkg_versions = [
            _make_pkg_version(1, []),
            _make_pkg_version(2, ["neurips-2024_model_0.3.0"]),
        ]
        with patch.object(client, "_list_github_package_versions", return_value=pkg_versions):
            with patch.object(client, "_delete_github_package_version") as mock_delete:
                deleted = client.delete_old_versions(below_version="0.4.0", include_untagged=True)

        deleted_ids = {entry["version_id"] for entry in deleted}
        assert deleted_ids == {1, 2}
        deleted_calls = {call.args for call in mock_delete.call_args_list}
        assert deleted_calls == {
            ("thawn", "abstracts-data", 1),
            ("thawn", "abstracts-data", 2),
        }

    def test_untagged_only_ignores_tagged_versions(self):
        client = self._make_client()
        client._client.get_manifest.return_value = _safe_data_manifest()
        pkg_versions = [
            _make_pkg_version(1, []),
            _make_pkg_version(2, ["neurips-2024_model_0.3.0"]),
        ]
        with patch.object(client, "_list_github_package_versions", return_value=pkg_versions):
            with patch.object(client, "_delete_github_package_version") as mock_delete:
                deleted = client.delete_old_versions(include_untagged=True)

        assert [entry["version_id"] for entry in deleted] == [1]
        assert deleted[0]["tags"] == []
        assert deleted[0]["digest"] == "sha256:abc1"
        mock_delete.assert_called_once_with("thawn", "abstracts-data", 1)

    def test_untagged_dry_run_verifies_but_does_not_delete(self):
        client = self._make_client()
        client._client.get_manifest.return_value = _safe_data_manifest()
        pkg_versions = [_make_pkg_version(1, [])]
        with patch.object(client, "_list_github_package_versions", return_value=pkg_versions):
            with patch.object(client, "_delete_github_package_version") as mock_delete:
                deleted = client.delete_old_versions(include_untagged=True, dry_run=True)

        assert len(deleted) == 1
        mock_delete.assert_not_called()
        client._client.get_manifest.assert_called_once()

    def test_untagged_index_manifest_is_skipped(self):
        client = self._make_client()
        client._client.get_manifest.return_value = {
            "mediaType": "application/vnd.oci.image.index.v1+json",
            "manifests": [{"digest": "sha256:child"}],
        }
        pkg_versions = [_make_pkg_version(1, [])]
        with patch.object(client, "_list_github_package_versions", return_value=pkg_versions):
            with patch.object(client, "_delete_github_package_version") as mock_delete:
                deleted = client.delete_old_versions(include_untagged=True)

        assert deleted == []
        mock_delete.assert_not_called()

    def test_untagged_attestation_is_skipped(self):
        client = self._make_client()
        manifest = _safe_data_manifest()
        manifest["subject"] = {"digest": "sha256:target"}
        client._client.get_manifest.return_value = manifest
        pkg_versions = [_make_pkg_version(1, [])]
        with patch.object(client, "_list_github_package_versions", return_value=pkg_versions):
            with patch.object(client, "_delete_github_package_version") as mock_delete:
                deleted = client.delete_old_versions(include_untagged=True)

        assert deleted == []
        mock_delete.assert_not_called()

    def test_untagged_without_data_annotations_is_skipped(self):
        client = self._make_client()
        client._client.get_manifest.return_value = {
            "mediaType": "application/vnd.oci.image.manifest.v1+json",
            "annotations": {"org.opencontainers.image.title": "unknown"},
        }
        pkg_versions = [_make_pkg_version(1, [])]
        with patch.object(client, "_list_github_package_versions", return_value=pkg_versions):
            with patch.object(client, "_delete_github_package_version") as mock_delete:
                deleted = client.delete_old_versions(include_untagged=True)

        assert deleted == []
        mock_delete.assert_not_called()

    def test_untagged_manifest_fetch_failure_is_skipped(self):
        client = self._make_client()
        client._client.get_manifest.side_effect = Exception("network error")
        pkg_versions = [_make_pkg_version(1, [])]
        with patch.object(client, "_list_github_package_versions", return_value=pkg_versions):
            with patch.object(client, "_delete_github_package_version") as mock_delete:
                deleted = client.delete_old_versions(include_untagged=True)

        assert deleted == []
        mock_delete.assert_not_called()

    def test_untagged_version_tagged_since_listing_is_skipped(self):
        client = self._make_client()
        client._client.get_manifest.return_value = _safe_data_manifest()
        initial = [_make_pkg_version(1, [])]
        fresh = [_make_pkg_version(1, ["neurips-2024_model_0.5.0"])]
        with patch.object(client, "_list_github_package_versions", side_effect=[initial, fresh]):
            with patch.object(client, "_delete_github_package_version") as mock_delete:
                deleted = client.delete_old_versions(include_untagged=True)

        assert deleted == []
        mock_delete.assert_not_called()

    def test_include_untagged_with_conference_raises(self):
        client = self._make_client()
        with pytest.raises(ValueError, match="conference"):
            client.delete_old_versions(below_version="0.4.0", conference="neurips", include_untagged=True)

    def test_neither_below_version_nor_untagged_raises(self):
        client = self._make_client()
        with pytest.raises(ValueError, match="below_version"):
            client.delete_old_versions()


# ---------------------------------------------------------------------------
# Tests for registry_delete_command (CLI)
# ---------------------------------------------------------------------------


class TestRegistryDeleteCommand:
    """Tests for the registry_delete_command CLI function."""

    def test_delete_success(self, capsys):
        from abstracts_explorer.cli import registry_delete_command

        args = argparse.Namespace(
            repository="ghcr.io/thawn/abstracts-data",
            token="test-token",
            below_version="0.4.0",
            conference=None,
            dry_run=False,
            yes=True,
        )
        deleted_entries = [
            {"version_id": 1, "tags": ["neurips-2024_model_0.3.0"], "version": "0.3.0"},
        ]
        with patch("abstracts_explorer.oci_registry.RegistryClient") as MockClient:
            mock_instance = MockClient.return_value
            mock_instance.delete_old_versions.return_value = deleted_entries

            result = registry_delete_command(args)

        assert result == 0
        captured = capsys.readouterr()
        assert "Done" in captured.out
        assert "1" in captured.out

    def test_dry_run_shows_preview(self, capsys):
        from abstracts_explorer.cli import registry_delete_command

        args = argparse.Namespace(
            repository="ghcr.io/thawn/abstracts-data",
            token="test-token",
            below_version="0.4.0",
            conference=None,
            dry_run=True,
            yes=True,
        )
        with patch("abstracts_explorer.oci_registry.RegistryClient") as MockClient:
            mock_instance = MockClient.return_value
            mock_instance.delete_old_versions.return_value = []

            result = registry_delete_command(args)

        assert result == 0
        # dry_run=True was forwarded to the method
        mock_instance.delete_old_versions.assert_called_once()
        call_kwargs = mock_instance.delete_old_versions.call_args
        assert call_kwargs.kwargs.get("dry_run") is True

    def test_no_repository_returns_error(self, capsys, monkeypatch):
        from abstracts_explorer.cli import registry_delete_command

        monkeypatch.setenv("REGISTRY_REPOSITORY", "")
        mock_cfg = MagicMock()
        mock_cfg.registry_repository = None
        mock_cfg.github_token = "some-token"
        args = argparse.Namespace(
            repository=None,
            token="test-token",
            below_version="0.4.0",
            conference=None,
            dry_run=False,
            yes=True,
        )
        with patch("abstracts_explorer.cli._common.get_config", return_value=mock_cfg):
            # Override repository to None (mock_cfg.registry_repository is None)
            args.repository = None
            mock_cfg.registry_repository = None
            result = registry_delete_command(args)
        assert result == 1
        assert "Repository not specified" in capsys.readouterr().err

    def test_no_token_returns_error(self, capsys, monkeypatch):
        from abstracts_explorer.cli import registry_delete_command

        monkeypatch.setenv("GITHUB_TOKEN", "")
        # Also mock get_config so it cannot find a token from the environment
        mock_cfg = MagicMock()
        mock_cfg.registry_repository = None
        mock_cfg.github_token = ""
        args = argparse.Namespace(
            repository="ghcr.io/thawn/abstracts-data",
            token=None,
            below_version="0.4.0",
            conference=None,
            dry_run=False,
            yes=True,
        )
        with patch("abstracts_explorer.cli._common.get_config", return_value=mock_cfg):
            result = registry_delete_command(args)
        assert result == 1
        assert "Authentication token" in capsys.readouterr().err

    def test_untagged_only_success(self, capsys):
        from abstracts_explorer.cli import registry_delete_command

        args = argparse.Namespace(
            repository="ghcr.io/thawn/abstracts-data",
            token="test-token",
            below_version=None,
            conference=None,
            untagged=True,
            dry_run=False,
            yes=True,
        )
        deleted_entries = [{"version_id": 1, "tags": [], "version": None, "digest": "sha256:abc"}]
        with patch("abstracts_explorer.oci_registry.RegistryClient") as MockClient:
            mock_instance = MockClient.return_value
            mock_instance.delete_old_versions.return_value = deleted_entries

            result = registry_delete_command(args)

        assert result == 0
        call_kwargs = mock_instance.delete_old_versions.call_args.kwargs
        assert call_kwargs.get("include_untagged") is True
        assert call_kwargs.get("below_version") is None
        assert "untagged" in capsys.readouterr().out.lower()

    def test_untagged_with_conference_returns_error(self, capsys):
        from abstracts_explorer.cli import registry_delete_command

        args = argparse.Namespace(
            repository="ghcr.io/thawn/abstracts-data",
            token="test-token",
            below_version=None,
            conference="neurips",
            untagged=True,
            dry_run=False,
            yes=True,
        )
        result = registry_delete_command(args)

        assert result == 1
        assert "cannot be combined" in capsys.readouterr().err

    def test_no_threshold_returns_error(self, capsys):
        from abstracts_explorer.cli import registry_delete_command

        args = argparse.Namespace(
            repository="ghcr.io/thawn/abstracts-data",
            token="test-token",
            below_version=None,
            conference=None,
            untagged=False,
            dry_run=False,
            yes=True,
        )
        result = registry_delete_command(args)

        assert result == 1
        assert "Specify" in capsys.readouterr().err

    def test_invalid_version_returns_error(self, capsys):
        from abstracts_explorer.cli import registry_delete_command

        args = argparse.Namespace(
            repository="ghcr.io/thawn/abstracts-data",
            token="test-token",
            below_version="not-a-version",
            conference=None,
            dry_run=False,
            yes=True,
        )
        with patch("abstracts_explorer.oci_registry.RegistryClient") as MockClient:
            mock_instance = MockClient.return_value
            mock_instance.delete_old_versions.side_effect = ValueError("Invalid version")

            result = registry_delete_command(args)

        assert result == 1
        assert "Invalid version" in capsys.readouterr().err

    def test_registry_error_returns_error(self, capsys):
        from abstracts_explorer.cli import registry_delete_command

        args = argparse.Namespace(
            repository="ghcr.io/thawn/abstracts-data",
            token="test-token",
            below_version="0.4.0",
            conference=None,
            dry_run=False,
            yes=True,
        )
        with patch("abstracts_explorer.oci_registry.RegistryClient") as MockClient:
            mock_instance = MockClient.return_value
            mock_instance.delete_old_versions.side_effect = RegistryError("API failure")

            result = registry_delete_command(args)

        assert result == 1
        assert "Registry error" in capsys.readouterr().err

    def test_main_dispatch_registry_delete(self):
        """Main dispatches to registry delete command."""
        from abstracts_explorer.cli import main

        with patch(
            "sys.argv",
            [
                "abstracts-explorer",
                "registry",
                "delete",
                "-r",
                "ghcr.io/o/r",
                "--token",
                "tok",
                "--below-version",
                "0.4.0",
                "--yes",
            ],
        ):
            with patch("abstracts_explorer.cli.main.registry_delete_command", return_value=0) as mock_cmd:
                result = main()

        assert result == 0
        mock_cmd.assert_called_once()


# ---------------------------------------------------------------------------
# Tests for incremental summary update / retag
# ---------------------------------------------------------------------------


def _layer(digest, title):
    """Build a minimal OCI layer descriptor."""
    return {
        "mediaType": "application/octet-stream",
        "digest": digest,
        "size": 10,
        "annotations": {"org.opencontainers.image.title": title},
    }


def _manifest(layers, paper=0, embedding=0, years=None):
    """Build a minimal manifest dict with abstracts-explorer annotations."""
    annotations = {
        "com.abstracts-explorer.paper-count": str(paper),
        "com.abstracts-explorer.embedding-count": str(embedding),
        "com.abstracts-explorer.embedding-model": "model",
    }
    if years is not None:
        annotations["com.abstracts-explorer.years"] = ",".join(str(y) for y in years)
    return {"layers": layers, "annotations": annotations}


class _SummaryClientMixin:
    def _make_client(self, model="model"):
        with patch("oras.client.OrasClient"):
            client = RegistryClient("ghcr.io/thawn/abstracts-data", token="test-token")
        client._get_embedding_model_database = Mock(return_value=model)
        return client


class TestUpdateConferenceImage(_SummaryClientMixin):
    """Tests for RegistryClient.update_conference_image."""

    def test_reuses_year_layers_and_sums_counts(self):
        client = self._make_client()
        tags = ["neurips-2024_model_0.3.0", "neurips-2025_model_0.4.0"]
        manifests = {
            "ghcr.io/thawn/abstracts-data:neurips-2024_model_0.3.0": _manifest(
                [_layer("sha256:a", "papers-2024.db")], paper=10, embedding=11
            ),
            "ghcr.io/thawn/abstracts-data:neurips-2025_model_0.4.0": _manifest(
                [_layer("sha256:b", "papers-2025.db")], paper=5, embedding=6
            ),
        }
        client._client.get_manifest.side_effect = lambda target: manifests[target]

        with (
            patch.object(client, "list_tags", return_value=tags),
            patch.object(client, "_push_manifest_only") as push,
        ):
            summary = client.update_conference_image("neurips", years=[2024, 2025])

        tag, layers, annotations, config, _ = push.call_args.args
        assert tag == _build_tag("neurips", None, embedding_model="model")
        assert [layer["digest"] for layer in layers] == ["sha256:a", "sha256:b"]
        assert annotations["com.abstracts-explorer.years"] == "2024,2025"
        assert config["years"] == [2024, 2025]
        assert summary["paper_count"] == 15
        assert summary["embedding_count"] == 17
        assert summary["year_tags"] == tags

    def test_missing_year_raises(self):
        client = self._make_client()
        client._client.get_manifest.return_value = _manifest([_layer("sha256:a", "papers-2024.db")])
        with patch.object(client, "list_tags", return_value=["neurips-2024_model_0.3.0"]):
            with pytest.raises(RegistryError, match="2025"):
                client.update_conference_image("neurips", years=[2024, 2025])

    def test_uses_newest_year_tag_version(self):
        client = self._make_client()
        tags = ["neurips-2024_model_0.3.0", "neurips-2024_model_0.5.0"]
        client._client.get_manifest.return_value = _manifest([_layer("sha256:new", "papers-2024.db")])

        with (
            patch.object(client, "list_tags", return_value=tags),
            patch.object(client, "_push_manifest_only") as push,
        ):
            client.update_conference_image("neurips", years=[2024])

        _, layers, _, _, _ = push.call_args.args
        assert layers[0]["digest"] == "sha256:new"
        client._client.get_manifest.assert_called_once_with("ghcr.io/thawn/abstracts-data:neurips-2024_model_0.5.0")

    def test_defaults_to_local_years(self):
        client = self._make_client()
        client._client.get_manifest.return_value = _manifest([_layer("sha256:a", "papers-2024.db")])

        with (
            patch.object(client, "_get_years_for_conference", return_value=[2024]),
            patch.object(client, "list_tags", return_value=["neurips-2024_model_0.3.0"]),
            patch.object(client, "_push_manifest_only") as push,
        ):
            summary = client.update_conference_image("neurips")

        assert summary["years"] == [2024]
        push.assert_called_once()


class TestRetagConference(_SummaryClientMixin):
    """Tests for RegistryClient.retag_conference."""

    def test_retags_old_version_without_data_upload(self):
        client = self._make_client()
        old_tag = "neurips-2024_model_0.3.0"
        client._client.get_manifest.return_value = _manifest([_layer("sha256:a", "papers-2024.db")])

        with (
            patch.object(client, "list_tags", return_value=[old_tag]),
            patch.object(client, "_push_manifest_only") as push,
            patch.object(client, "update_conference_image", return_value={"tag": "summary"}) as update,
        ):
            summary = client.retag_conference("neurips")

        new_tag = _build_tag("neurips", 2024, embedding_model="model")
        assert push.call_args.args[0] == new_tag
        assert push.call_args.args[1][0]["digest"] == "sha256:a"
        update.assert_called_once()
        assert summary["year_tags"] == [new_tag]

    def test_skips_when_already_current_version(self):
        client = self._make_client()
        current_tag = _build_tag("neurips", 2024, embedding_model="model")
        client._client.get_manifest.return_value = _manifest([_layer("sha256:a", "papers-2024.db")])

        with (
            patch.object(client, "list_tags", return_value=[current_tag]),
            patch.object(client, "_push_manifest_only") as push,
            patch.object(client, "update_conference_image", return_value={"tag": "summary"}),
        ):
            client.retag_conference("neurips")

        push.assert_not_called()

    def test_no_artifacts_raises(self):
        client = self._make_client()
        with patch.object(client, "list_tags", return_value=["other_model_1.0.0"]):
            with pytest.raises(RegistryError, match="No year artifacts"):
                client.retag_conference("neurips")

    def test_push_manifest_only_uploads_only_config_and_manifest(self):
        client = self._make_client()
        client._client.get_container.return_value = Mock()
        client._client.upload_blob.return_value = Mock(status_code=201)
        client._client.upload_manifest.return_value = Mock(status_code=201)
        layers = [_layer("sha256:a", "papers-2024.db")]

        client._push_manifest_only("neurips_model_x", layers, {"k": "v"}, {"c": 1}, lambda _msg: None)

        client._client.upload_blob.assert_called_once()
        client._client.upload_manifest.assert_called_once()
        manifest = client._client.upload_manifest.call_args.args[0]
        assert manifest["layers"] == layers
        assert manifest["annotations"] == {"k": "v"}


class TestRetagLatest(_SummaryClientMixin):
    """Tests for RegistryClient.retag_latest."""

    def test_retags_latest_per_base_across_conferences(self):
        client = self._make_client()
        tags = [
            "neurips-2024_model_0.3.0",
            "neurips-2024_model_0.5.0",
            "neurips_model_0.3.0",
            "iclr-2025_other_0.1.0",
        ]
        with (
            patch.object(client, "list_tags", return_value=tags),
            patch.object(client, "_retag_manifest") as retag,
        ):
            result = client.retag_latest(version="9.9.9")

        targets = sorted(call.args[1] for call in retag.call_args_list)
        assert targets == sorted(
            [
                "neurips-2024_model_9.9.9",
                "neurips_model_9.9.9",
                "iclr-2025_other_9.9.9",
            ]
        )
        sources = sorted(call.args[0] for call in retag.call_args_list)
        assert sources == sorted(
            [
                "neurips-2024_model_0.5.0",
                "neurips_model_0.3.0",
                "iclr-2025_other_0.1.0",
            ]
        )
        assert result["version"] == "9.9.9"
        assert result["dry_run"] is False
        assert [entry["action"] for entry in result["entries"]].count("retagged") == 3

    def test_skips_existing_target_without_force(self):
        client = self._make_client()
        tags = ["neurips_model_2.0.0", "neurips_model_1.0.0"]
        with (
            patch.object(client, "list_tags", return_value=tags),
            patch.object(client, "_retag_manifest") as retag,
        ):
            result = client.retag_latest(version="1.0.0")

        retag.assert_not_called()
        assert result["entries"][0]["action"] == "skipped-exists"
        assert result["entries"][0]["source_tag"] == "neurips_model_2.0.0"
        assert result["entries"][0]["target_tag"] == "neurips_model_1.0.0"

    def test_force_retags_existing_target(self):
        client = self._make_client()
        tags = ["neurips_model_2.0.0", "neurips_model_1.0.0"]
        with (
            patch.object(client, "list_tags", return_value=tags),
            patch.object(client, "_retag_manifest") as retag,
        ):
            result = client.retag_latest(version="1.0.0", force=True)

        retag.assert_called_once()
        assert retag.call_args.args[0] == "neurips_model_2.0.0"
        assert retag.call_args.args[1] == "neurips_model_1.0.0"
        assert result["entries"][0]["action"] == "retagged"

    def test_dry_run_does_not_push(self):
        client = self._make_client()
        with (
            patch.object(client, "list_tags", return_value=["neurips_model_0.3.0"]),
            patch.object(client, "_retag_manifest") as retag,
        ):
            result = client.retag_latest(version="9.9.9", dry_run=True)

        retag.assert_not_called()
        assert result["dry_run"] is True
        assert result["entries"][0]["action"] == "would-retag"

    def test_conference_filter_limits_scope(self):
        client = self._make_client()
        tags = ["neurips_model_0.3.0", "iclr_model_0.3.0"]
        with (
            patch.object(client, "list_tags", return_value=tags),
            patch.object(client, "_retag_manifest") as retag,
        ):
            client.retag_latest(conference="neurips", version="9.9.9")

        retag.assert_called_once()
        assert retag.call_args.args[0] == "neurips_model_0.3.0"

    def test_year_filter_limits_scope(self):
        client = self._make_client()
        tags = ["neurips-2024_model_0.3.0", "neurips-2025_model_0.3.0"]
        with (
            patch.object(client, "list_tags", return_value=tags),
            patch.object(client, "_retag_manifest") as retag,
        ):
            client.retag_latest(conference="neurips", year=2024, version="9.9.9")

        retag.assert_called_once()
        assert retag.call_args.args[0] == "neurips-2024_model_0.3.0"

    def test_year_without_conference_raises(self):
        client = self._make_client()
        with pytest.raises(RegistryError, match="conference"):
            client.retag_latest(year=2024)

    def test_dev_version_is_sanitized_in_target_tag(self):
        client = self._make_client()
        with (
            patch.object(client, "list_tags", return_value=["neurips_model_0.3.0"]),
            patch.object(client, "_retag_manifest") as retag,
        ):
            client.retag_latest(version="0.4.6.dev16+g7005b7837")

        retag.assert_called_once()
        assert retag.call_args.args[1] == "neurips_model_0.4.6.dev16-g7005b7837"

    def test_ignores_unparseable_tags(self):
        client = self._make_client()
        tags = ["neurips-2024", "neurips_model_0.3.0"]
        with (
            patch.object(client, "list_tags", return_value=tags),
            patch.object(client, "_retag_manifest") as retag,
        ):
            client.retag_latest(version="9.9.9")

        retag.assert_called_once()
        assert retag.call_args.args[0] == "neurips_model_0.3.0"

    def test_already_current_version_skipped(self):
        client = self._make_client()
        tag = _build_tag("neurips", 2024, embedding_model="model", version="9.9.9")
        with (
            patch.object(client, "list_tags", return_value=[tag]),
            patch.object(client, "_retag_manifest") as retag,
        ):
            result = client.retag_latest(version="9.9.9")

        retag.assert_not_called()
        assert result["entries"][0]["action"] == "skipped-current"

    def test_retag_manifest_updates_annotations_and_reuses_layers(self):
        client = self._make_client()
        client._client.get_manifest.return_value = _manifest([_layer("sha256:a", "papers-2024.db")])
        client._client.get_container.return_value = "container"
        client._client.upload_manifest.return_value = Mock(status_code=201)

        client._retag_manifest("neurips_model_0.3.0", "neurips_model_9.9.9", "9.9.9", lambda _msg: None)

        client._client.get_manifest.assert_called_once_with("ghcr.io/thawn/abstracts-data:neurips_model_0.3.0")
        client._client.get_container.assert_called_once_with("ghcr.io/thawn/abstracts-data:neurips_model_9.9.9")
        manifest = client._client.upload_manifest.call_args.args[0]
        assert manifest["annotations"]["com.abstracts-explorer.version"] == "9.9.9"
        assert manifest["layers"][0]["digest"] == "sha256:a"

    def test_retag_manifest_rejects_index(self):
        client = self._make_client()
        client._client.get_manifest.return_value = {"manifests": [{"digest": "sha256:child"}]}
        with pytest.raises(RegistryError, match="index"):
            client._retag_manifest("src", "dst", "9.9.9", lambda _msg: None)


class TestRegistryOnlyTagsCommand(_SummaryClientMixin):
    """Tests for ``registry push --only-tags`` and ``registry update-conference-image`` CLI."""

    def _args(self, **overrides):
        base = {
            "repository": "ghcr.io/thawn/abstracts-data",
            "token": "test-token",
            "conference": "all",
            "year": None,
            "tag": None,
            "only_tags": True,
            "dry_run": False,
            "force": False,
        }
        base.update(overrides)
        return argparse.Namespace(**base)

    def _summary(self):
        return {
            "version": "9.9.9",
            "dry_run": False,
            "entries": [
                {
                    "source_tag": "neurips_model_0.3.0",
                    "target_tag": "neurips_model_9.9.9",
                    "source_version": "0.3.0",
                    "action": "retagged",
                }
            ],
        }

    def test_only_tags_calls_retag_latest_for_all_conferences(self, capsys):
        from abstracts_explorer.cli import registry_upload_command

        with patch("abstracts_explorer.oci_registry.RegistryClient") as MockClient:
            MockClient.return_value.retag_latest.return_value = self._summary()
            result = registry_upload_command(self._args())

        assert result == 0
        MockClient.return_value.retag_latest.assert_called_once()
        assert MockClient.return_value.retag_latest.call_args.kwargs["conference"] is None
        out = capsys.readouterr().out
        assert "Re-tag complete" in out
        assert "neurips_model_0.3.0 -> neurips_model_9.9.9" in out

    def test_only_tags_passes_filters_and_flags(self, capsys):
        from abstracts_explorer.cli import registry_upload_command

        with patch("abstracts_explorer.oci_registry.RegistryClient") as MockClient:
            MockClient.return_value.retag_latest.return_value = self._summary()
            result = registry_upload_command(self._args(conference="neurips", year=2024, dry_run=True, force=True))

        assert result == 0
        kwargs = MockClient.return_value.retag_latest.call_args.kwargs
        assert kwargs["conference"].casefold() == "neurips"
        assert kwargs["year"] == 2024
        assert kwargs["dry_run"] is True
        assert kwargs["force"] is True

    def test_only_tags_rejects_custom_tag(self, capsys):
        from abstracts_explorer.cli import registry_upload_command

        result = registry_upload_command(self._args(conference="neurips", tag="custom"))

        assert result == 1
        assert "cannot be combined with --tag" in capsys.readouterr().err

    def test_only_tags_rejects_year_without_conference(self, capsys):
        from abstracts_explorer.cli import registry_upload_command

        result = registry_upload_command(self._args(year=2024))

        assert result == 1
        assert "--year requires a specific --conference" in capsys.readouterr().err

    def test_only_tags_registry_error_returns_one(self, capsys):
        from abstracts_explorer.cli import registry_upload_command
        from abstracts_explorer.oci_registry import RegistryError

        with patch("abstracts_explorer.oci_registry.RegistryClient") as MockClient:
            MockClient.return_value.retag_latest.side_effect = RegistryError("boom")
            result = registry_upload_command(self._args())

        assert result == 1
        assert "Registry error: boom" in capsys.readouterr().err

    def test_update_conference_image_command_success(self, capsys):
        from abstracts_explorer.cli import registry_update_conference_image_command

        args = argparse.Namespace(
            repository="ghcr.io/thawn/abstracts-data",
            token="test-token",
            conference="neurips",
            embedding_model=None,
        )
        with patch("abstracts_explorer.oci_registry.RegistryClient") as MockClient:
            MockClient.return_value.update_conference_image.return_value = {
                "tag": "t",
                "years": [2024],
                "paper_count": 1,
                "embedding_count": 1,
            }
            result = registry_update_conference_image_command(args)

        assert result == 0
        assert "Conference image updated!" in capsys.readouterr().out

    def test_update_conference_image_requires_conference(self, capsys):
        from abstracts_explorer.cli import registry_update_conference_image_command

        args = argparse.Namespace(
            repository="ghcr.io/thawn/abstracts-data",
            token="test-token",
            conference=None,
            embedding_model=None,
        )
        result = registry_update_conference_image_command(args)

        assert result == 1
        assert "conference is required" in capsys.readouterr().err


def test_main_dispatch_registry_update_conference_image():
    """Main dispatches to registry update-conference-image."""

    from abstracts_explorer.cli import main

    with patch(
        "sys.argv",
        [
            "abstracts-explorer",
            "registry",
            "update-conference-image",
            "-c",
            "neurips",
            "-r",
            "ghcr.io/o/r",
            "--token",
            "tok",
        ],
    ):
        with patch(
            "abstracts_explorer.cli.main.registry_update_conference_image_command",
            return_value=0,
        ) as mock_cmd:
            result = main()

    assert result == 0
    mock_cmd.assert_called_once()
    assert mock_cmd.call_args.args[0].conference == "neurips"
