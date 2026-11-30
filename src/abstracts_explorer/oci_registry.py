"""
Registry module for uploading and downloading data to/from OCI-compatible container registries.

This module provides functionality to push and pull abstracts-explorer data artifacts
(paper databases, embedding databases, clustering caches) to OCI-compatible registries
such as GitHub Container Registry (ghcr.io).

Artifacts are pushed and pulled using the `oras <https://oras-project.github.io/oras-py/>`_
Python SDK. Each artifact is tagged by conference (e.g. ``neurips``) or by conference
and year (e.g. ``neurips-2024``).  A conference-only tag contains all available years
with each year stored as its own set of OCI layers (paper DB + embeddings +
clustering cache).

Examples
--------
Upload data for a specific year::

    from abstracts_explorer.oci_registry import RegistryClient

    client = RegistryClient(
        repository="ghcr.io/thawn/abstracts-data",
        token="ghp_xxxx",
    )
    client.upload(conference="neurips", year=2024)

Upload all available years for a conference::

    client.upload(conference="neurips")

Download data from the registry::

    client.download(conference="neurips", year=2024)

List available tags::

    tags = client.list_tags()
"""

import json
import logging
import os
import re
import shutil
import sqlite3
import tempfile
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

import requests
from packaging.version import InvalidVersion, Version

from abstracts_explorer._version import __version__
from abstracts_explorer.config import get_config
from abstracts_explorer.utils.hashing import paper_content_hash
from abstracts_explorer.utils.text_utils import strip_nul_bytes

logger = logging.getLogger(__name__)


def _apply_hash_overrides(
    embeddings_data: Dict[str, Any],
    hash_overrides: Optional[Dict[str, str]],
) -> int:
    """
    Rewrite embedding document hashes to match recomputed paper content hashes.

    Parameters
    ----------
    embeddings_data : dict
        Embeddings artifact with ``ids``, ``documents``, and ``embeddings``
        lists.  Modified in place.
    hash_overrides : dict or None
        Mapping of paper UID to the content hash that should be stored as the
        embedding document.  ``None`` or an empty mapping is a no-op.

    Returns
    -------
    int
        Number of document hashes that were rewritten.
    """
    if not hash_overrides:
        return 0

    ids = embeddings_data.get("ids", [])
    documents = embeddings_data.get("documents", [])
    updated = 0
    for index, uid in enumerate(ids):
        new_hash = hash_overrides.get(str(uid))
        if new_hash is not None and index < len(documents):
            documents[index] = new_hash
            updated += 1
    if updated:
        embeddings_data["documents"] = documents
    return updated


def _hash_overrides_from_papers(papers: List[Dict[str, Any]]) -> Dict[str, str]:
    """
    Compute content-hash overrides for papers whose text contains NUL bytes.

    Parameters
    ----------
    papers : list of dict
        Paper dictionaries with ``uid``, ``title``, and ``abstract`` keys.

    Returns
    -------
    dict
        Mapping of ``uid -> recomputed content hash`` for every paper whose
        title or abstract contains a NUL byte.
    """
    overrides: Dict[str, str] = {}
    for paper in papers:
        title = paper.get("title") or ""
        abstract = paper.get("abstract") or ""
        if "\x00" in title or "\x00" in abstract:
            overrides[str(paper["uid"])] = paper_content_hash(
                strip_nul_bytes(title),
                strip_nul_bytes(abstract),
            )
    return overrides


def _make_progress_callback(
    progress_callback: Optional[Callable[[str], None]],
) -> Callable[[str], None]:
    """
    Create a progress callback that also logs each message.

    Parameters
    ----------
    progress_callback : callable, optional
        Function called with status messages.

    Returns
    -------
    callable
        Function that invokes *progress_callback* when provided and logs the
        message at INFO level.
    """

    def _progress(msg: str) -> None:
        if progress_callback:
            progress_callback(msg)
        logger.info(msg)

    return _progress


# Custom media types for abstracts-explorer artifacts
PAPER_DB_MEDIA_TYPE = "application/vnd.abstracts-explorer.paper-db.v1.tar+gzip"
EMBEDDING_DB_MEDIA_TYPE = "application/vnd.abstracts-explorer.embedding-db.v1.tar+gzip"
CLUSTERING_CACHE_MEDIA_TYPE = "application/vnd.abstracts-explorer.clustering-cache.v1.tar+gzip"
CONFIG_MEDIA_TYPE = "application/vnd.abstracts-explorer.config.v1+json"


class RegistryError(Exception):
    """Exception raised for registry operation errors."""

    pass


class EmbeddingModelMismatchError(RegistryError):
    """
    Raised when the embedding model in the local database does not match the model in the downloaded artifact.

    Attributes
    ----------
    local_model : str
        Embedding model currently stored in the local database.
    remote_model : str
        Embedding model used by the downloaded artifact.
    """

    def __init__(self, local_model: str, remote_model: str) -> None:
        self.local_model = local_model
        self.remote_model = remote_model
        super().__init__(
            f"Embedding model mismatch: local database uses '{local_model}' "
            f"but downloaded artifact uses '{remote_model}'. "
            f"Cannot import data created with a different embedding model."
        )


def _sanitize_str_for_oci_tag(value: str) -> str:
    """
    Sanitize a string for use as an OCI tag component.

    The value is lowercased and characters not in ``[a-z0-9._-]`` are
    replaced with ``-``.  OCI tags allow ``[a-zA-Z0-9_.-]``.  In
    particular the ``+`` local-version separator used by PEP 440
    (e.g. ``1.2.3+g1a2b3c4``) is replaced with ``-``.  Consecutive
    hyphens are collapsed and leading/trailing hyphens are stripped.

    Parameters
    ----------
    value : str
        String to sanitize (e.g. a model name or a PEP 440 version).

    Returns
    -------
    str
        Tag-safe string (e.g. ``text-embedding-ada-002`` or
        ``0.1.dev2-g2abcfb2a2``).
    """
    safe = value.lower()
    safe = re.sub(r"[^a-z0-9._-]", "-", safe)
    # Collapse consecutive hyphens
    safe = re.sub(r"-{2,}", "-", safe)
    return safe.strip("-")


def _build_tag(
    conference: str,
    year: Optional[int] = None,
    *,
    embedding_model: str,
    version: Optional[str] = None,
) -> str:
    """
    Build an OCI tag from conference name, embedding model, version and optional year.

    Parameters
    ----------
    conference : str
        Conference name.
    year : int, optional
        Conference year.  When ``None``, the tag contains only the
        conference name (e.g. ``neurips``).
    embedding_model : str
        Embedding model name.  Appended to the tag after a ``_``
        separator (e.g. ``neurips-2024_text-embedding-ada-002_1.0.0``).
    version : str, optional
        abstracts-explorer version string.  When ``None``, the current
        package version (``__version__``) is used.  The version is
        sanitized for OCI tag use and appended after a ``_`` separator
        (e.g. ``neurips-2024_text-embedding-ada-002_0.1.0``).

    Returns
    -------
    str
        Tag string (e.g. ``neurips-2024_text-embedding-ada-002_0.1.0``).
    """
    if version is None:
        version = __version__
    safe_name = conference.lower().replace(" ", "-").replace("/", "-").replace("@", "-")
    if year is not None:
        tag = f"{safe_name}-{year}"
    else:
        tag = safe_name
    tag = f"{tag}_{_sanitize_str_for_oci_tag(embedding_model)}_{_sanitize_str_for_oci_tag(version)}"
    return tag


def _extract_model_from_tag(tag: str) -> str:
    """
    Extract the embedding model component from an OCI tag.

    OCI tags in this project have the format
    ``{conference}[-year]_{model}_{version}``.  The model component may itself
    contain underscores, so it is everything between the first and last
    ``_``-separated components.

    Parameters
    ----------
    tag : str
        OCI tag string (without repository prefix).

    Returns
    -------
    str
        The sanitized model component, or *tag* unchanged when it cannot be
        split into base, model, and version components.
    """
    _, sep, rest = tag.partition("_")
    if not sep or not rest:
        return tag
    model, _, _ = rest.rpartition("_")
    return model or rest


def _parse_version_from_tag(tag: str) -> Optional[Version]:
    """
    Extract and parse the version component from an OCI tag.

    OCI tags in this project have the format
    ``{conference}[-{year}]_{model}_{version}``.  The version is always the
    last ``_``-separated component.  Dots are preserved by the sanitization
    step so a normal semantic-version string (e.g. ``0.4.1``) round-trips
    unchanged.

    OCI sanitization (``_sanitize_str_for_oci_tag``) replaces the ``+``
    PEP 440 local-version separator with ``-``, so dev versions such as
    ``0.4.6.dev16+g7005b7837`` appear in tags as ``0.4.6.dev16-g7005b7837``.
    This function recovers the original version by trying all ``-`` → ``+``
    substitution positions until one produces a valid PEP 440 version.

    Parameters
    ----------
    tag : str
        OCI tag string (without repository prefix), e.g.
        ``neurips-2024_text-embedding-ada-002_0.4.1`` or
        ``ml4ps-neurips-2022_model_0.4.6.dev16-g7005b7837``.

    Returns
    -------
    packaging.version.Version or None
        Parsed version, or ``None`` if the tag contains no ``_`` separator
        or the version component cannot be parsed.
    """
    if "_" not in tag:
        return None
    raw = tag.rsplit("_", 1)[-1]
    # Fast path: standard release or pre-release without a local segment.
    try:
        return Version(raw)
    except InvalidVersion:
        pass
    # OCI sanitization replaces '+' (PEP 440 local-version separator) with '-'.
    # Try restoring '+' at each '-' position until we find a valid version.
    parts = raw.split("-")
    for i in range(1, len(parts)):
        candidate = "-".join(parts[:i]) + "+" + "-".join(parts[i:])
        try:
            return Version(candidate)
        except InvalidVersion:
            continue
    return None


class RegistryClient:
    """
    Client for pushing and pulling data artifacts to/from OCI-compatible registries.

    Uses the `oras <https://oras-project.github.io/oras-py/>`_ Python SDK to
    interact with OCI registries.

    The smallest unit of upload/download is a **conference + year** combination.
    Each artifact always contains the paper database, embeddings, and clustering
    cache together to prevent inconsistent data.

    When ``year`` is omitted, all available years for the conference are uploaded
    or downloaded, with each year stored as its own pair of OCI layers.

    Parameters
    ----------
    repository : str
        Full OCI repository path (e.g., ``ghcr.io/thawn/abstracts-data``).
    token : str, optional
        Authentication token (e.g., GitHub Personal Access Token).
        If not provided, will try the ``GITHUB_TOKEN`` environment variable.

    Raises
    ------
    RegistryError
        If the repository format is invalid.

    Examples
    --------
    >>> client = RegistryClient("ghcr.io/thawn/abstracts-data", token="ghp_xxxx")
    >>> client.list_tags()
    ['neurips-2024', 'iclr-2025']
    """

    def __init__(self, repository: str, token: Optional[str] = None) -> None:
        import oras.client

        parts = repository.split("/", 1)
        if len(parts) < 2 or not parts[0] or not parts[1]:
            raise RegistryError(
                f"Invalid repository format: '{repository}'. "
                "Expected format: 'registry/owner/name' (e.g., 'ghcr.io/thawn/abstracts-data')"
            )

        self.registry = parts[0]
        self.name = parts[1]
        self.repository = repository
        self.token = token or os.environ.get("GITHUB_TOKEN", "")

        # Create oras client
        self._client = oras.client.OrasClient(hostname=self.registry, insecure=False)
        if self.token:
            self._client.login(
                username="_token",
                password=self.token,
                hostname=self.registry,
            )

    def list_tags(self) -> List[str]:
        """
        List available tags in the repository.

        Returns
        -------
        list of str
            Available tags.

        Raises
        ------
        RegistryError
            If listing fails.
        """
        try:
            return self._client.get_tags(self.repository)
        except Exception as e:
            raise RegistryError(f"Failed to list tags: {e}") from e

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _get_years_for_conference(conference: str) -> List[int]:
        """
        Return the distinct years available in the local database for *conference*.

        Parameters
        ----------
        conference : str
            Conference name.

        Returns
        -------
        list of int
            Sorted list of years.
        """
        from abstracts_explorer.db import DatabaseManager

        with DatabaseManager() as db:
            db.create_tables()
            return db.get_years(conference=conference)

    @staticmethod
    def _get_embedding_model_database() -> Optional[str]:
        """
        Return the embedding model stored in the local database.

        Returns
        -------
        str or None
            Embedding model name, or ``None`` if not set.
        """
        from abstracts_explorer.db import DatabaseManager

        with DatabaseManager() as db:
            db.create_tables()
            return db.get_embedding_model()

    @staticmethod
    def _is_conference_level_tag(tag: str) -> bool:
        """
        Return ``True`` when *tag* is a conference-level tag (no year suffix).

        OCI tags in this project have the format
        ``{conference}[-{year}]_{model}_{version}``.  Year-specific tags
        contain a ``-YYYY`` suffix in the base component (before the first
        ``_``), e.g. ``chi-2026_model_0.4.1``.  Conference-level tags
        omit the year, e.g. ``chi_model_0.4.1``.

        Download operations should only use conference-level tags so that
        each year is not imported twice (once from its dedicated year tag
        and again from the combined conference tag).

        Parameters
        ----------
        tag : str
            OCI tag string (without repository prefix).

        Returns
        -------
        bool
            ``True`` if the tag does not carry a year suffix.
        """
        base = tag.split("_", 1)[0]
        parts = base.rsplit("-", 1)
        if len(parts) != 2:
            return True
        suffix = parts[1]
        # A year suffix is exactly 4 digits.
        return not (suffix.isdigit() and len(suffix) == 4)

    def _find_best_matching_tag(
        self,
        tag: str,
        *,
        allow_embedding_model_mismatch: bool = False,
    ) -> str:
        """
        Resolve *tag* to the best matching tag available in the registry.

        OCI tags in this project have the format
        ``{conference}[-year]_{model}_{version}``.  Resolution happens in two
        stages:

        1. When the exact tag does not exist (e.g. because the local package
           version differs from the version used when the artifact was pushed),
           the version suffix is replaced by the highest available version that
           shares the same ``{conference}[-year]_{model}`` prefix.
        2. When no tag with the same model exists, a tag with the same
           ``{conference}[-year]`` base but a different embedding model is
           considered.  This covers the same model being published under
           different names on different backends (e.g. LM Studio vs. Ollama).

        The conference/year base is never substituted; only the model name and
        version may change.

        Parameters
        ----------
        tag : str
            OCI tag to resolve (without repository prefix, e.g.
            ``neurips-2024_my-model_0.4.2``).
        allow_embedding_model_mismatch : bool, optional
            When ``True``, a tag with a different embedding model name but the
            same conference/year is returned when no same-model tag exists.
            When ``False``, such a mismatch raises
            :class:`EmbeddingModelMismatchError` so the caller can surface a
            helpful message instead of a bare ``manifest unknown`` error.

        Returns
        -------
        str
            The resolved tag.  If the exact tag exists it is returned
            unchanged.  If listing tags fails or no candidate is found, *tag*
            is returned unchanged so that the caller can still attempt the
            operation and produce an informative error message.

        Raises
        ------
        EmbeddingModelMismatchError
            If a tag with the same conference/year but a different embedding
            model exists and *allow_embedding_model_mismatch* is ``False``.
        """
        try:
            available_tags = self._client.get_tags(self.repository)
        except Exception as exc:
            logger.debug("Could not list tags for tag resolution: %s", exc)
            return tag

        if tag in available_tags:
            return tag

        # Strip the version suffix (the last '_'-separated component) and search
        # for tags that share the same prefix.  The version is always the last
        # component, so rsplit("_", 1) correctly isolates it even when the model
        # name itself contains underscores.
        if "_" not in tag:
            return tag

        # Stage 1: only the version suffix may change.  The model component is
        # part of the cache identity and is preferred over a different model.
        prefix, _, _requested_version = tag.rpartition("_")
        candidates = [t for t in available_tags if t.rpartition("_")[0] == prefix]
        versions: List[Tuple[Version, str]] = []
        for candidate in candidates:
            candidate_version = _parse_version_from_tag(candidate)
            if candidate_version is not None:
                versions.append((candidate_version, candidate))
        if versions:
            resolved = max(versions, key=lambda item: item[0])[1]
            logger.debug("Tag '%s' not found; resolved to closest match '%s'", tag, resolved)
            return resolved

        # Stage 2: no tag for this model exists.  Look for a tag with the same
        # conference/year base but a different embedding model name.
        base = tag.partition("_")[0]
        cross_model_candidates = [
            t for t in available_tags if t.partition("_")[0] == base and t.rpartition("_")[0] != prefix
        ]
        cross_model_versions: List[Tuple[Version, str]] = []
        for candidate in cross_model_candidates:
            candidate_version = _parse_version_from_tag(candidate)
            if candidate_version is not None:
                cross_model_versions.append((candidate_version, candidate))
        if not cross_model_versions:
            return tag

        resolved = max(cross_model_versions, key=lambda item: (item[0], item[1]))[1]
        if not allow_embedding_model_mismatch:
            remote_model = self._get_manifest_embedding_model(f"{self.repository}:{resolved}")
            if not remote_model:
                remote_model = _extract_model_from_tag(resolved)
            raise EmbeddingModelMismatchError(
                local_model=_extract_model_from_tag(tag),
                remote_model=remote_model,
            )

        logger.debug(
            "Tag '%s' not found for this model; resolved to '%s' (different embedding model)",
            tag,
            resolved,
        )
        return resolved

    def _get_manifest_embedding_model(self, target: str) -> Optional[str]:
        """
        Retrieve the embedding model name from the OCI manifest for *target*.

        Fetches the manifest from the registry and reads the
        ``com.abstracts-explorer.embedding-model`` label without downloading any
        artifact data.  Checks both the ``labels`` field (used by
        abstracts-explorer when pushing) and the ``annotations`` field
        (used by some alternative OCI implementations).

        Parameters
        ----------
        target : str
            Full OCI reference including tag (e.g.
            ``ghcr.io/thawn/abstracts-data:neurips-2024_model_1.0.0``).

        Returns
        -------
        str or None
            The embedding model stored in the manifest, or ``None`` if the
            manifest has no such label (e.g. legacy artifacts) or if the
            manifest could not be fetched.
        """
        try:
            manifest = self._client.get_manifest(target)
            labels = manifest.get("labels") or manifest.get("annotations") or {}
            result = labels.get("com.abstracts-explorer.embedding-model")
            return result if isinstance(result, str) else None
        except Exception as exc:
            logger.debug("Could not fetch manifest for %s: %s", target, exc)
            return None

    @staticmethod
    def clear_local_embedding_data() -> None:
        """
        Clear all local embedding data — metadata, ChromaDB collection, and clustering cache.

        This is a destructive operation that removes *all* embedding-related data from
        the local databases so that data with a different embedding model can be imported.
        Use with care.

        After calling this method, the next download will import fresh data and establish
        a new embedding model association in the local database.
        """
        from abstracts_explorer.db import DatabaseManager
        from abstracts_explorer.db_models import EmbeddingsMetadata
        from abstracts_explorer.embeddings import EmbeddingsManager
        from sqlalchemy import delete as sa_delete

        # 1. Clear EmbeddingsMetadata and clustering cache from SQLite
        with DatabaseManager() as db:
            db.create_tables()
            db.session.execute(sa_delete(EmbeddingsMetadata))
            db.clear_clustering_cache()
            db.session.commit()

        # 2. Reset the ChromaDB collection
        em = EmbeddingsManager()
        em.create_collection(reset=True)

    def _export_year(
        self,
        conference: str,
        year: int,
        temp_dir: Path,
        progress: Callable[[str], None],
    ) -> Dict[str, Any]:
        """
        Export paper DB, embeddings, and clustering cache for a single conference+year.

        Returns a dict with ``paper_db_path``, ``embeddings_path``,
        ``clustering_cache_path``, ``paper_count``, ``embedding_count``,
        and ``clustering_cache_count``.
        """
        from abstracts_explorer.db import DatabaseManager
        from abstracts_explorer.embeddings import EmbeddingsManager

        # --- paper DB (without clustering cache — it goes into a separate layer) ---
        progress(f"Exporting paper database for {conference}/{year}...")
        paper_db_path = temp_dir / f"papers-{year}.db"
        hash_overrides: Dict[str, str] = {}
        with DatabaseManager() as db:
            db.create_tables()
            exported_rows = db.export_papers_to_sqlite(
                paper_db_path,
                conference,
                year,
                hash_overrides=hash_overrides,
            )
            filters = {"conference": conference, "year": year}
            paper_count = db.get_paper_count(filters)
            paper_uids = db.get_paper_uids(filters)

        if exported_rows == 0:
            raise RegistryError(f"No papers found for {conference}/{year}. Download the conference data first.")

        progress(f"  Exported {paper_count} papers")

        # --- embeddings ---
        progress(f"Exporting embeddings for {conference}/{year}...")
        em = EmbeddingsManager()
        try:
            embeddings_data = em.export_embeddings(paper_uids)
        finally:
            em.close()
        _apply_hash_overrides(embeddings_data, hash_overrides)
        embedding_count = len(embeddings_data.get("ids", []))

        if embedding_count == 0:
            raise RegistryError(
                f"No embeddings found for {conference}/{year}."
                " Create embeddings first with 'abstracts-explorer embeddings create'."
            )

        embeddings_path = temp_dir / f"embeddings-{year}.json"
        embeddings_path.write_text(json.dumps(embeddings_data))
        progress(f"  Exported {embedding_count} embeddings")

        # --- clustering cache (separate layer) ---
        progress(f"Exporting clustering cache for {conference}/{year}...")
        with DatabaseManager() as db:
            db.create_tables()
            cache_data = db.export_clustering_cache_to_json(conference, year)
        clustering_cache_count = len(cache_data.get("entries", []))

        if clustering_cache_count == 0:
            raise RegistryError(
                f"No clustering cache found for {conference}/{year}."
                " Generate the clustering cache first with 'abstracts-explorer clustering cache populate'."
            )

        clustering_cache_path = temp_dir / f"clustering-{year}.json"
        clustering_cache_path.write_text(json.dumps(cache_data))
        progress(f"  Exported {clustering_cache_count} clustering cache entries")

        return {
            "paper_db_path": paper_db_path,
            "embeddings_path": embeddings_path,
            "clustering_cache_path": clustering_cache_path,
            "paper_count": paper_count,
            "embedding_count": embedding_count,
            "clustering_cache_count": clustering_cache_count,
        }

    @staticmethod
    def _read_artifact_embedding_model(paper_db_file: Path) -> Optional[str]:
        """
        Read the embedding model name from the ``embeddings_metadata`` table
        in a downloaded artifact's paper DB.

        Parameters
        ----------
        paper_db_file : Path
            Path to the artifact's SQLite paper database.

        Returns
        -------
        str or None
            The embedding model stored in the artifact, or ``None`` if
            the table does not exist or is empty (legacy artifacts).
        """
        try:
            with sqlite3.connect(str(paper_db_file)) as conn:
                row = conn.execute(
                    "SELECT embedding_model FROM embeddings_metadata ORDER BY updated_at DESC LIMIT 1"
                ).fetchone()
                return row[0] if row else None
        except (sqlite3.OperationalError, sqlite3.DatabaseError) as exc:
            logger.debug(
                "Could not read embedding model from artifact DB %s: %s: %s",
                paper_db_file.name,
                type(exc).__name__,
                exc,
            )
            return None

    @staticmethod
    def _replace_artifact_embedding_model(paper_db_file: Path, new_model: str) -> None:
        """
        Overwrite the embedding model in the artifact's paper DB so that
        subsequent imports do not trigger model-consistency checks.

        Parameters
        ----------
        paper_db_file : Path
            Path to the artifact's SQLite paper database.
        new_model : str
            The model name to write.
        """
        try:
            with sqlite3.connect(str(paper_db_file)) as conn:
                conn.execute(
                    "UPDATE embeddings_metadata SET embedding_model = ? "
                    "WHERE rowid = (SELECT rowid FROM embeddings_metadata ORDER BY updated_at DESC LIMIT 1)",
                    (new_model,),
                )
        except (sqlite3.OperationalError, sqlite3.DatabaseError) as exc:
            logger.debug(
                "Could not update embedding model in artifact DB %s: %s: %s",
                paper_db_file.name,
                type(exc).__name__,
                exc,
            )

    @staticmethod
    def _read_artifact_embeddings_model(embeddings_file: Path) -> Optional[str]:
        """
        Read the embedding model name stored in an embeddings artifact JSON.

        Parameters
        ----------
        embeddings_file : Path
            Path to the artifacts ``embeddings-YYYY.json`` file.

        Returns
        -------
        str or None
            The embedding model stored in the artifact, or ``None`` when the
            file is unreadable or has no model field (legacy artifacts).
        """
        try:
            data = json.loads(embeddings_file.read_text())
        except (OSError, json.JSONDecodeError) as exc:
            logger.debug(
                "Could not read embedding model from artifact JSON %s: %s: %s",
                embeddings_file.name,
                type(exc).__name__,
                exc,
            )
            return None
        model = data.get("model")
        return str(model) if model else None

    @staticmethod
    def _replace_artifact_embeddings_model(embeddings_file: Path, new_model: str) -> None:
        """
        Overwrite the embedding model in an embeddings artifact JSON so that
        subsequent imports do not trigger model-consistency checks.

        Parameters
        ----------
        embeddings_file : Path
            Path to the artifacts ``embeddings-YYYY.json`` file.
        new_model : str
            The model name to write.
        """
        try:
            data = json.loads(embeddings_file.read_text())
            data["model"] = new_model
            embeddings_file.write_text(json.dumps(data))
        except (OSError, json.JSONDecodeError) as exc:
            logger.debug(
                "Could not update embedding model in artifact JSON %s: %s: %s",
                embeddings_file.name,
                type(exc).__name__,
                exc,
            )

    @staticmethod
    def _check_embedding_model(
        paper_db_file: Path,
        embedding_model: str,
        ignore_embedding_model_mismatch: bool,
        progress: Callable[[str], None],
        embeddings_file: Optional[Path] = None,
    ) -> None:
        """
        Single authoritative embedding-model check for one conference/year import.

        Reads the model stored in the artifact paper DB (and optionally in the
        embeddings artifact JSON) and compares it to *embedding_model*.  When
        the models differ:

        * If *ignore_embedding_model_mismatch* is ``False``,
          ``EmbeddingModelMismatchError`` is raised.
        * If *ignore_embedding_model_mismatch* is ``True``, the artifact
          paper DB and embeddings JSON are patched in-place so that the
          downstream ``import_papers_from_sqlite()`` and
          ``import_embeddings()`` consistency checks will not trigger again.

        Parameters
        ----------
        paper_db_file : Path
            Path to the artifact's SQLite paper database.
        embedding_model : str
            The configured/expected embedding model name.
        ignore_embedding_model_mismatch : bool
            When ``True``, overwrite the artifact model and continue.
        progress : callable
            Status-message callback.
        embeddings_file : Path, optional
            Path to the artifact's ``embeddings-YYYY.json`` file.  When
            provided, its model field is checked as well.

        Raises
        ------
        EmbeddingModelMismatchError
            When models differ and *ignore_embedding_model_mismatch* is ``False``.
        """
        paper_db_model = RegistryClient._read_artifact_embedding_model(paper_db_file)
        embeddings_model = (
            RegistryClient._read_artifact_embeddings_model(embeddings_file) if embeddings_file is not None else None
        )

        expected = _sanitize_str_for_oci_tag(embedding_model)
        paper_db_mismatch = bool(paper_db_model) and _sanitize_str_for_oci_tag(str(paper_db_model)) != expected
        embeddings_mismatch = bool(embeddings_model) and _sanitize_str_for_oci_tag(str(embeddings_model)) != expected

        if not (paper_db_mismatch or embeddings_mismatch):
            return  # Models match (or legacy artifacts without metadata)

        remote_model = paper_db_model if paper_db_mismatch else embeddings_model
        if not ignore_embedding_model_mismatch:
            raise EmbeddingModelMismatchError(local_model=embedding_model, remote_model=remote_model)  # type: ignore[arg-type]

        # Models differ but the user explicitly asked to proceed.
        details = []
        if paper_db_mismatch:
            details.append(f"  Paper DB model:   '{paper_db_model}'")
        if embeddings_mismatch:
            details.append(f"  Embeddings model: '{embeddings_model}'")
        progress(
            f"⚠️  Embedding model mismatch ignored for {paper_db_file.name}:\n"
            f"  Configured model: '{embedding_model}'\n" + "\n".join(details) + "\n"
            "  Replacing artifact model with configured model."
        )
        if paper_db_mismatch:
            RegistryClient._replace_artifact_embedding_model(paper_db_file, embedding_model)
        if embeddings_mismatch and embeddings_file is not None:
            RegistryClient._replace_artifact_embeddings_model(embeddings_file, embedding_model)

    def _import_year(
        self,
        conference: str,
        year: int,
        paper_db_file: Path,
        embeddings_file: Path,
        progress: Callable[[str], None],
        embedding_model: Optional[str] = None,
        ignore_embedding_model_mismatch: bool = False,
        clustering_cache_file: Optional[Path] = None,
    ) -> Dict[str, Any]:
        """
        Import paper DB, embeddings, and clustering cache for a single conference+year.

        All three files (*paper_db_file*, *embeddings_file*, and
        *clustering_cache_file*) must exist.  If any import fails, any
        already-imported data for this conference+year is rolled back to
        prevent inconsistency between the paper DB and the embedding DB.

        The embedding-model consistency check happens **here** — this is
        the single authoritative location.  When
        *ignore_embedding_model_mismatch* is ``True`` and the models
        differ, the artifact DB is patched before the import so that the
        downstream ``import_papers_from_sqlite()`` check will not trigger
        again.

        Returns a dict with ``paper_count``, ``embedding_count``, and
        ``clustering_cache_count``.

        Raises
        ------
        EmbeddingModelMismatchError
            If the artifact's embedding model differs from *embedding_model*
            and *ignore_embedding_model_mismatch* is ``False``.
        RegistryError
            If any file is missing or an import step fails.
        """
        from abstracts_explorer.db import DatabaseManager
        from abstracts_explorer.embeddings import EmbeddingsManager

        # --- pre-flight: all three files must exist ---
        missing = []
        if not paper_db_file.exists():
            missing.append(f"paper DB ({paper_db_file.name})")
        if not embeddings_file.exists():
            missing.append(f"embeddings ({embeddings_file.name})")
        if clustering_cache_file is None or not clustering_cache_file.exists():
            missing.append(
                f"clustering cache ({clustering_cache_file.name if clustering_cache_file else 'not provided'})"
            )
        if missing:
            raise RegistryError(
                f"Incomplete data for {conference}/{year}: missing {', '.join(missing)}. "
                "Cannot import — paper DB, embeddings, and clustering cache must all be present."
            )

        # --- single authoritative embedding-model check ---
        if embedding_model:
            self._check_embedding_model(
                paper_db_file,
                embedding_model,
                ignore_embedding_model_mismatch,
                progress,
                embeddings_file=embeddings_file,
            )

        from abstracts_explorer.plugin import LightweightPaper

        old_papers: List[Dict[str, Any]] = []
        old_uids: List[str] = []
        old_embedding_backup: Optional[Dict[str, Any]] = None
        old_cache_backup: Dict[str, Any] = {}
        imported_embedding_ids: List[str] = []
        embeddings_data: Dict[str, Any] = {}

        try:
            with DatabaseManager() as db:
                db.create_tables()
                old_papers = db.find_papers({"conference": conference, "year": year}, limit=0)
                old_uids = [str(paper["uid"]) for paper in old_papers]
                old_cache_backup = db.export_clustering_cache_to_json(conference, year)
        except Exception as backup_err:
            raise RegistryError(
                f"Could not back up existing {conference}/{year} data before import: {backup_err}"
            ) from backup_err

        if old_uids:
            em = EmbeddingsManager()
            try:
                old_embedding_backup = em.export_embeddings(old_uids)
            except Exception as backup_err:
                logger.warning("Could not back up old embeddings: %s", backup_err)
            finally:
                em.close()

        def _restore_old_state() -> None:
            progress(f"  Restoring previous {conference}/{year} data...")
            restore_errors: List[str] = []
            try:
                with DatabaseManager() as db:
                    db.create_tables()
                    db.delete_papers_by_conference_year(conference, year)
                    if old_papers:
                        restored = []
                        for paper in old_papers:
                            paper_data = {
                                key: value for key, value in paper.items() if key not in ("uid", "created_at")
                            }
                            restored.append(LightweightPaper(**paper_data))
                        db.add_papers(restored)
            except Exception as restore_err:
                restore_errors.append(f"papers: {restore_err}")

            try:
                em = EmbeddingsManager()
                try:
                    if imported_embedding_ids:
                        em.delete_embeddings_by_ids(imported_embedding_ids)
                    if old_embedding_backup and old_embedding_backup.get("ids"):
                        _apply_hash_overrides(old_embedding_backup, _hash_overrides_from_papers(old_papers))
                        em.import_embeddings(old_embedding_backup)
                finally:
                    em.close()
            except Exception as restore_err:
                restore_errors.append(f"embeddings: {restore_err}")

            try:
                with DatabaseManager() as db:
                    db.create_tables()
                    db.import_clustering_cache_from_json(
                        old_cache_backup,
                        conference,
                        year,
                    )
            except Exception as restore_err:
                restore_errors.append(f"clustering cache: {restore_err}")

            if restore_errors:
                logger.warning(
                    "Failed to fully restore previous data for %s/%s: %s",
                    conference,
                    year,
                    "; ".join(restore_errors),
                    exc_info=True,
                )

        # --- import paper DB first ---
        progress(f"Importing paper database for {conference}/{year}...")
        hash_overrides: Dict[str, str] = {}
        try:
            with DatabaseManager() as db:
                db.create_tables()
                db.import_papers_from_sqlite(
                    paper_db_file,
                    conference,
                    year,
                    hash_overrides=hash_overrides,
                )
                paper_count = db.get_paper_count({"conference": conference, "year": year})
        except Exception as db_err:
            from abstracts_explorer.db import EmbeddingModelConflictError

            if isinstance(db_err, EmbeddingModelConflictError):
                raise EmbeddingModelMismatchError(db_err.local_model, db_err.remote_model) from db_err
            raise RegistryError(f"Paper DB import failed for {conference}/{year}: {db_err}") from db_err
        progress(f"  Imported {paper_count} papers")

        # --- import embeddings; restore previous data on failure ---
        try:
            progress(f"Importing embeddings for {conference}/{year}...")
            embeddings_data = json.loads(embeddings_file.read_text())
            _apply_hash_overrides(embeddings_data, hash_overrides)
            imported_embedding_ids = [str(uid) for uid in embeddings_data.get("ids", [])]
            em = EmbeddingsManager()
            try:
                embedding_count = em.import_embeddings(embeddings_data, replace_ids=old_uids)
            finally:
                em.close()
            progress(f"  Imported {embedding_count} embeddings")
        except Exception as embed_err:
            _restore_old_state()
            raise RegistryError(
                f"Embedding import failed for {conference}/{year}: {embed_err}. "
                "Paper DB changes have been rolled back; previous data has been restored."
            ) from embed_err

        # --- import clustering cache from separate layer ---
        clustering_cache_count = 0
        progress(f"Importing clustering cache for {conference}/{year}...")
        try:
            cache_data = json.loads(clustering_cache_file.read_text())  # type: ignore[union-attr]
            with DatabaseManager() as db:
                db.create_tables()
                clustering_cache_count = db.import_clustering_cache_from_json(
                    cache_data,
                    conference,
                    year,
                    overwrite_embedding_model=embedding_model if embedding_model else None,
                )
            progress(f"  Imported {clustering_cache_count} clustering cache entries")
        except Exception as cache_err:
            _restore_old_state()
            raise RegistryError(
                f"Clustering cache import failed for {conference}/{year}: {cache_err}. "
                "Previous data has been restored (rolled back)."
            ) from cache_err

        return {
            "paper_count": paper_count,
            "embedding_count": embedding_count,
            "clustering_cache_count": clustering_cache_count,
        }

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def _push_tag(
        self,
        conference: str,
        years_in_tag: List[int],
        files: List[str],
        config_path: Path,
        tag: str,
        embedding_model: str,
        paper_count: int,
        embedding_count: int,
        progress: Callable[[str], None],
    ) -> None:
        """Push a single OCI tag with the given files.

        Parameters
        ----------
        conference : str
            Conference name stored in manifest annotations.
        years_in_tag : list of int
            Years whose data files are included in this tag.
        files : list of str
            Absolute paths to the blob files to push.
        config_path : Path
            Path to the JSON config blob.
        tag : str
            OCI tag string (without repository prefix).
        embedding_model : str
            Embedding model name stored in manifest annotations.
        paper_count : int
            Total paper count stored in manifest annotations.
        embedding_count : int
            Total embedding count stored in manifest annotations.
        progress : callable
            Progress message callback.
        """
        target = f"{self.repository}:{tag}"
        manifest_annotations = {
            "com.abstracts-explorer.version": __version__,
            "com.abstracts-explorer.conference": conference,
            "com.abstracts-explorer.years": ",".join(str(y) for y in years_in_tag),
            "com.abstracts-explorer.paper-count": str(paper_count),
            "com.abstracts-explorer.embedding-count": str(embedding_count),
            "com.abstracts-explorer.embedding-model": embedding_model,
        }
        self._client.push(
            target=target,
            files=files,
            manifest_config=str(config_path),
            manifest_annotations=manifest_annotations,
            disable_path_validation=True,
        )
        progress(f"Successfully pushed {target}")

    @staticmethod
    def _tag_prefix(conference: str, year: Optional[int], embedding_model: str) -> str:
        """Return the tag prefix shared by all versions of a conference/year artifact."""
        safe_name = conference.lower().replace(" ", "-").replace("/", "-").replace("@", "-")
        base = f"{safe_name}-{year}" if year is not None else safe_name
        return f"{base}_{_sanitize_str_for_oci_tag(embedding_model)}_"

    @staticmethod
    def _latest_tag_with_prefix(tags: List[str], prefix: str) -> Optional[str]:
        """Return the highest-version tag among *tags* starting with *prefix*."""
        candidates = [tag for tag in tags if tag.startswith(prefix)]
        if not candidates:
            return None

        def sort_key(tag: str) -> Tuple[int, Version]:
            parsed = _parse_version_from_tag(tag)
            return (1 if parsed is not None else 0, parsed if parsed is not None else Version("0"))

        return max(candidates, key=sort_key)

    def _push_manifest_only(
        self,
        tag: str,
        layers: List[Dict[str, Any]],
        annotations: Dict[str, str],
        config_data: Dict[str, Any],
        progress: Callable[[str], None],
    ) -> None:
        """Push a manifest that references existing layer blobs.

        Only the small config blob and the manifest are uploaded; the data
        layers are reused by digest and never re-uploaded.
        """
        temp_dir = Path(tempfile.mkdtemp())
        try:
            config_path = temp_dir / "config.json"
            config_path.write_text(json.dumps(config_data, indent=2))
            target = f"{self.repository}:{tag}"
            container = self._client.get_container(target)

            import oras.oci

            conf, conf_path = oras.oci.ManifestConfig(str(config_path))
            if conf_path is None:
                raise RegistryError(f"Failed to prepare config for {target}")
            response = self._client.upload_blob(conf_path, container, conf)
            if response.status_code not in (200, 201, 202):
                raise RegistryError(f"Failed to upload config for {target}: HTTP {response.status_code}")

            manifest = oras.oci.NewManifest()
            manifest["layers"] = layers
            manifest["config"] = conf
            manifest["annotations"] = annotations

            response = self._client.upload_manifest(manifest, container)
            if response.status_code not in (200, 201):
                raise RegistryError(f"Failed to push manifest for {target}: HTTP {response.status_code}")

            progress(f"Successfully pushed {target} (reused existing data layers)")
        finally:
            shutil.rmtree(temp_dir, ignore_errors=True)

    def update_conference_image(
        self,
        conference: str,
        years: Optional[List[int]] = None,
        embedding_model: Optional[str] = None,
        progress_callback: Optional[Callable[[str], None]] = None,
    ) -> Dict[str, Any]:
        """
        Rebuild the whole-conference image from existing per-year artifacts.

        The summary manifest is assembled from the layer descriptors of the
        existing per-year tags, so no data blobs are uploaded — only a small
        config blob and the manifest.  This allows adding a year to a
        conference image without re-uploading earlier years.

        Parameters
        ----------
        conference : str
            Conference name.
        years : list of int, optional
            Years to include.  Defaults to all years present in the local
            database.
        embedding_model : str, optional
            Embedding model name.  Defaults to the model stored in the local
            database.
        progress_callback : callable, optional
            Function called with status messages during the operation.

        Returns
        -------
        dict
            Summary with ``tag``, ``conference``, ``years``,
            ``paper_count``, ``embedding_count``, and ``year_tags``.

        Raises
        ------
        RegistryError
            If the embedding model is unknown, no years are found, or a
            required per-year artifact is missing.
        """
        _progress = _make_progress_callback(progress_callback)

        model = embedding_model or self._get_embedding_model_database()
        if not model:
            raise RegistryError(
                "No embedding model found in local database. "
                "Create embeddings first or pass an explicit embedding model."
            )

        if years is None:
            years = self._get_years_for_conference(conference)
        selected_years = sorted(set(years))
        if not selected_years:
            raise RegistryError(f"No years found for conference '{conference}'.")

        tags = self.list_tags()
        all_layers: List[Dict[str, Any]] = []
        total_papers = 0
        total_embeddings = 0
        year_tags: List[str] = []

        for yr in selected_years:
            prefix = self._tag_prefix(conference, yr, model)
            year_tag = self._latest_tag_with_prefix(tags, prefix)
            if year_tag is None:
                raise RegistryError(
                    f"No registry artifact found for {conference}/{yr} "
                    f"(embedding model '{model}'). Upload the year first."
                )

            _progress(f"Reusing layers from {year_tag}...")
            manifest = self._client.get_manifest(f"{self.repository}:{year_tag}")
            layers = list(manifest.get("layers", []))
            if not layers:
                raise RegistryError(f"Artifact {year_tag} has no layers.")
            all_layers.extend(layers)
            year_tags.append(year_tag)

            year_annotations = manifest.get("annotations") or {}
            total_papers += int(year_annotations.get("com.abstracts-explorer.paper-count", 0) or 0)
            total_embeddings += int(year_annotations.get("com.abstracts-explorer.embedding-count", 0) or 0)

        summary_tag = _build_tag(conference, None, embedding_model=model)
        manifest_annotations = {
            "com.abstracts-explorer.version": __version__,
            "com.abstracts-explorer.conference": conference,
            "com.abstracts-explorer.years": ",".join(str(y) for y in selected_years),
            "com.abstracts-explorer.paper-count": str(total_papers),
            "com.abstracts-explorer.embedding-count": str(total_embeddings),
            "com.abstracts-explorer.embedding-model": model,
        }
        config_data = {
            "version": __version__,
            "conference": conference,
            "years": selected_years,
            "paper_count": total_papers,
            "embedding_count": total_embeddings,
            "embedding_model": model,
        }
        self._push_manifest_only(summary_tag, all_layers, manifest_annotations, config_data, _progress)

        return {
            "tag": summary_tag,
            "conference": conference,
            "years": selected_years,
            "paper_count": total_papers,
            "embedding_count": total_embeddings,
            "year_tags": year_tags,
        }

    def retag_conference(
        self,
        conference: str,
        years: Optional[List[int]] = None,
        embedding_model: Optional[str] = None,
        progress_callback: Optional[Callable[[str], None]] = None,
    ) -> Dict[str, Any]:
        """
        Re-push existing artifacts under the current package version tag.

        Use this when only the abstracts-explorer version changed but the data
        did not: each year manifest is re-pushed under the current version tag
        with the same data layers (no blob uploads), then the conference
        summary is rebuilt.

        Parameters
        ----------
        conference : str
            Conference name.
        years : list of int, optional
            Years to retag.  Defaults to the years discovered from existing
            per-year tags in the registry.
        embedding_model : str, optional
            Embedding model name.  Defaults to the model stored in the local
            database.
        progress_callback : callable, optional
            Function called with status messages during the operation.

        Returns
        -------
        dict
            Summary from :meth:`update_conference_image` with an extra
            ``year_tags`` list of the current-version year tags.

        Raises
        ------
        RegistryError
            If the embedding model is unknown or no year artifacts are found.
        """
        _progress = _make_progress_callback(progress_callback)

        model = embedding_model or self._get_embedding_model_database()
        if not model:
            raise RegistryError(
                "No embedding model found in local database. "
                "Create embeddings first or pass an explicit embedding model."
            )

        tags = self.list_tags()

        if years is None:
            safe_name = conference.lower().replace(" ", "-").replace("/", "-").replace("@", "-")
            safe_model = _sanitize_str_for_oci_tag(model)
            pattern = re.compile(rf"^{re.escape(safe_name)}-(\d{{4}})_{re.escape(safe_model)}_")
            discovered = {int(match.group(1)) for tag in tags if (match := pattern.match(tag))}
            years = sorted(discovered)
        selected_years = sorted(set(years))
        if not selected_years:
            raise RegistryError(f"No year artifacts found for conference '{conference}' (embedding model '{model}').")

        current_year_tags: List[str] = []
        for yr in selected_years:
            prefix = self._tag_prefix(conference, yr, model)
            source_tag = self._latest_tag_with_prefix(tags, prefix)
            if source_tag is None:
                raise RegistryError(
                    f"No registry artifact found for {conference}/{yr} "
                    f"(embedding model '{model}'). Upload the year first."
                )

            source_manifest = self._client.get_manifest(f"{self.repository}:{source_tag}")
            layers = list(source_manifest.get("layers", []))
            if not layers:
                raise RegistryError(f"Artifact {source_tag} has no layers.")
            source_annotations = dict(source_manifest.get("annotations") or {})
            new_tag = _build_tag(conference, yr, embedding_model=model)

            if new_tag == source_tag:
                _progress(f"{new_tag} already uses the current version; keeping as is.")
            else:
                new_annotations = dict(source_annotations)
                new_annotations["com.abstracts-explorer.version"] = __version__
                config_data = {
                    "version": __version__,
                    "conference": conference,
                    "years": [yr],
                    "paper_count": int(source_annotations.get("com.abstracts-explorer.paper-count", 0) or 0),
                    "embedding_count": int(source_annotations.get("com.abstracts-explorer.embedding-count", 0) or 0),
                    "embedding_model": model,
                }
                self._push_manifest_only(new_tag, layers, new_annotations, config_data, _progress)

            current_year_tags.append(new_tag)

        summary = self.update_conference_image(
            conference=conference,
            years=selected_years,
            embedding_model=model,
            progress_callback=progress_callback,
        )
        summary["year_tags"] = current_year_tags
        return summary

    def _retag_manifest(
        self,
        source_tag: str,
        target_tag: str,
        version: str,
        progress: Callable[[str], None],
    ) -> None:
        """
        Re-push an existing manifest under a new tag without uploading data blobs.

        Parameters
        ----------
        source_tag : str
            Existing tag whose manifest should be reused.
        target_tag : str
            New tag to create.
        version : str
            abstracts-explorer version to store in the manifest annotations.
        progress : callable
            Progress message callback.

        Raises
        ------
        RegistryError
            If the source artifact is an OCI index, the manifest cannot be
            fetched, or the manifest upload fails.
        """
        source_ref = f"{self.repository}:{source_tag}"
        target_ref = f"{self.repository}:{target_tag}"
        manifest = self._client.get_manifest(source_ref)
        if "layers" not in manifest:
            raise RegistryError(f"Artifact {source_tag} is an OCI index or has no layers and cannot be re-tagged.")

        annotations = dict(manifest.get("annotations") or {})
        annotations["com.abstracts-explorer.version"] = version
        manifest["annotations"] = annotations

        container = self._client.get_container(target_ref)
        response = self._client.upload_manifest(manifest, container)
        if response.status_code not in (200, 201):
            raise RegistryError(f"Failed to push manifest for {target_ref}: HTTP {response.status_code}")
        progress(f"Successfully re-tagged {source_tag} as {target_tag}")

    def retag_latest(
        self,
        conference: Optional[str] = None,
        year: Optional[int] = None,
        version: Optional[str] = None,
        dry_run: bool = False,
        force: bool = False,
        progress_callback: Optional[Callable[[str], None]] = None,
    ) -> Dict[str, Any]:
        """
        Re-tag the latest artifact for every tag base under the current version.

        Each tag base is the part of a tag before the final ``_version``
        component, e.g. ``neurips-2024_model`` for
        ``neurips-2024_model_0.3.0``.  For every base, the highest existing
        version is selected and a new tag is created with *version* (the
        installed package version by default).  Existing data layers and the
        config blob are reused; only the manifest is re-pushed.

        Parameters
        ----------
        conference : str, optional
            Limit re-tagging to tags for this conference.  When ``None``, all
            conferences are processed.
        year : int, optional
            Limit re-tagging to tags for this conference year.  Requires
            *conference*.
        version : str, optional
            Version to append to the new tags.  Defaults to the installed
            package version.
        dry_run : bool, optional
            When ``True``, report which tags would be created without pushing
            anything (default: ``False``).
        force : bool, optional
            When ``True``, overwrite tags that already exist for *version*
            (default: ``False``).
        progress_callback : callable, optional
            Function called with status messages during the operation.

        Returns
        -------
        dict
            Summary with ``version``, ``dry_run``, and an ``entries`` list.
            Each entry contains ``source_tag``, ``target_tag``,
            ``source_version``, and ``action`` (``retagged``,
            ``would-retag``, ``skipped-current``, or ``skipped-exists``).

        Raises
        ------
        RegistryError
            If *year* is given without *conference*, listing tags fails, or a
            manifest cannot be re-tagged.
        """
        _progress = _make_progress_callback(progress_callback)
        target_version = version or __version__
        safe_target_version = _sanitize_str_for_oci_tag(target_version)

        if year is not None and not conference:
            raise RegistryError("Re-tagging a specific --year requires a specific --conference.")

        tags = self.list_tags()
        tag_set = set(tags)

        safe_conf = _sanitize_str_for_oci_tag(conference) if conference else None
        year_base = f"{safe_conf}-{year}" if safe_conf is not None and year is not None else None

        groups: Dict[str, List[Tuple[Version, str]]] = {}
        for tag in tags:
            parsed = _parse_version_from_tag(tag)
            if parsed is None:
                continue
            prefix, separator, _ = tag.rpartition("_")
            if not separator or not prefix:
                continue

            base = tag.split("_", 1)[0]
            if year_base is not None:
                if base != year_base:
                    continue
            elif safe_conf is not None:
                if not (base == safe_conf or base.startswith(safe_conf + "-")):
                    continue

            groups.setdefault(prefix, []).append((parsed, tag))

        entries: List[Dict[str, Any]] = []
        retagged_count = 0
        for prefix in sorted(groups):
            source_version, source_tag = max(groups[prefix], key=lambda item: item[0])
            target_tag = f"{prefix}_{safe_target_version}"
            entry: Dict[str, Any] = {
                "source_tag": source_tag,
                "target_tag": target_tag,
                "source_version": str(source_version),
                "action": "",
            }

            if target_tag == source_tag:
                _progress(f"{source_tag} already uses version {target_version}; skipping.")
                entry["action"] = "skipped-current"
                entries.append(entry)
                continue

            if target_tag in tag_set and not force:
                _progress(f"{target_tag} already exists; skipping (use --force to overwrite).")
                entry["action"] = "skipped-exists"
                entries.append(entry)
                continue

            if dry_run:
                _progress(f"[dry-run] Would re-tag {source_tag} as {target_tag}.")
                entry["action"] = "would-retag"
                entries.append(entry)
                continue

            _progress(f"Re-tagging {source_tag} as {target_tag}...")
            self._retag_manifest(source_tag, target_tag, target_version, _progress)
            entry["action"] = "retagged"
            entries.append(entry)
            retagged_count += 1

        _progress(
            f"Re-tag complete: {retagged_count} artifact(s) re-tagged, " f"{len(entries) - retagged_count} skipped."
        )
        return {"version": target_version, "dry_run": dry_run, "entries": entries}

    def upload(
        self,
        conference: str,
        year: Optional[int] = None,
        tag: Optional[str] = None,
        progress_callback: Optional[Callable[[str], None]] = None,
    ) -> Dict[str, Any]:
        """
        Upload data for a conference (and optionally a specific year) to the registry.

        Packages the paper database, embeddings, and clustering cache as OCI
        layers and pushes them together.  All three must be present for every
        year; an error is raised if any data is missing.

        When *year* is not ``None``, a single per-year tag is pushed
        (e.g. ``neurips-2024_model``).

        When *year* is ``None``, every year available locally is first pushed as
        its own individual tag (e.g. ``neurips-2024_model``, ``neurips-2025_model``)
        and then an all-years summary tag (e.g. ``neurips_model``) is pushed
        containing all years' files as layers.  Because OCI blobs are
        content-addressed, the registry deduplicates the files — no data is
        actually stored twice.

        Parameters
        ----------
        conference : str
            Conference name (e.g. ``neurips``).
        year : int, optional
            Conference year (e.g. ``2024``).  When ``None``, all available
            years are uploaded.
        tag : str, optional
            Custom tag.  If ``None``, derived from embedding model, conference and year.
        progress_callback : callable, optional
            Function called with status messages during upload.

        Returns
        -------
        dict
            Upload summary with paper count, embedding count, years, tag, and
            (when multiple years) ``year_tags`` listing the per-year tags pushed.

        Raises
        ------
        RegistryError
            If upload fails or required data is missing.
        """

        _progress = _make_progress_callback(progress_callback)

        # --- Determine embedding model (needed for auto-tag) ---
        embedding_model = self._get_embedding_model_database()
        if not embedding_model:
            raise RegistryError(
                "No embedding model found in local database. "
                "Create embeddings first with 'abstracts-explorer embeddings create'."
            )

        # Determine which years to upload
        if year is not None:
            years = [year]
        else:
            years = self._get_years_for_conference(conference)
            if not years:
                raise RegistryError(
                    f"No data found for conference '{conference}'. Download the conference data first."
                )
            _progress(f"Found years for {conference}: {years}")

        # Build the target tag (for single-year or all-years summary)
        if tag is None:
            tag = _build_tag(conference, year, embedding_model=embedding_model)

        temp_dir = Path(tempfile.mkdtemp())
        try:
            all_files: List[str] = []
            total_papers = 0
            total_embeddings = 0
            total_clustering_cache = 0
            year_tags: List[str] = []

            for yr in years:
                yr_data = self._export_year(conference, yr, temp_dir, _progress)
                yr_files = [str(yr_data["paper_db_path"]), str(yr_data["embeddings_path"])]
                yr_files.append(str(yr_data["clustering_cache_path"]))
                all_files.extend(yr_files)
                total_papers += yr_data["paper_count"]
                total_embeddings += yr_data["embedding_count"]
                total_clustering_cache += yr_data["clustering_cache_count"]

                # When uploading multiple years, push each year as its own tag first
                if year is None:
                    yr_tag = _build_tag(conference, yr, embedding_model=embedding_model)
                    year_tags.append(yr_tag)

                    # Write per-year config
                    yr_config_data = {
                        "version": __version__,
                        "conference": conference,
                        "years": [yr],
                        "paper_count": yr_data["paper_count"],
                        "embedding_count": yr_data["embedding_count"],
                        "clustering_cache_count": yr_data["clustering_cache_count"],
                        "embedding_model": embedding_model,
                    }
                    yr_config_path = temp_dir / f"config-{yr}.json"
                    yr_config_path.write_text(json.dumps(yr_config_data, indent=2))

                    _progress(f"Uploading {yr_tag}...")
                    self._push_tag(
                        conference=conference,
                        years_in_tag=[yr],
                        files=yr_files,
                        config_path=yr_config_path,
                        tag=yr_tag,
                        embedding_model=embedding_model,
                        paper_count=yr_data["paper_count"],
                        embedding_count=yr_data["embedding_count"],
                        progress=_progress,
                    )

            # --- Build all-years (or single-year) config metadata ---
            config_data = {
                "version": __version__,
                "conference": conference,
                "years": years,
                "paper_count": total_papers,
                "embedding_count": total_embeddings,
                "clustering_cache_count": total_clustering_cache,
                "embedding_model": embedding_model,
            }
            config_path = temp_dir / "config.json"
            config_path.write_text(json.dumps(config_data, indent=2))

            # --- Push the final (single-year or all-years summary) tag ---
            _progress(f"Uploading {tag}...")
            self._push_tag(
                conference=conference,
                years_in_tag=years,
                files=all_files,
                config_path=config_path,
                tag=tag,
                embedding_model=embedding_model,
                paper_count=total_papers,
                embedding_count=total_embeddings,
                progress=_progress,
            )

            summary: Dict[str, Any] = {
                "tag": tag,
                "conference": conference,
                "years": years,
                "paper_count": total_papers,
                "embedding_count": total_embeddings,
                "clustering_cache_count": total_clustering_cache,
            }
            if year_tags:
                summary["year_tags"] = year_tags
            return summary

        finally:
            shutil.rmtree(temp_dir, ignore_errors=True)

    def download(
        self,
        conference: str,
        year: Optional[int] = None,
        tag: Optional[str] = None,
        embedding_model: Optional[str] = None,
        progress_callback: Optional[Callable[[str], None]] = None,
        ignore_embedding_model_mismatch: bool = False,
    ) -> Dict[str, Any]:
        """
        Download data for a conference (and optionally a specific year) from the registry.

        Pulls the paper database, embeddings, and clustering cache and
        replaces existing local data for the specified conference and year(s).

        When *year* is ``None``, all years contained in the artifact are
        downloaded.

        Parameters
        ----------
        conference : str
            Conference name (e.g. ``neurips``).
        year : int, optional
            Conference year (e.g. ``2024``).  When ``None``, all years
            in the artifact are imported.
        tag : str, optional
            Custom tag.  If ``None``, derived from embedding model, conference and year.
        embedding_model : str, optional
            Embedding model name used for tag derivation.  When ``None``
            and *tag* is also ``None``, the model is read from the
            ``EMBEDDING_MODEL`` configuration.
            A ``RegistryError`` is raised if the model cannot be determined.
        progress_callback : callable, optional
            Function called with status messages during download.
        ignore_embedding_model_mismatch : bool, optional
            When ``True``, proceed with the download even if the artifact's embedding model
            differs from the configured model.  After a successful import the local embedding
            model metadata is updated to match *embedding_model*.  Only use this option when
            the mismatch is caused by the same model having different names on different
            backends (e.g. LM Studio vs. Ollama).  It also allows tag resolution to fall
            back to an artifact with the same conference/year but a different model name,
            which is required when the registry only publishes the artifact under the
            alternative model name.  Default is ``False``.

        Returns
        -------
        dict
            Download summary with paper count and embedding count.

        Raises
        ------
        EmbeddingModelMismatchError
            If the artifact's embedding model differs from *embedding_model* and
            *ignore_embedding_model_mismatch* is ``False``.
        RegistryError
            If download fails or the embedding model cannot be determined.
        """
        if embedding_model is None:
            embedding_model = get_config().embedding_model
        if not embedding_model:
            raise RegistryError(
                "No embedding model specified and none found in the configuration. "
                "Use --embedding-model to specify the model name."
            )
        if tag is None:
            tag = _build_tag(conference, year, embedding_model=embedding_model)

        _progress = _make_progress_callback(progress_callback)

        target = f"{self.repository}:{tag}"

        # --- 0a. Resolve tag: find the best matching tag in the registry ---
        # The locally-built tag includes the current package version, which may
        # differ from the version used when the artifact was pushed.  Resolve to
        # the closest matching tag so that both the manifest check and the pull
        # use a tag that actually exists.
        resolved_tag = self._find_best_matching_tag(
            tag,
            allow_embedding_model_mismatch=ignore_embedding_model_mismatch,
        )
        if resolved_tag != tag:
            _progress(f"Tag '{tag}' not found in registry; using closest match '{resolved_tag}'")
            tag = resolved_tag
            target = f"{self.repository}:{tag}"

        # --- 0b. Pre-download: check embedding model from manifest labels ---
        # Fail fast before pulling data when the artifact's model does not
        # match and the user has not opted to ignore the mismatch.
        manifest_embedding_model = self._get_manifest_embedding_model(target)
        if manifest_embedding_model and embedding_model:
            if _sanitize_str_for_oci_tag(manifest_embedding_model) != _sanitize_str_for_oci_tag(embedding_model):
                if not ignore_embedding_model_mismatch:
                    raise EmbeddingModelMismatchError(
                        local_model=embedding_model,
                        remote_model=manifest_embedding_model,
                    )

        temp_dir = Path(tempfile.mkdtemp())
        try:
            # --- 1. Pull from oras ---
            _progress(f"Pulling {target}...")

            pulled_files = self._client.pull(target=target, outdir=str(temp_dir))
            _progress(f"Downloaded {len(pulled_files)} files")

            # Read config metadata if available
            metadata: Dict[str, Any] = {}
            for fpath in pulled_files:
                p = Path(fpath)
                if p.name == "config.json":
                    metadata = json.loads(p.read_text())
                    _progress(f"Artifact version: {metadata.get('version', 'unknown')}")
                    break

            # --- 2. Group files by year ---
            # Files are named papers-YYYY.db, embeddings-YYYY.json, and clustering-YYYY.json
            year_files: Dict[int, Dict[str, Path]] = {}
            for fpath in pulled_files:
                p = Path(fpath)
                name = p.name
                if name.startswith("papers-") and name.endswith(".db"):
                    try:
                        yr = int(name[len("papers-") : -len(".db")])
                    except ValueError:
                        logger.warning(f"Skipping file with invalid year format: {name}")
                        continue
                    year_files.setdefault(yr, {})["paper_db"] = p
                elif name.startswith("embeddings-") and name.endswith(".json"):
                    try:
                        yr = int(name[len("embeddings-") : -len(".json")])
                    except ValueError:
                        logger.warning(f"Skipping file with invalid year format: {name}")
                        continue
                    year_files.setdefault(yr, {})["embeddings"] = p
                elif name.startswith("clustering-") and name.endswith(".json"):
                    try:
                        yr = int(name[len("clustering-") : -len(".json")])
                    except ValueError:
                        logger.warning(f"Skipping file with invalid year format: {name}")
                        continue
                    year_files.setdefault(yr, {})["clustering_cache"] = p

            # If user requested a specific year, filter
            if year is not None:
                year_files = {yr: files for yr, files in year_files.items() if yr == year}

            # --- 3. Validate completeness ---
            for yr in sorted(year_files.keys()):
                files = year_files[yr]
                missing = []
                if not files.get("paper_db"):
                    missing.append("paper DB")
                if not files.get("embeddings"):
                    missing.append("embeddings")
                if not files.get("clustering_cache"):
                    missing.append("clustering cache")
                if missing:
                    raise RegistryError(
                        f"Incomplete data for {conference}/{yr}: missing {', '.join(missing)}. "
                        "Cannot import — paper DB, embeddings, and clustering cache must all be present."
                    )

            # --- 4. Import each year ---
            total_papers = 0
            total_embeddings = 0
            total_clustering_cache = 0
            imported_years: List[int] = []

            for yr in sorted(year_files.keys()):
                files = year_files[yr]
                paper_db = files["paper_db"]
                embeddings = files["embeddings"]
                clustering_cache = files["clustering_cache"]

                result = self._import_year(
                    conference,
                    yr,
                    paper_db,
                    embeddings,
                    _progress,
                    embedding_model=embedding_model,
                    ignore_embedding_model_mismatch=ignore_embedding_model_mismatch,
                    clustering_cache_file=clustering_cache,
                )
                total_papers += result["paper_count"]
                total_embeddings += result["embedding_count"]
                total_clustering_cache += result["clustering_cache_count"]
                imported_years.append(yr)

            if not imported_years:
                if year is not None:
                    available = ", ".join(str(yr) for yr in sorted(year_files.keys())) or "none"
                    raise RegistryError(
                        f"Artifact '{tag}' does not contain the requested year {year}. "
                        f"Available years: {available}."
                    )
                _progress("Warning: No data found in artifact to import")

            _progress("Download complete!")
            return {
                "tag": tag,
                "conference": conference,
                "years": imported_years,
                "paper_count": total_papers,
                "embedding_count": total_embeddings,
                "clustering_cache_count": total_clustering_cache,
                "metadata": metadata,
            }

        except RegistryError:
            raise
        except Exception as e:
            raise RegistryError(f"Failed to download: {e}") from e
        finally:
            shutil.rmtree(temp_dir, ignore_errors=True)

    def upload_all(
        self,
        progress_callback: Optional[Callable[[str], None]] = None,
    ) -> List[Dict[str, Any]]:
        """
        Upload data for **all** conferences available locally.

        Each conference is uploaded as a separate OCI artifact with a
        conference-only tag (containing all years for that conference).

        Parameters
        ----------
        progress_callback : callable, optional
            Function called with status messages during upload.

        Returns
        -------
        list of dict
            Upload summaries, one per conference.

        Raises
        ------
        RegistryError
            If no conferences are found or any upload fails.
        """
        from abstracts_explorer.db import DatabaseManager

        with DatabaseManager() as db:
            db.create_tables()
            filters = db.get_conferences()
            conferences = sorted(filters)
        if not conferences:
            raise RegistryError("No conference data found in local database.")

        _progress = _make_progress_callback(progress_callback)

        _progress(f"Found {len(conferences)} conference(s): {conferences}")

        summaries: List[Dict[str, Any]] = []
        for conf in conferences:
            _progress(f"\n--- Uploading {conf} ---")
            summary = self.upload(conference=conf, progress_callback=progress_callback)
            summaries.append(summary)

        return summaries

    def download_all(
        self,
        progress_callback: Optional[Callable[[str], None]] = None,
        ignore_embedding_model_mismatch: bool = False,
    ) -> List[Dict[str, Any]]:
        """
        Download data for **all** conference tags in the registry.

        Lists available tags and downloads every conference-level tag
        (i.e. tags without a year suffix).

        Parameters
        ----------
        progress_callback : callable, optional
            Function called with status messages during download.

        ignore_embedding_model_mismatch : bool, optional
            If True, ignore embedding model mismatches during download.

        Returns
        -------
        list of dict
            Download summaries, one per conference tag.

        Raises
        ------
        RegistryError
            If no tags are found or any download fails.
        """
        tags = self.list_tags()
        if not tags:
            raise RegistryError("No tags found in registry.")

        # Only download conference-level tags (e.g. "chi_model_0.4.1").
        # Year-specific tags (e.g. "chi-2026_model_0.4.1") are subsets of the
        # conference tag and would cause each year to be imported twice.
        conference_tags = [t for t in tags if self._is_conference_level_tag(t)]
        if not conference_tags:
            raise RegistryError("No conference-level tags found in registry.")

        _progress = _make_progress_callback(progress_callback)

        _progress(
            f"Found {len(conference_tags)} conference tag(s) in registry (skipping {len(tags) - len(conference_tags)} year-specific tag(s))"
        )

        summaries: List[Dict[str, Any]] = []
        for tag in sorted(conference_tags):
            _progress(f"\n--- Downloading {tag} ---")
            # Read manifest annotations to derive conference/year
            try:
                info = self.get_artifact_info(tag)
                annotations = info.get("annotations", {})
                conf = annotations.get("com.abstracts-explorer.conference", "")
                years_str = annotations.get("com.abstracts-explorer.years", "")
            except RegistryError:
                conf = ""
                years_str = ""

            if not conf:
                # Fallback: derive conference from tag by splitting at underscore
                # (tag format: "conference[-year]_model" or legacy "conference[-year]")
                base = tag.split("_", 1)[0]
                parts = base.rsplit("-", 1)
                if len(parts) == 2 and parts[1].isdigit():
                    conf = parts[0]
                else:
                    conf = base

            # Determine year from annotations
            yr: Optional[int] = None
            if years_str:
                year_vals = [int(y) for y in years_str.split(",") if y.strip().isdigit()]
                if len(year_vals) == 1:
                    yr = year_vals[0]
                # If multiple years, leave yr=None to download all
            else:
                # Fallback: derive year from tag
                base = tag.split("_", 1)[0]
                parts = base.rsplit("-", 1)
                if len(parts) == 2 and parts[1].isdigit():
                    yr = int(parts[1])

            summary = self.download(
                conference=conf,
                year=yr,
                tag=tag,
                progress_callback=progress_callback,
                ignore_embedding_model_mismatch=ignore_embedding_model_mismatch,
            )
            summaries.append(summary)

        return summaries

    def get_artifact_info(self, tag: str) -> Dict[str, Any]:
        """
        Get metadata about a specific artifact tag.

        Parameters
        ----------
        tag : str
            Tag to inspect.

        Returns
        -------
        dict
            Artifact metadata including version, conference, year, and counts.

        Raises
        ------
        RegistryError
            If the tag is not found or cannot be read.
        """
        try:
            target = f"{self.repository}:{tag}"
            manifest = self._client.get_manifest(target)

            info: Dict[str, Any] = {
                "tag": tag,
                "annotations": manifest.get("annotations", {}),
                "layers": [],
            }

            for layer in manifest.get("layers", []):
                layer_info = {
                    "media_type": layer.get("mediaType", ""),
                    "size": layer.get("size", 0),
                    "annotations": layer.get("annotations", {}),
                }
                info["layers"].append(layer_info)

            return info

        except Exception as e:
            raise RegistryError(f"Failed to get artifact info for '{tag}': {e}") from e

    # ------------------------------------------------------------------
    # GitHub Packages API helpers (deletion)
    # ------------------------------------------------------------------

    def _github_api_headers(self) -> Dict[str, str]:
        """Return HTTP headers for authenticated GitHub API requests."""
        headers: Dict[str, str] = {"Accept": "application/vnd.github+json", "X-GitHub-Api-Version": "2022-11-28"}
        if self.token:
            headers["Authorization"] = f"Bearer {self.token}"
        return headers

    def _list_github_package_versions(self) -> List[Dict[str, Any]]:
        """
        List all versions of the GHCR package via the GitHub Packages API.

        Returns
        -------
        list of dict
            Each entry contains at minimum ``id``, ``name`` (digest), and
            ``metadata.container.tags`` (list of OCI tags for that version).

        Raises
        ------
        RegistryError
            If the API call fails or the registry is not hosted on ``ghcr.io``.
        """
        if not self.registry.lower() == "ghcr.io":
            raise RegistryError(
                f"Deletion via the GitHub Packages API is only supported for 'ghcr.io' registries, "
                f"not '{self.registry}'."
            )

        # self.name is "{owner}/{package_name}" (everything after "ghcr.io/")
        name_parts = self.name.split("/", 1)
        if len(name_parts) != 2 or not name_parts[0] or not name_parts[1]:
            raise RegistryError(
                f"Cannot determine owner and package name from repository '{self.repository}'. "
                "Expected format: 'ghcr.io/{{owner}}/{{package-name}}'."
            )
        owner, package_name = name_parts
        # URL-encode the package name (slashes → %2F)
        package_name_encoded = package_name.replace("/", "%2F")

        headers = self._github_api_headers()
        all_versions: List[Dict[str, Any]] = []
        page = 1
        while True:
            url = (
                f"https://api.github.com/users/{owner}/packages/container"
                f"/{package_name_encoded}/versions?per_page=100&page={page}"
            )
            try:
                response = requests.get(url, headers=headers, timeout=30)
            except requests.RequestException as e:
                raise RegistryError(f"GitHub API request failed: {e}") from e

            if response.status_code == 401:
                raise RegistryError("GitHub API authentication failed. Check that your token is valid.")
            if response.status_code == 403:
                raise RegistryError("GitHub API access forbidden. Ensure your token has the 'delete:packages' scope.")
            if response.status_code == 404:
                # Try org-level endpoint as fallback
                url_org = (
                    f"https://api.github.com/orgs/{owner}/packages/container"
                    f"/{package_name_encoded}/versions?per_page=100&page={page}"
                )
                try:
                    response = requests.get(url_org, headers=headers, timeout=30)
                except requests.RequestException as e:
                    raise RegistryError(f"GitHub API request failed: {e}") from e
                if response.status_code != 200:
                    raise RegistryError(
                        f"GitHub API returned HTTP {response.status_code} for package '{package_name}' "
                        f"under owner/org '{owner}'. Verify the repository path and token permissions."
                    )

            if response.status_code != 200:
                raise RegistryError(f"GitHub API returned HTTP {response.status_code}: {response.text[:200]}")

            page_data = response.json()
            if not page_data:
                break
            all_versions.extend(page_data)
            if len(page_data) < 100:
                break
            page += 1

        return all_versions

    def _delete_github_package_version(self, owner: str, package_name: str, version_id: int) -> None:
        """
        Delete a single package version via the GitHub Packages API.

        Parameters
        ----------
        owner : str
            GitHub username or organisation name.
        package_name : str
            Package name (e.g. ``abstracts-data``).
        version_id : int
            Numeric version ID returned by the list-versions endpoint.

        Raises
        ------
        RegistryError
            If the deletion API call fails.
        """
        package_name_encoded = package_name.replace("/", "%2F")
        headers = self._github_api_headers()

        # Try user endpoint first, fall back to org endpoint on 404.
        for endpoint in ("users", "orgs"):
            url = (
                f"https://api.github.com/{endpoint}/{owner}/packages/container"
                f"/{package_name_encoded}/versions/{version_id}"
            )
            try:
                response = requests.delete(url, headers=headers, timeout=30)
            except requests.RequestException as e:
                raise RegistryError(f"GitHub API request failed: {e}") from e

            if response.status_code == 404 and endpoint == "users":
                # Package might be org-owned — try org endpoint
                continue
            if response.status_code in (204, 200):
                return
            raise RegistryError(
                f"Failed to delete package version {version_id}: "
                f"HTTP {response.status_code} — {response.text[:200]}"
            )

    def _is_safe_untagged_data_artifact(
        self,
        digest: str,
        progress: Callable[[str], None],
    ) -> bool:
        """
        Check whether an untagged manifest is an orphaned data artifact safe to delete.

        Untagged versions are only deleted after verifying that the manifest

        * can be fetched by digest,
        * is a single artifact manifest (not an image index referencing child
          manifests),
        * is not an attestation/referrer artifact (has no ``subject``), and
        * carries abstracts-explorer manifest annotations.

        Any manifest that cannot be positively identified as an orphaned data
        artifact is considered unsafe and skipped.

        Parameters
        ----------
        digest : str
            Manifest digest (e.g. ``sha256:...``) of the untagged version.
        progress : callable
            Progress message callback.

        Returns
        -------
        bool
            ``True`` when the manifest is verified as safe to delete.
        """
        target = f"{self.repository}@{digest}"
        try:
            manifest = self._client.get_manifest(target)
        except Exception as e:
            progress(f"  Skipping {digest}: cannot fetch manifest for verification ({e}).")
            return False

        media_type = str(manifest.get("mediaType", "")).lower()
        if "index" in media_type or manifest.get("manifests"):
            progress(f"  Skipping {digest}: manifest is an index referencing child manifests.")
            return False

        if manifest.get("subject"):
            progress(f"  Skipping {digest}: artifact is an attestation/referrer (has subject).")
            return False

        annotations = manifest.get("annotations") or manifest.get("labels") or {}
        if not any(str(key).startswith("com.abstracts-explorer.") for key in annotations):
            progress(f"  Skipping {digest}: not an abstracts-explorer data artifact (missing annotations).")
            return False

        return True

    def _verify_untagged_versions(
        self,
        candidates: List[Dict[str, Any]],
        progress: Callable[[str], None],
    ) -> List[Dict[str, Any]]:
        """
        Verify untagged candidate versions immediately before deleting them.

        Re-fetches the package versions so stale metadata cannot cause an
        accidentally tagged version to be deleted, then verifies each
        candidate's manifest with :meth:`_is_safe_untagged_data_artifact`.

        Parameters
        ----------
        candidates : list of dict
            Untagged package version entries from the GitHub Packages API.
        progress : callable
            Progress message callback.

        Returns
        -------
        list of dict
            The subset of *candidates* that were verified as safe to delete,
            using the freshly fetched metadata.

        Raises
        ------
        RegistryError
            If the GitHub Packages API call fails during verification.
        """
        if not candidates:
            return []

        progress("Verifying untagged versions before deletion …")
        fresh_versions = self._list_github_package_versions()
        fresh_by_digest = {v.get("name"): v for v in fresh_versions if v.get("name")}

        verified: List[Dict[str, Any]] = []
        for candidate in candidates:
            version_id = candidate.get("id")
            digest = candidate.get("name", "")
            fresh = fresh_by_digest.get(digest)
            if fresh is None:
                progress(f"  Skipping version {version_id} ({digest}): not found in refreshed listing.")
                continue

            fresh_tags = fresh.get("metadata", {}).get("container", {}).get("tags", [])
            if fresh_tags:
                progress(f"  Skipping version {version_id} ({digest}): now tagged {fresh_tags}.")
                continue

            if not self._is_safe_untagged_data_artifact(digest, progress):
                continue

            verified.append(fresh)

        progress(f"  {len(verified)} of {len(candidates)} untagged version(s) verified as safe to delete.")
        return verified

    def delete_old_versions(
        self,
        below_version: Optional[str] = None,
        conference: Optional[str] = None,
        dry_run: bool = False,
        progress_callback: Optional[Callable[[str], None]] = None,
        include_untagged: bool = False,
    ) -> List[Dict[str, Any]]:
        """
        Delete registry package versions below a threshold and/or untagged versions.

        Uses the `GitHub Packages API
        <https://docs.github.com/en/rest/packages/packages>`_ to list and
        delete container image versions.  Tagged versions are only considered
        when *below_version* is given and they carry tags matching the
        abstracts-explorer tag format (``{conference}[-{year}]_{model}_{version}``).

        When *include_untagged* is ``True``, untagged (dangling) versions are
        also deleted.  Each untagged candidate is verified immediately before
        deletion: the version list is re-fetched to confirm the version is
        still untagged, and its manifest is checked to ensure it is an
        orphaned data artifact rather than an index or attestation/referrer.

        Parameters
        ----------
        below_version : str, optional
            Threshold version string (PEP 440). Versions **strictly older**
            than this value are deleted.  Example: ``"0.4.0"`` deletes all
            versions tagged with a version < 0.4.0.  When ``None``, no tagged
            versions are deleted (only untagged versions if requested).
        conference : str, optional
            When provided, only tags whose base component starts with
            *conference* (case-insensitive) are examined.  Tags for other
            conferences are ignored.  Cannot be combined with
            *include_untagged*, because untagged versions carry no conference
            information.
        dry_run : bool, optional
            When ``True``, log which versions *would* be deleted but perform
            no actual deletions (default: ``False``).
        progress_callback : callable, optional
            Function called with status messages during the operation.
        include_untagged : bool, optional
            When ``True``, also delete verified untagged (dangling) versions
            (default: ``False``).

        Returns
        -------
        list of dict
            One entry per deleted (or, in dry-run mode, would-be-deleted)
            version.  Each dict contains ``version_id``, ``tags``, and
            ``version`` (``None`` for untagged versions) and ``digest``.

        Raises
        ------
        RegistryError
            If the registry is not hosted on ``ghcr.io`` or if the GitHub API
            call fails.
        ValueError
            If neither *below_version* nor *include_untagged* is provided, if
            *below_version* is not a valid PEP 440 version string, or if
            *include_untagged* is combined with *conference*.
        """
        if below_version is None and not include_untagged:
            raise ValueError("Provide 'below_version' and/or 'include_untagged'.")
        if include_untagged and conference is not None:
            raise ValueError("'include_untagged' cannot be combined with a conference filter.")

        threshold: Optional[Version] = None
        if below_version is not None:
            try:
                threshold = Version(below_version)
            except InvalidVersion as e:
                raise ValueError(f"Invalid version string '{below_version}': {e}") from e

        _progress = _make_progress_callback(progress_callback)

        _progress(f"Fetching package versions from GitHub Packages API ({self.repository}) …")
        all_versions = self._list_github_package_versions()
        _progress(f"Found {len(all_versions)} package version(s) in registry.")

        # Determine owner / package name for deletion calls
        name_parts = self.name.split("/", 1)
        owner, package_name = name_parts[0], name_parts[1]

        deleted: List[Dict[str, Any]] = []
        untagged_candidates: List[Dict[str, Any]] = []

        for pkg_version in all_versions:
            version_id: int = pkg_version["id"]
            tags: List[str] = pkg_version.get("metadata", {}).get("container", {}).get("tags", [])

            if not tags:
                if include_untagged:
                    untagged_candidates.append(pkg_version)
                continue

            if threshold is None:
                # Only untagged versions were requested.
                continue

            # A package version may carry multiple tags.  Only delete when
            # *all* tags on the version are old (and match the conference
            # filter), otherwise deleting would remove newer/other artifacts.
            matched_tags: List[Tuple[str, Version]] = []
            all_tags_old = True
            all_tags_match_conference = True
            conf_prefix = _sanitize_str_for_oci_tag(conference) if conference is not None else None
            for tag in tags:
                base = tag.split("_", 1)[0]
                if conf_prefix is not None and not (base == conf_prefix or base.startswith(conf_prefix + "-")):
                    all_tags_match_conference = False
                tag_version = _parse_version_from_tag(tag)
                if tag_version is None or tag_version >= threshold:
                    all_tags_old = False
                else:
                    matched_tags.append((tag, tag_version))

            should_delete = bool(matched_tags) and all_tags_old and all_tags_match_conference
            if not should_delete:
                continue

            tag_summary = ", ".join(f"{t} (v{v})" for t, v in matched_tags)
            if dry_run:
                _progress(f"  [dry-run] Would delete version {version_id}: {tag_summary}")
            else:
                _progress(f"  Deleting version {version_id}: {tag_summary} …")
                self._delete_github_package_version(owner, package_name, version_id)
                _progress(f"  ✓ Deleted version {version_id}.")

            deleted.append(
                {
                    "version_id": version_id,
                    "tags": tags,
                    "version": str(matched_tags[0][1]) if matched_tags else None,
                }
            )

        if untagged_candidates:
            verified = self._verify_untagged_versions(untagged_candidates, _progress)
            for pkg_version in verified:
                version_id = pkg_version["id"]
                digest = pkg_version.get("name", "")
                if dry_run:
                    _progress(f"  [dry-run] Would delete untagged version {version_id} ({digest}).")
                else:
                    _progress(f"  Deleting untagged version {version_id} ({digest}) …")
                    self._delete_github_package_version(owner, package_name, version_id)
                    _progress(f"  ✓ Deleted untagged version {version_id}.")

                deleted.append(
                    {
                        "version_id": version_id,
                        "tags": [],
                        "version": None,
                        "digest": digest,
                    }
                )

        action = "would be deleted" if dry_run else "deleted"
        _progress(f"\nDone. {len(deleted)} version(s) {action}.")
        return deleted


__all__ = [
    "PAPER_DB_MEDIA_TYPE",
    "EMBEDDING_DB_MEDIA_TYPE",
    "CLUSTERING_CACHE_MEDIA_TYPE",
    "CONFIG_MEDIA_TYPE",
    "RegistryError",
    "EmbeddingModelMismatchError",
    "RegistryClient",
]
