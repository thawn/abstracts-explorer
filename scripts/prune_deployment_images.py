#!/usr/bin/env python3
"""Prune obsolete deployment container images from GitHub Container Registry.

This script is a standalone maintainer tool for the ``abstracts-explorer``
deployment image. It is intentionally independent of the ``abstracts-data``
registry code (``abstracts_explorer.oci_registry`` and the ``registry`` CLI
commands), which must remain unchanged.

Untagged versions in GHCR are not necessarily garbage: every multi-arch tag
references platform child manifests that carry no tags of their own. This
script therefore never deletes untagged versions. It only deletes *tagged*
versions whose tags are all disposable (``sha-*``, legacy ``sha256-*``,
closed ``pr-*``, and their ``-profiling`` variants) while protecting
``latest``, ``main``, ``develop``, semver releases, open pull-request images,
and any digest still referenced as a child of a kept tagged index.

The default is a read-only plan. Deleting requires ``--yes``.

Usage::

    uv run python scripts/prune_deployment_images.py
    uv run python scripts/prune_deployment_images.py --dry-run
    uv run python scripts/prune_deployment_images.py --yes
    uv run python scripts/prune_deployment_images.py --report-broken
    uv run python scripts/prune_deployment_images.py --dry-run --no-progress
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from typing import Any, Callable, Iterable, Optional
from urllib.parse import quote

import requests
from tqdm import tqdm

_GITHUB_API = "https://api.github.com"
_GITHUB_ACCEPT = "application/vnd.github+json"
_API_VERSION = "2022-11-28"
_REGISTRY_ACCEPT = ", ".join(
    [
        "application/vnd.oci.image.index.v1+json",
        "application/vnd.docker.distribution.manifest.list.v2+json",
        "application/vnd.oci.image.manifest.v1+json",
        "application/vnd.docker.distribution.manifest.v2+json",
    ]
)
_PROTECTED_BRANCHES = frozenset({"latest", "main", "develop"})
_SEMVER_RE = re.compile(r"^\d+(?:\.\d+){0,2}(?:-RC\d+)?$", re.IGNORECASE)
_SHA_RE = re.compile(r"^sha-[0-9a-f]+$")
_LEGACY_SHA256_RE = re.compile(r"^sha256-[0-9a-f]{64}$")
_PR_RE = re.compile(r"^pr-(\d+)$")
_LINK_NEXT_RE = re.compile(r'<([^>]+)>;\s*rel="next"')
_PROFILING_SUFFIX = "-profiling"
_DEFAULT_SCAN_WORKERS = 16
_RETRY_ATTEMPTS = 3
_RETRY_BACKOFF_SECONDS = 1.0
_DELETE_RETRY_ATTEMPTS = 4
_DELETE_RETRY_BACKOFF_SECONDS = 2.0
_TRANSIENT_STATUSES = frozenset({500, 502, 503, 504})
_SCAN_PROGRESS_INTERVAL = 100


class RateLimitError(RuntimeError):
    """Raised when the GitHub API rate limit prevents further deletions."""


@dataclass(frozen=True)
class PlannedVersion:
    """A package version selected for deletion or kept, with its tags."""

    version_id: int
    digest: str
    tags: tuple[str, ...]
    created_at: str


@dataclass
class Plan:
    """Result of classifying all package versions against the cleanup policy."""

    to_delete: list[PlannedVersion]
    kept: list[PlannedVersion]
    untagged: int
    deferred: int
    remaining: int


def _base_tag(tag: str) -> str:
    """Return the tag without the profiling suffix."""
    if tag.endswith(_PROFILING_SUFFIX):
        return tag[: -len(_PROFILING_SUFFIX)]
    return tag


def classify_tag(tag: str, open_prs: set[int]) -> str:
    """
    Classify a single container tag.

    Parameters
    ----------
    tag : str
        Container tag, optionally ending in ``-profiling``.
    open_prs : set of int
        Numbers of currently open pull requests.

    Returns
    -------
    str
        ``"protected"``, ``"open-pr"``, or ``"disposable"``. Unknown tags are
        treated as protected so new tag schemes are never deleted accidentally.
    """
    base = _base_tag(tag)
    if base in _PROTECTED_BRANCHES or _SEMVER_RE.match(base):
        return "protected"
    pr_match = _PR_RE.match(base)
    if pr_match:
        return "open-pr" if int(pr_match.group(1)) in open_prs else "disposable"
    if _SHA_RE.match(base) or _LEGACY_SHA256_RE.match(base):
        return "disposable"
    return "protected"


def _version_tags(version: dict[str, Any]) -> tuple[str, ...]:
    tags = version.get("metadata", {}).get("container", {}).get("tags") or []
    return tuple(str(tag) for tag in tags)


def _parse_timestamp(value: str) -> datetime:
    return datetime.fromisoformat(value.replace("Z", "+00:00"))


def _has_closed_pr_tag(tags: Iterable[str], open_prs: set[int]) -> bool:
    for tag in tags:
        pr_match = _PR_RE.match(_base_tag(tag))
        if pr_match and int(pr_match.group(1)) not in open_prs:
            return True
    return False


def _planned(version: dict[str, Any]) -> PlannedVersion:
    return PlannedVersion(
        version_id=int(version["id"]),
        digest=str(version.get("name", "")),
        tags=_version_tags(version),
        created_at=str(version.get("created_at", "")),
    )


def build_plan(
    versions: list[dict[str, Any]],
    open_prs: set[int],
    now: datetime,
    min_age_minutes: int,
    max_deletions: int,
) -> Plan:
    """
    Classify package versions and select the ones that are safe to delete.

    Parameters
    ----------
    versions : list of dict
        Package version entries from the GitHub Packages API.
    open_prs : set of int
        Numbers of currently open pull requests.
    now : datetime
        Reference time for the minimum-age guard.
    min_age_minutes : int
        Minimum age for ``sha-*`` versions that do not carry a closed-PR tag.
        Closed-PR versions are always eligible immediately.
    max_deletions : int
        Maximum number of versions to select, oldest first.

    Returns
    -------
    Plan
        Selected, kept, untagged, deferred, and remaining counts.
    """
    candidates: list[tuple[datetime, PlannedVersion]] = []
    kept: list[PlannedVersion] = []
    untagged = 0
    deferred = 0

    for version in versions:
        tags = _version_tags(version)
        if not tags:
            untagged += 1
            continue

        kinds = {classify_tag(tag, open_prs) for tag in tags}
        if "protected" in kinds or "open-pr" in kinds:
            kept.append(_planned(version))
            continue

        created = _parse_timestamp(str(version.get("created_at", "")))
        if not _has_closed_pr_tag(tags, open_prs):
            age_minutes = (now - created).total_seconds() / 60
            if age_minutes < min_age_minutes:
                deferred += 1
                continue

        candidates.append((created, _planned(version)))

    candidates.sort(key=lambda item: item[0])
    remaining = max(0, len(candidates) - max_deletions)
    selected = [entry for _, entry in candidates[:max_deletions]]

    return Plan(
        to_delete=selected,
        kept=kept,
        untagged=untagged,
        deferred=deferred,
        remaining=remaining,
    )


def _github_headers(token: str) -> dict[str, str]:
    return {
        "Authorization": f"Bearer {token}",
        "Accept": _GITHUB_ACCEPT,
        "X-GitHub-Api-Version": _API_VERSION,
    }


def _next_link(link_header: Optional[str]) -> Optional[str]:
    if not link_header:
        return None
    match = _LINK_NEXT_RE.search(link_header)
    return match.group(1) if match else None


def fetch_open_pr_numbers(
    session: requests.Session,
    repo: str,
    token: str,
    show_progress: bool = True,
) -> set[int]:
    """
    Fetch the numbers of currently open pull requests.

    Parameters
    ----------
    session : requests.Session
        HTTP session.
    repo : str
        Repository in ``owner/name`` form.
    token : str
        GitHub API token.
    show_progress : bool, optional
        Show a tqdm progress bar (default: True).

    Returns
    -------
    set of int
        Open pull request numbers.

    Raises
    ------
    requests.RequestException
        If the GitHub API request fails. Callers must abort rather than assume
        that all pull requests are closed.
    """
    url: Optional[str] = f"{_GITHUB_API}/repos/{repo}/pulls"
    params: Optional[dict[str, Any]] = {"state": "open", "per_page": 100}
    numbers: set[int] = set()
    with tqdm(
        desc="Fetching open pull requests",
        unit="PR",
        disable=not show_progress,
        mininterval=1.0,
    ) as progress:
        while url:
            response = session.get(url, headers=_github_headers(token), params=params, timeout=30)
            response.raise_for_status()
            page = response.json()
            for pull in page:
                numbers.add(int(pull["number"]))
            progress.update(len(page))
            url = _next_link(response.headers.get("Link"))
            params = None
    return numbers


def _paginate(
    session: requests.Session,
    url: str,
    token: str,
    desc: str = "Fetching package versions",
    show_progress: bool = True,
) -> list[dict[str, Any]]:
    entries: list[dict[str, Any]] = []
    next_url: Optional[str] = url
    params: Optional[dict[str, Any]] = {"per_page": 100}
    with tqdm(desc=desc, unit="version", disable=not show_progress, mininterval=1.0) as progress:
        while next_url:
            response = session.get(next_url, headers=_github_headers(token), params=params, timeout=30)
            response.raise_for_status()
            page = response.json()
            if not page:
                break
            entries.extend(page)
            progress.update(len(page))
            next_url = _next_link(response.headers.get("Link"))
            params = None
    return entries


def list_package_versions(
    session: requests.Session,
    owner: str,
    package: str,
    token: str,
    show_progress: bool = True,
) -> list[dict[str, Any]]:
    """
    List every version of a container package.

    Parameters
    ----------
    session : requests.Session
        HTTP session.
    owner : str
        User or organisation that owns the package.
    package : str
        Package name.
    token : str
        GitHub API token.
    show_progress : bool, optional
        Show a tqdm progress bar (default: True).

    Returns
    -------
    list of dict
        Package version entries from the GitHub Packages API.
    """
    encoded = quote(package, safe="")
    last_error: Optional[Exception] = None
    for endpoint in ("users", "orgs"):
        url = f"{_GITHUB_API}/{endpoint}/{owner}/packages/container/{encoded}/versions"
        try:
            return _paginate(session, url, token, show_progress=show_progress)
        except requests.HTTPError as exc:
            response = exc.response
            if response is not None and response.status_code == 404 and endpoint == "users":
                continue
            last_error = exc
            break
    if last_error is not None:
        raise last_error
    raise RuntimeError(f"Package '{owner}/{package}' was not found")


def _retry_delay(response: Optional[requests.Response], attempt: int, backoff_seconds: float) -> float:
    retry_after = response.headers.get("Retry-After") if response is not None else None
    if retry_after:
        try:
            return min(float(retry_after), 60.0)
        except ValueError:
            pass
    return backoff_seconds * (2**attempt)


def _request_with_retries(
    session: requests.Session,
    method: str,
    url: str,
    headers: dict[str, str],
    attempts: int,
    backoff_seconds: float,
    timeout: int = 30,
) -> requests.Response:
    """Send a request, retrying transient server errors with backoff."""
    caller = getattr(session, method.lower())
    for attempt in range(attempts):
        last_attempt = attempt == attempts - 1
        try:
            response = caller(url, headers=headers, timeout=timeout)
        except requests.RequestException:
            if last_attempt:
                raise
            time.sleep(backoff_seconds * (2**attempt))
            continue
        if response.status_code in _TRANSIENT_STATUSES and not last_attempt:
            time.sleep(_retry_delay(response, attempt, backoff_seconds))
            continue
        return response
    raise RuntimeError("unreachable retry loop")


def _delete_version(
    session: requests.Session,
    owner: str,
    package: str,
    token: str,
    version_id: int,
) -> str:
    encoded = quote(package, safe="")
    headers = _github_headers(token)
    for endpoint in ("users", "orgs"):
        url = f"{_GITHUB_API}/{endpoint}/{owner}/packages/container/{encoded}/versions/{version_id}"
        response = _request_with_retries(
            session,
            "DELETE",
            url,
            headers,
            attempts=_DELETE_RETRY_ATTEMPTS,
            backoff_seconds=_DELETE_RETRY_BACKOFF_SECONDS,
        )
        if response.status_code == 404 and endpoint == "users":
            continue
        if response.status_code in (200, 204):
            return "deleted"
        if response.status_code in (403, 429):
            raise RateLimitError(
                f"GitHub API rate limit reached while deleting version {version_id} "
                f"(HTTP {response.status_code})."
            )
        response.raise_for_status()
    return "missing"


def _registry_pull_token(
    session: requests.Session,
    registry: str,
    repository: str,
    token: str,
    owner: str,
) -> str:
    url = f"https://{registry}/token?scope=repository:{repository}:pull"
    response = session.get(url, timeout=30)
    if response.status_code == 200:
        return str(response.json()["token"])
    if not token:
        response.raise_for_status()
    response = session.get(url, auth=(owner, token), timeout=30)
    response.raise_for_status()
    return str(response.json()["token"])


def _get_manifest(
    session: requests.Session,
    registry: str,
    repository: str,
    reference: str,
    pull_token: str,
    raise_on_error: bool = False,
) -> Optional[dict[str, Any]]:
    url = f"https://{registry}/v2/{repository}/manifests/{reference}"
    headers = {"Authorization": f"Bearer {pull_token}", "Accept": _REGISTRY_ACCEPT}
    try:
        response = _request_with_retries(
            session,
            "GET",
            url,
            headers,
            attempts=_RETRY_ATTEMPTS,
            backoff_seconds=_RETRY_BACKOFF_SECONDS,
        )
    except requests.RequestException:
        if raise_on_error:
            raise
        return None
    if response.status_code != 200:
        if raise_on_error:
            response.raise_for_status()
        return None
    try:
        return response.json()
    except ValueError:
        if raise_on_error:
            raise requests.HTTPError(f"Invalid manifest JSON for {reference}")
        return None


def collect_reachable_child_digests(
    session: requests.Session,
    registry: str,
    repository: str,
    digests: set[str],
    token: str,
    owner: str,
    show_progress: bool = True,
) -> set[str]:
    """
    Collect child manifest digests referenced by kept tagged indexes.

    Parameters
    ----------
    session : requests.Session
        HTTP session.
    registry : str
        Container registry host, e.g. ``ghcr.io``.
    repository : str
        Repository path, e.g. ``thawn/abstracts-explorer``.
    digests : set of str
        Digests of kept tagged versions.
    token : str
        GitHub API token, used for authenticated registries.
    owner : str
        Registry account name used for token exchange.
    show_progress : bool, optional
        Show a tqdm progress bar (default: True).

    Returns
    -------
    set of str
        Digests referenced by kept indexes.

    Raises
    ------
    requests.RequestException
        If a kept index cannot be fetched after retries. Callers must abort
        deletion because the child guard could not be verified.
    """
    try:
        pull_token = _registry_pull_token(session, registry, repository, token, owner)
    except requests.RequestException as exc:
        print(f"Warning: could not obtain registry token ({exc}); skipping child guard.", file=sys.stderr)
        return set()

    reachable: set[str] = set()
    with tqdm(
        total=len(digests),
        desc="Checking kept indexes",
        unit="index",
        disable=not show_progress,
        mininterval=1.0,
    ) as progress:
        for digest in sorted(digests):
            manifest = _get_manifest(session, registry, repository, digest, pull_token, raise_on_error=True)
            if manifest:
                for child in manifest.get("manifests", []) or []:
                    child_digest = child.get("digest")
                    if child_digest:
                        reachable.add(str(child_digest))
            progress.update(1)
            progress.set_postfix(children=len(reachable))
    return reachable


def _manifest_exists(
    session: requests.Session,
    registry: str,
    repository: str,
    reference: str,
    pull_token: str,
) -> Optional[bool]:
    url = f"https://{registry}/v2/{repository}/manifests/{reference}"
    headers = {"Authorization": f"Bearer {pull_token}", "Accept": _REGISTRY_ACCEPT}
    for attempt in range(_RETRY_ATTEMPTS):
        last_attempt = attempt == _RETRY_ATTEMPTS - 1
        try:
            response = session.head(url, headers=headers, timeout=30)
            if response.status_code == 405:
                response = session.get(url, headers=headers, timeout=30)
        except requests.RequestException:
            if last_attempt:
                return None
            time.sleep(_RETRY_BACKOFF_SECONDS * (2**attempt))
            continue
        if response.status_code == 200:
            return True
        if response.status_code == 404:
            return False
        if response.status_code in (429, 500, 502, 503, 504) and not last_attempt:
            time.sleep(_RETRY_BACKOFF_SECONDS * (2**attempt))
            continue
        return None
    return None


def _scan_broken_version(
    session: requests.Session,
    registry: str,
    repository: str,
    digest: str,
    tags: tuple[str, ...],
    pull_token: str,
) -> Optional[dict[str, Any]]:
    manifest = _get_manifest(session, registry, repository, digest, pull_token)
    if not manifest or not manifest.get("manifests"):
        return None
    missing: list[str] = []
    for child in manifest["manifests"]:
        child_digest = child.get("digest")
        if not child_digest:
            continue
        if _manifest_exists(session, registry, repository, str(child_digest), pull_token) is False:
            missing.append(str(child_digest))
    if not missing:
        return None
    return {"digest": digest, "tags": list(tags), "missing_children": missing}


def _update_scan_progress(
    progress: Any,
    completed: int,
    total: int,
    broken: int,
    last_update: int,
    interval: int = _SCAN_PROGRESS_INTERVAL,
) -> int:
    """Refresh the broken-tag progress bar every *interval* manifests."""
    if completed == total or completed - last_update >= interval:
        progress.update(completed - last_update)
        progress.set_postfix(broken=broken)
        return completed
    return last_update


def find_broken_tags(
    session: requests.Session,
    registry: str,
    repository: str,
    versions: list[dict[str, Any]],
    token: str,
    owner: str,
    max_workers: int = _DEFAULT_SCAN_WORKERS,
    show_progress: bool = True,
    session_factory: Optional[Callable[[], requests.Session]] = None,
) -> list[dict[str, Any]]:
    """
    Find tagged versions whose index references missing child manifests.

    Parameters
    ----------
    session : requests.Session
        HTTP session used to obtain the registry pull token.
    registry : str
        Container registry host.
    repository : str
        Repository path.
    versions : list of dict
        Package version entries.
    token : str
        GitHub API token.
    owner : str
        Registry account name used for token exchange.
    max_workers : int, optional
        Number of parallel manifest scans (default: 16).
    show_progress : bool, optional
        Show a tqdm progress bar (default: True).
    session_factory : callable, optional
        Factory for per-thread HTTP sessions (default: ``requests.Session``).

    Returns
    -------
    list of dict
        One entry per broken version with its tags and missing child digests,
        sorted by manifest digest.
    """
    try:
        pull_token = _registry_pull_token(session, registry, repository, token, owner)
    except requests.RequestException as exc:
        print(f"Warning: could not obtain registry token for broken-tag scan ({exc}).", file=sys.stderr)
        return []

    candidates: list[tuple[str, tuple[str, ...]]] = []
    seen: set[str] = set()
    for version in versions:
        tags = _version_tags(version)
        digest = str(version.get("name", ""))
        if not tags or not digest or digest in seen:
            continue
        seen.add(digest)
        candidates.append((digest, tags))

    factory = session_factory or requests.Session
    thread_state = threading.local()

    def worker(item: tuple[str, tuple[str, ...]]) -> Optional[dict[str, Any]]:
        local_session = getattr(thread_state, "session", None)
        if local_session is None:
            local_session = factory()
            thread_state.session = local_session
        digest, tags = item
        return _scan_broken_version(local_session, registry, repository, digest, tags, pull_token)

    broken: list[dict[str, Any]] = []
    total = len(candidates)
    with ThreadPoolExecutor(max_workers=max(1, max_workers)) as executor:
        futures = {executor.submit(worker, item): item for item in candidates}
        with tqdm(
            total=total,
            desc="Scanning tagged manifests",
            unit="manifest",
            disable=not show_progress,
            mininterval=1.0,
        ) as progress:
            completed = 0
            last_update = 0
            for future in as_completed(futures):
                result = future.result()
                if result is not None:
                    broken.append(result)
                completed += 1
                last_update = _update_scan_progress(progress, completed, total, len(broken), last_update)
    broken.sort(key=lambda entry: entry["digest"])
    return broken


def _suggest_git_tag(tag: str) -> Optional[str]:
    base = _base_tag(tag)
    if _SEMVER_RE.match(base) and base.count(".") == 2:
        return f"v{base}"
    return None


def _write_output(path: str, payload: dict[str, Any]) -> None:
    with open(path, "w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, sort_keys=True)
        handle.write("\n")


def _plan_payload(
    args: argparse.Namespace,
    plan: Plan,
    open_prs: set[int],
    total: int,
    broken: list[dict[str, Any]],
    deleted: Optional[int] = None,
    missing: Optional[int] = None,
    stopped_reason: Optional[str] = None,
    failed_version_id: Optional[int] = None,
) -> dict[str, Any]:
    remaining_after_run = None
    if deleted is not None:
        remaining_after_run = max(0, len(plan.to_delete) - deleted - (missing or 0))
    broken_payload = [
        {
            **entry,
            "suggested_git_tags": [git for git in (_suggest_git_tag(tag) for tag in entry["tags"]) if git],
        }
        for entry in broken
    ]
    return {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "repository": f"{args.owner}/{args.package}",
        "registry": args.registry,
        "dry_run": bool(args.dry_run),
        "min_age_minutes": args.min_age_minutes,
        "max_deletions": args.max_deletions,
        "open_prs": sorted(open_prs),
        "counts": {
            "total_versions": total,
            "to_delete": len(plan.to_delete),
            "kept": len(plan.kept),
            "untagged_skipped": plan.untagged,
            "deferred_recent": plan.deferred,
            "remaining_beyond_cap": plan.remaining,
        },
        "result": {
            "deleted": deleted,
            "missing": missing,
            "remaining": remaining_after_run,
            "stopped_reason": stopped_reason,
            "failed_version_id": failed_version_id,
        },
        "to_delete": [asdict(entry) for entry in plan.to_delete],
        "kept": [asdict(entry) for entry in plan.kept],
        "broken": broken_payload,
    }


def _print_summary(
    plan: Plan,
    total: int,
    open_prs: set[int],
    output_path: str,
    deleted: Optional[int] = None,
    missing: Optional[int] = None,
    stopped_reason: Optional[str] = None,
    remaining_after_run: Optional[int] = None,
) -> None:
    remaining = f" (remaining beyond cap: {plan.remaining})" if plan.remaining else ""
    print(f"Plan written to {output_path}")
    print(f"  versions: {total}")
    print(f"  to delete: {len(plan.to_delete)}{remaining}")
    print(f"  kept: {len(plan.kept)}")
    print(f"  untagged skipped: {plan.untagged}")
    if plan.deferred:
        print(f"  deferred recent: {plan.deferred}")
    print(f"  open pull requests: {sorted(open_prs)}")
    if deleted is not None:
        print(f"  deleted: {deleted}")
        print(f"  already gone: {missing}")
        if remaining_after_run is not None:
            print(f"  remaining after run: {remaining_after_run}")
    if stopped_reason:
        print(f"  stopped: {stopped_reason}")


def parse_args(argv: Optional[list[str]] = None) -> argparse.Namespace:
    """
    Parse command-line arguments.

    Parameters
    ----------
    argv : list of str, optional
        Argument list. Defaults to ``sys.argv[1:]``.

    Returns
    -------
    argparse.Namespace
        Parsed arguments.
    """
    parser = argparse.ArgumentParser(
        description=(
            "Delete obsolete deployment container images from GHCR while protecting "
            "multi-arch child manifests, releases, and open pull-request images."
        )
    )
    parser.add_argument("--owner", default="thawn", help="Package owner (default: thawn).")
    parser.add_argument("--package", default="abstracts-explorer", help="Package name (default: abstracts-explorer).")
    parser.add_argument(
        "--repo",
        default="thawn/abstracts-explorer",
        help="GitHub repository used to look up open pull requests (default: thawn/abstracts-explorer).",
    )
    parser.add_argument("--registry", default="ghcr.io", help="Container registry host (default: ghcr.io).")
    parser.add_argument(
        "--token",
        default=os.environ.get("GH_TOKEN") or os.environ.get("GITHUB_TOKEN"),
        help="GitHub API token. Defaults to GH_TOKEN or GITHUB_TOKEN.",
    )
    parser.add_argument(
        "--dry-run", action="store_true", help="Only compute and write the plan; never delete anything."
    )
    parser.add_argument("--yes", "-y", action="store_true", help="Required to actually delete versions.")
    parser.add_argument(
        "--min-age-minutes",
        type=int,
        default=60,
        help="Minimum age for sha-only versions without a closed-PR tag (default: 60).",
    )
    parser.add_argument(
        "--max-deletions",
        type=int,
        default=500,
        help="Maximum versions to delete per run, oldest first (default: 500).",
    )
    parser.add_argument(
        "--max-workers",
        type=int,
        default=_DEFAULT_SCAN_WORKERS,
        help=f"Parallel workers for the broken-tag scan (default: {_DEFAULT_SCAN_WORKERS}).",
    )
    parser.add_argument(
        "--output",
        default="prune-plan.json",
        help="Write the plan and results as JSON to this path (default: prune-plan.json).",
    )
    parser.add_argument("--report-broken", action="store_true", help="Report tagged indexes with missing children.")
    parser.add_argument("--no-progress", action="store_true", help="Disable tqdm progress bars.")
    return parser.parse_args(argv)


def run(args: argparse.Namespace, session: requests.Session, now: Optional[datetime] = None) -> int:
    """
    Execute the cleanup workflow.

    Parameters
    ----------
    args : argparse.Namespace
        Parsed command-line arguments.
    session : requests.Session
        HTTP session used for GitHub and registry calls.
    now : datetime, optional
        Reference time for the minimum-age guard. Defaults to the current UTC time.

    Returns
    -------
    int
        Process exit code.
    """
    if not args.token:
        print("Error: a GitHub token is required (--token, GH_TOKEN, or GITHUB_TOKEN).", file=sys.stderr)
        return 1

    if not args.dry_run and not args.yes:
        print("Refusing to delete without --yes. Use --dry-run to preview.", file=sys.stderr)
        return 1

    show_progress = not args.no_progress
    output_path = args.output
    reference_now = now or datetime.now(timezone.utc)

    try:
        versions = list_package_versions(session, args.owner, args.package, args.token, show_progress=show_progress)
        open_prs = fetch_open_pr_numbers(session, args.repo, args.token, show_progress=show_progress)
    except Exception as exc:
        print(f"Error: could not read package or pull-request state: {exc}", file=sys.stderr)
        return 1

    plan = build_plan(versions, open_prs, reference_now, args.min_age_minutes, args.max_deletions)
    total_versions = len(versions)
    repository = f"{args.owner}/{args.package}"

    broken: list[dict[str, Any]] = []
    if args.report_broken:
        broken = find_broken_tags(
            session,
            args.registry,
            repository,
            versions,
            args.token,
            args.owner,
            max_workers=args.max_workers,
            show_progress=show_progress,
        )

    if plan.to_delete:
        try:
            fresh_versions = list_package_versions(
                session, args.owner, args.package, args.token, show_progress=show_progress
            )
        except Exception as exc:
            print(f"Error: could not re-verify package versions before deletion: {exc}", file=sys.stderr)
            return 1
        total_versions = len(fresh_versions)
        plan = build_plan(fresh_versions, open_prs, reference_now, args.min_age_minutes, args.max_deletions)

    if not args.dry_run and plan.to_delete:
        try:
            reachable = collect_reachable_child_digests(
                session,
                args.registry,
                repository,
                {entry.digest for entry in plan.kept},
                args.token,
                args.owner,
                show_progress=show_progress,
            )
        except requests.RequestException as exc:
            message = f"could not verify kept images before deletion: {exc}"
            print(f"Error: {message}", file=sys.stderr)
            _write_output(
                output_path,
                _plan_payload(args, plan, open_prs, total_versions, broken, stopped_reason=message),
            )
            return 1
        guarded = [entry for entry in plan.to_delete if entry.digest not in reachable]
        if len(guarded) != len(plan.to_delete):
            print(
                f"Safety guard: skipped {len(plan.to_delete) - len(guarded)} version(s) referenced by kept indexes.",
                file=sys.stderr,
            )
        plan.to_delete = guarded

    _write_output(output_path, _plan_payload(args, plan, open_prs, total_versions, broken))

    if args.dry_run:
        _print_summary(plan, total_versions, open_prs, output_path)
        print("Dry run: nothing was deleted.")
        return 0

    deleted = 0
    missing = 0
    stopped_reason: Optional[str] = None
    failed_version_id: Optional[int] = None
    with tqdm(
        total=len(plan.to_delete),
        desc="Deleting versions",
        unit="version",
        disable=not show_progress,
        mininterval=1.0,
    ) as progress:
        for entry in plan.to_delete:
            try:
                result = _delete_version(session, args.owner, args.package, args.token, entry.version_id)
            except (RateLimitError, requests.RequestException) as exc:
                stopped_reason = str(exc)
                failed_version_id = entry.version_id
                break
            if result == "deleted":
                deleted += 1
            else:
                missing += 1
            progress.update(1)
            progress.set_postfix(deleted=deleted, missing=missing)

    _write_output(
        output_path,
        _plan_payload(
            args,
            plan,
            open_prs,
            total_versions,
            broken,
            deleted=deleted,
            missing=missing,
            stopped_reason=stopped_reason,
            failed_version_id=failed_version_id,
        ),
    )
    remaining_after_run = len(plan.to_delete) - deleted - missing
    _print_summary(
        plan,
        total_versions,
        open_prs,
        output_path,
        deleted,
        missing,
        stopped_reason,
        remaining_after_run=remaining_after_run,
    )
    if stopped_reason:
        print(f"Stopped early: {stopped_reason}", file=sys.stderr)
        print(
            f"Deleted {deleted} version(s); {remaining_after_run} remaining. Rerun later to continue.",
            file=sys.stderr,
        )
    return 0


def main(argv: Optional[list[str]] = None) -> int:
    """
    Run the script.

    Parameters
    ----------
    argv : list of str, optional
        Command-line arguments. Defaults to ``sys.argv[1:]``.

    Returns
    -------
    int
        Process exit code.
    """
    args = parse_args(argv)
    with requests.Session() as session:
        return run(args, session)


if __name__ == "__main__":
    raise SystemExit(main())
