"""Tests for the deployment container cleanup script."""

from __future__ import annotations

import importlib.util
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock

import pytest
import requests

_SCRIPT_PATH = Path(__file__).parent.parent / "scripts" / "prune_deployment_images.py"
_spec = importlib.util.spec_from_file_location("prune_deployment_images", _SCRIPT_PATH)
assert _spec is not None and _spec.loader is not None
_module = importlib.util.module_from_spec(_spec)
sys.modules[_spec.name] = _module
_spec.loader.exec_module(_module)

build_plan = _module.build_plan
classify_tag = _module.classify_tag
fetch_open_pr_numbers = _module.fetch_open_pr_numbers
find_broken_tags = _module.find_broken_tags
parse_args = _module.parse_args
run = _module.run

NOW = datetime(2026, 11, 30, tzinfo=timezone.utc)
OLD = "2024-01-01T00:00:00Z"
NEW = "2026-11-30T00:00:00Z"


def _version(version_id: int, digest: str, tags: list[str], created: str = OLD) -> dict[str, Any]:
    return {
        "id": version_id,
        "name": digest,
        "created_at": created,
        "metadata": {"container": {"tags": tags}},
    }


class TestClassifyTag:
    @pytest.mark.parametrize(
        ("tag", "open_prs", "expected"),
        [
            ("latest", set(), "protected"),
            ("main", set(), "protected"),
            ("develop", set(), "protected"),
            ("1.0.0", set(), "protected"),
            ("0.11", set(), "protected"),
            ("0", set(), "protected"),
            ("1.0.0-RC7", set(), "protected"),
            ("1.0.0-profiling", set(), "protected"),
            ("main-profiling", set(), "protected"),
            ("pr-556", {556}, "open-pr"),
            ("pr-556-profiling", {556}, "open-pr"),
            ("pr-1", {556}, "disposable"),
            ("pr-1-profiling", set(), "disposable"),
            ("sha-abc123", set(), "disposable"),
            ("sha-abc123-profiling", set(), "disposable"),
            ("sha256-" + "a" * 64, set(), "disposable"),
            ("unexpected-tag", set(), "protected"),
        ],
    )
    def test_classify_tag(self, tag: str, open_prs: set[int], expected: str) -> None:
        assert classify_tag(tag, open_prs) == expected


class TestBuildPlan:
    def test_mixed_tag_version_is_kept(self) -> None:
        versions = [_version(1, "sha256:1", ["main", "sha-abc123"])]

        plan = build_plan(versions, {556}, NOW, min_age_minutes=60, max_deletions=500)

        assert plan.to_delete == []
        assert [v.version_id for v in plan.kept] == [1]

    def test_closed_pr_version_is_deleted_immediately(self) -> None:
        versions = [_version(1, "sha256:1", ["pr-10", "sha-abc123"], created=NEW)]

        plan = build_plan(versions, {556}, NOW, min_age_minutes=60, max_deletions=500)

        assert [v.version_id for v in plan.to_delete] == [1]
        assert plan.kept == []

    def test_open_pr_version_is_kept(self) -> None:
        versions = [_version(1, "sha256:1", ["pr-556", "sha-abc123"], created=OLD)]

        plan = build_plan(versions, {556}, NOW, min_age_minutes=60, max_deletions=500)

        assert plan.to_delete == []
        assert [v.version_id for v in plan.kept] == [1]

    def test_recent_sha_only_version_is_deferred(self) -> None:
        versions = [_version(1, "sha256:1", ["sha-abc123"], created=NEW)]

        plan = build_plan(versions, set(), NOW, min_age_minutes=60, max_deletions=500)

        assert plan.to_delete == []
        assert plan.deferred == 1

    def test_old_sha_only_version_is_deleted(self) -> None:
        versions = [_version(1, "sha256:1", ["sha-abc123"], created=OLD)]

        plan = build_plan(versions, set(), NOW, min_age_minutes=60, max_deletions=500)

        assert [v.version_id for v in plan.to_delete] == [1]

    def test_legacy_sha256_tag_is_disposable(self) -> None:
        versions = [_version(1, "sha256:1", ["sha256-" + "b" * 64], created=OLD)]

        plan = build_plan(versions, set(), NOW, min_age_minutes=60, max_deletions=500)

        assert [v.version_id for v in plan.to_delete] == [1]

    def test_untagged_versions_are_never_deleted(self) -> None:
        versions = [_version(1, "sha256:1", [], created=OLD)]

        plan = build_plan(versions, set(), NOW, min_age_minutes=60, max_deletions=500)

        assert plan.to_delete == []
        assert plan.untagged == 1

    def test_max_deletions_caps_and_reports_remaining(self) -> None:
        versions = [_version(i, f"sha256:{i}", [f"sha-{i:06x}"], created=OLD) for i in range(1, 6)]

        plan = build_plan(versions, set(), NOW, min_age_minutes=0, max_deletions=2)

        assert len(plan.to_delete) == 2
        assert plan.remaining == 3

    def test_deletes_oldest_first(self) -> None:
        versions = [
            _version(1, "sha256:1", ["sha-aaaaaa"], created="2025-01-01T00:00:00Z"),
            _version(2, "sha256:2", ["sha-bbbbbb"], created="2024-01-01T00:00:00Z"),
        ]

        plan = build_plan(versions, set(), NOW, min_age_minutes=0, max_deletions=10)

        assert [v.version_id for v in plan.to_delete] == [2, 1]


class _FakeResponse:
    def __init__(self, payload: Any = None, status: int = 200, headers: dict[str, str] | None = None) -> None:
        self._payload = payload
        self.status_code = status
        self.headers = headers or {}
        self.text = ""

    def json(self) -> Any:
        return self._payload

    def raise_for_status(self) -> None:
        if self.status_code >= 400:
            raise requests.HTTPError(f"HTTP {self.status_code}")


class TestFetchOpenPrNumbers:
    def test_paginates_via_link_header(self) -> None:
        session = MagicMock()
        session.get.side_effect = [
            _FakeResponse(
                [{"number": 1}], headers={"Link": '<https://api.github.com/repos/o/r/pulls?page=2>; rel="next"'}
            ),
            _FakeResponse([{"number": 2}]),
        ]

        numbers = fetch_open_pr_numbers(session, "o/r", "token", show_progress=False)

        assert numbers == {1, 2}
        assert session.get.call_count == 2

    def test_progress_can_be_disabled(self, capsys: pytest.CaptureFixture[str]) -> None:
        session = MagicMock()
        session.get.side_effect = [_FakeResponse([{"number": 1}])]
        fetch_open_pr_numbers(session, "o/r", "token", show_progress=True)
        assert "Fetching open pull requests" in capsys.readouterr().err

        session.get.side_effect = [_FakeResponse([{"number": 1}])]
        fetch_open_pr_numbers(session, "o/r", "token", show_progress=False)
        assert "Fetching open pull requests" not in capsys.readouterr().err


class _FakeRegistrySession:
    def __init__(self, manifests: dict[str, dict[str, Any]], missing: set[str]) -> None:
        self._manifests = manifests
        self._missing = missing

    def get(self, url: str, **kwargs: Any) -> _FakeResponse:
        if "/token" in url:
            return _FakeResponse({"token": "pull-token"})
        digest = url.rsplit("/", 1)[-1]
        if digest in self._manifests:
            return _FakeResponse(self._manifests[digest])
        return _FakeResponse(status=404)

    def head(self, url: str, **kwargs: Any) -> _FakeResponse:
        digest = url.rsplit("/", 1)[-1]
        return _FakeResponse(status=404 if digest in self._missing else 200)


class TestManifestExists:
    def test_transient_status_is_unknown(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setattr(_module, "_RETRY_BACKOFF_SECONDS", 0)
        session = MagicMock()
        session.head.return_value = _FakeResponse(status=500)

        assert _module._manifest_exists(session, "ghcr.io", "o/r", "sha256:x", "pull-token") is None
        assert session.head.call_count == _module._RETRY_ATTEMPTS

    def test_missing_and_present(self) -> None:
        session = MagicMock()
        session.head.return_value = _FakeResponse(status=404)
        assert _module._manifest_exists(session, "ghcr.io", "o/r", "sha256:x", "pull-token") is False

        session.head.return_value = _FakeResponse(status=200)
        assert _module._manifest_exists(session, "ghcr.io", "o/r", "sha256:x", "pull-token") is True


class TestDeleteVersion:
    def test_retries_transient_errors_then_succeeds(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setattr(_module, "_DELETE_RETRY_BACKOFF_SECONDS", 0)
        session = MagicMock()
        session.delete.side_effect = [
            _FakeResponse(status=502),
            _FakeResponse(status=503),
            _FakeResponse(status=204),
        ]

        assert _module._delete_version(session, "thawn", "abstracts-explorer", "t", 1) == "deleted"
        assert session.delete.call_count == 3

    def test_persistent_transient_error_raises(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setattr(_module, "_DELETE_RETRY_BACKOFF_SECONDS", 0)
        session = MagicMock()
        session.delete.return_value = _FakeResponse(status=502)

        with pytest.raises(requests.HTTPError):
            _module._delete_version(session, "thawn", "abstracts-explorer", "t", 1)

        assert session.delete.call_count == _module._DELETE_RETRY_ATTEMPTS

    def test_rate_limit_is_not_retried(self) -> None:
        session = MagicMock()
        session.delete.return_value = _FakeResponse(status=403)

        with pytest.raises(_module.RateLimitError):
            _module._delete_version(session, "thawn", "abstracts-explorer", "t", 1)

        assert session.delete.call_count == 1

    def test_falls_back_to_org_endpoint(self) -> None:
        session = MagicMock()
        session.delete.side_effect = [_FakeResponse(status=404), _FakeResponse(status=204)]

        assert _module._delete_version(session, "thawn", "abstracts-explorer", "t", 1) == "deleted"


class TestGetManifestRetries:
    def test_retries_transient_errors(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setattr(_module, "_RETRY_BACKOFF_SECONDS", 0)
        session = MagicMock()
        session.get.side_effect = [
            _FakeResponse(status=502),
            _FakeResponse({"mediaType": "application/vnd.oci.image.index.v1+json"}),
        ]

        manifest = _module._get_manifest(session, "ghcr.io", "o/r", "sha256:x", "token")

        assert manifest == {"mediaType": "application/vnd.oci.image.index.v1+json"}
        assert session.get.call_count == 2

    def test_persistent_transient_error_can_be_raised(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setattr(_module, "_RETRY_BACKOFF_SECONDS", 0)
        session = MagicMock()
        session.get.return_value = _FakeResponse(status=502)

        assert _module._get_manifest(session, "ghcr.io", "o/r", "sha256:x", "token") is None
        with pytest.raises(requests.HTTPError):
            _module._get_manifest(session, "ghcr.io", "o/r", "sha256:x", "token", raise_on_error=True)


class TestFindBrokenTags:
    def test_parallel_scan_is_deterministic(self) -> None:
        manifests = {
            "sha256:b": {
                "mediaType": "application/vnd.oci.image.index.v1+json",
                "manifests": [{"digest": "sha256:child-b"}, {"digest": "sha256:missing"}],
            },
            "sha256:a": {
                "mediaType": "application/vnd.oci.image.index.v1+json",
                "manifests": [{"digest": "sha256:child-a"}],
            },
        }
        missing = {"sha256:missing"}

        def factory() -> _FakeRegistrySession:
            return _FakeRegistrySession(manifests, missing)

        versions = [
            _version(1, "sha256:b", ["sha-bbbbbb"]),
            _version(2, "sha256:a", ["sha-aaaaaa"]),
        ]

        broken = find_broken_tags(
            factory(),
            "ghcr.io",
            "o/r",
            versions,
            "token",
            "o",
            max_workers=2,
            show_progress=False,
            session_factory=factory,
        )

        assert [entry["digest"] for entry in broken] == ["sha256:b"]
        assert broken[0]["tags"] == ["sha-bbbbbb"]
        assert broken[0]["missing_children"] == ["sha256:missing"]


class TestScanProgress:
    def test_updates_every_100_manifests_and_at_completion(self) -> None:
        progress = MagicMock()
        last_update = 0

        for completed in range(1, 251):
            last_update = _module._update_scan_progress(progress, completed, 250, 0, last_update)

        assert [call.args[0] for call in progress.update.call_args_list] == [100, 100, 50]
        assert progress.set_postfix.call_count == 3

    def test_does_not_update_before_interval(self) -> None:
        progress = MagicMock()

        last_update = _module._update_scan_progress(progress, 50, 250, 0, 0)

        assert last_update == 0
        progress.update.assert_not_called()


class TestRun:
    def test_dry_run_never_deletes(self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
        versions = [_version(1, "sha256:1", ["pr-10"], created=OLD)]
        monkeypatch.setattr(_module, "list_package_versions", lambda *a, **k: versions)
        monkeypatch.setattr(_module, "fetch_open_pr_numbers", lambda *a, **k: set())
        delete = MagicMock()
        monkeypatch.setattr(_module, "_delete_version", delete)

        output = tmp_path / "plan.json"
        args = parse_args(["--token", "x", "--dry-run", "--no-progress", "--output", str(output)])
        code = run(args, session=MagicMock(), now=NOW)

        assert code == 0
        delete.assert_not_called()
        payload = json.loads(output.read_text(encoding="utf-8"))
        assert payload["counts"]["to_delete"] == 1
        assert payload["result"]["deleted"] is None
        assert payload["to_delete"][0]["version_id"] == 1

    def test_real_run_requires_yes(self, monkeypatch: pytest.MonkeyPatch) -> None:
        versions = [_version(1, "sha256:1", ["pr-10"], created=OLD)]
        monkeypatch.setattr(_module, "list_package_versions", lambda *a, **k: versions)
        monkeypatch.setattr(_module, "fetch_open_pr_numbers", lambda *a, **k: set())
        args = parse_args(["--token", "x", "--no-progress"])

        code = run(args, session=MagicMock(), now=NOW)

        assert code == 1

    def test_real_run_deletes_selected_versions(self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
        versions = [_version(1, "sha256:1", ["pr-10"], created=OLD)]
        monkeypatch.setattr(_module, "list_package_versions", lambda *a, **k: versions)
        monkeypatch.setattr(_module, "fetch_open_pr_numbers", lambda *a, **k: set())
        monkeypatch.setattr(_module, "collect_reachable_child_digests", lambda *a, **k: set())
        delete = MagicMock(return_value="deleted")
        monkeypatch.setattr(_module, "_delete_version", delete)

        output = tmp_path / "plan.json"
        args = parse_args(["--token", "x", "--yes", "--no-progress", "--output", str(output)])
        code = run(args, session=MagicMock(), now=NOW)

        assert code == 0
        delete.assert_called_once()
        payload = json.loads(output.read_text(encoding="utf-8"))
        assert payload["result"] == {
            "deleted": 1,
            "missing": 0,
            "remaining": 0,
            "stopped_reason": None,
            "failed_version_id": None,
        }

    def test_persistent_delete_failure_reports_remaining(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        versions = [
            _version(1, "sha256:1", ["sha-aaaaaa"], created=OLD),
            _version(2, "sha256:2", ["sha-bbbbbb"], created=OLD),
        ]
        monkeypatch.setattr(_module, "list_package_versions", lambda *a, **k: versions)
        monkeypatch.setattr(_module, "fetch_open_pr_numbers", lambda *a, **k: set())
        monkeypatch.setattr(_module, "collect_reachable_child_digests", lambda *a, **k: set())
        monkeypatch.setattr(
            _module,
            "_delete_version",
            MagicMock(side_effect=requests.HTTPError("502 Bad Gateway")),
        )

        output = tmp_path / "plan.json"
        args = parse_args(["--token", "x", "--yes", "--no-progress", "--output", str(output)])
        code = run(args, session=MagicMock(), now=NOW)

        assert code == 0
        result = json.loads(output.read_text(encoding="utf-8"))["result"]
        assert result["deleted"] == 0
        assert result["missing"] == 0
        assert result["remaining"] == 2
        assert result["failed_version_id"] == 1
        assert "502" in result["stopped_reason"]

    def test_aborts_before_deleting_when_child_guard_fails(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        versions = [_version(1, "sha256:1", ["sha-aaaaaa"], created=OLD)]
        monkeypatch.setattr(_module, "list_package_versions", lambda *a, **k: versions)
        monkeypatch.setattr(_module, "fetch_open_pr_numbers", lambda *a, **k: set())
        monkeypatch.setattr(
            _module,
            "collect_reachable_child_digests",
            MagicMock(side_effect=requests.HTTPError("registry 502")),
        )
        delete = MagicMock()
        monkeypatch.setattr(_module, "_delete_version", delete)

        output = tmp_path / "plan.json"
        args = parse_args(["--token", "x", "--yes", "--no-progress", "--output", str(output)])
        code = run(args, session=MagicMock(), now=NOW)

        assert code == 1
        delete.assert_not_called()
        result = json.loads(output.read_text(encoding="utf-8"))["result"]
        assert "could not verify kept images" in result["stopped_reason"]

    def test_aborts_when_open_pr_lookup_fails(self, monkeypatch: pytest.MonkeyPatch) -> None:
        versions = [_version(1, "sha256:1", ["pr-10"], created=OLD)]
        monkeypatch.setattr(_module, "list_package_versions", lambda *a, **k: versions)
        monkeypatch.setattr(_module, "fetch_open_pr_numbers", MagicMock(side_effect=RuntimeError("API down")))
        delete = MagicMock()
        monkeypatch.setattr(_module, "_delete_version", delete)

        args = parse_args(["--token", "x", "--yes", "--no-progress"])
        code = run(args, session=MagicMock(), now=NOW)

        assert code == 1
        delete.assert_not_called()

    def test_child_reachability_guard_skips_digest(self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
        versions = [_version(1, "sha256:1", ["sha-abc123"], created=OLD)]
        monkeypatch.setattr(_module, "list_package_versions", lambda *a, **k: versions)
        monkeypatch.setattr(_module, "fetch_open_pr_numbers", lambda *a, **k: set())
        monkeypatch.setattr(_module, "collect_reachable_child_digests", lambda *a, **k: {"sha256:1"})
        delete = MagicMock()
        monkeypatch.setattr(_module, "_delete_version", delete)

        args = parse_args(["--token", "x", "--yes", "--no-progress", "--output", str(tmp_path / "plan.json")])
        code = run(args, session=MagicMock(), now=NOW)

        assert code == 0
        delete.assert_not_called()

    def test_reverification_skips_newly_tagged_version(self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
        stale = [_version(1, "sha256:1", ["sha-abc123"], created=OLD)]
        fresh = [_version(1, "sha256:1", ["main", "sha-abc123"], created=OLD)]
        monkeypatch.setattr(_module, "list_package_versions", MagicMock(side_effect=[stale, fresh]))
        monkeypatch.setattr(_module, "fetch_open_pr_numbers", lambda *a, **k: set())
        monkeypatch.setattr(_module, "collect_reachable_child_digests", lambda *a, **k: set())
        delete = MagicMock()
        monkeypatch.setattr(_module, "_delete_version", delete)

        args = parse_args(["--token", "x", "--yes", "--no-progress", "--output", str(tmp_path / "plan.json")])
        code = run(args, session=MagicMock(), now=NOW)

        assert code == 0
        delete.assert_not_called()

    def test_total_versions_uses_reverified_listing(self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
        stale = [_version(i, f"sha256:{i}", [f"sha-{i:06x}"], created=OLD) for i in range(1, 4)]
        fresh = stale + [_version(4, "sha256:4", ["sha-000004"], created=OLD)]
        monkeypatch.setattr(_module, "list_package_versions", MagicMock(side_effect=[stale, fresh]))
        monkeypatch.setattr(_module, "fetch_open_pr_numbers", lambda *a, **k: set())
        monkeypatch.setattr(_module, "collect_reachable_child_digests", lambda *a, **k: set())
        monkeypatch.setattr(_module, "_delete_version", MagicMock(return_value="deleted"))

        output = tmp_path / "plan.json"
        args = parse_args(["--token", "x", "--yes", "--no-progress", "--output", str(output)])
        code = run(args, session=MagicMock(), now=NOW)

        assert code == 0
        counts = json.loads(output.read_text(encoding="utf-8"))["counts"]
        assert counts["total_versions"] == 4
        assert counts["total_versions"] == (
            counts["to_delete"]
            + counts["kept"]
            + counts["untagged_skipped"]
            + counts["deferred_recent"]
            + counts["remaining_beyond_cap"]
        )


class TestParseArgs:
    def test_defaults(self) -> None:
        args = parse_args(["--token", "x"])

        assert args.owner == "thawn"
        assert args.package == "abstracts-explorer"
        assert args.registry == "ghcr.io"
        assert args.dry_run is False
        assert args.min_age_minutes == 60
        assert args.max_deletions == 500
        assert args.max_workers == 16
        assert args.output == "prune-plan.json"
        assert args.no_progress is False
