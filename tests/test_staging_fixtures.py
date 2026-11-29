"""Tests for the staging TLS configuration helpers in ``tests/conftest.py``."""

from types import SimpleNamespace
from typing import Any

import pytest

from tests.conftest import _resolve_staging_verify

_ENV_KEYS = (
    "STAGING_INSECURE",
    "STAGING_CA_BUNDLE",
    "REQUESTS_CA_BUNDLE",
    "CURL_CA_BUNDLE",
)


class _FakeConfig:
    def __init__(self, **options: object) -> None:
        self._options = options

    def getoption(self, name: str, default: object = None) -> object:
        return self._options.get(name, default)


def _request(**options: object) -> Any:
    return SimpleNamespace(config=_FakeConfig(**options))


@pytest.fixture(autouse=True)
def _clear_tls_env(monkeypatch: pytest.MonkeyPatch) -> None:
    for key in _ENV_KEYS:
        monkeypatch.delenv(key, raising=False)


def test_staging_verify_defaults_to_true() -> None:
    assert _resolve_staging_verify(_request()) is True


def test_staging_verify_uses_cli_ca_bundle() -> None:
    result = _resolve_staging_verify(_request(**{"--staging-ca-bundle": "/tmp/ca.pem"}))
    assert result == "/tmp/ca.pem"


def test_staging_verify_uses_env_ca_bundle(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("STAGING_CA_BUNDLE", "/env/ca.pem")
    assert _resolve_staging_verify(_request()) == "/env/ca.pem"


def test_staging_verify_prefers_cli_ca_bundle_over_env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("STAGING_CA_BUNDLE", "/env/ca.pem")
    result = _resolve_staging_verify(_request(**{"--staging-ca-bundle": "/cli/ca.pem"}))
    assert result == "/cli/ca.pem"


def test_staging_verify_falls_back_to_requests_ca_bundle(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("REQUESTS_CA_BUNDLE", "/requests/ca.pem")
    assert _resolve_staging_verify(_request()) == "/requests/ca.pem"


def test_staging_verify_insecure_flag_disables_verification() -> None:
    result = _resolve_staging_verify(_request(**{"--staging-insecure": True}))
    assert result is False


def test_staging_verify_insecure_env_disables_verification(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("STAGING_INSECURE", "1")
    assert _resolve_staging_verify(_request()) is False


def test_staging_verify_falsey_insecure_env_is_ignored(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("STAGING_INSECURE", "0")
    assert _resolve_staging_verify(_request()) is True
