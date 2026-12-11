"""Static checks for the Podman/Compose Ollaya readiness wiring."""

import os
import shutil
import subprocess
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parent.parent
SYSTEMD_USER = ROOT / "systemd" / "user"
HEALTHCHECK_SCRIPT = ROOT / "scripts" / "ollaya-guard-healthcheck.sh"


def _read(path: Path) -> str:
    """Return a deployment file's text."""
    return path.read_text(encoding="utf-8")


def _usable_bash() -> str | None:
    """Return a working bash path, or ``None`` when bash is unavailable.

    The deployment scripts target Linux/Podman. Windows runners only expose a
    WSL launcher that cannot parse these scripts, so skip there.
    """
    if os.name == "nt":
        return None
    bash = shutil.which("bash")
    if bash is None:
        return None
    probe = subprocess.run([bash, "-c", "exit 0"], capture_output=True, check=False)
    return bash if probe.returncode == 0 else None


def _directive(text: str, name: str) -> str:
    """Return the first unit directive starting with ``name``."""
    for line in text.splitlines():
        if line.startswith(name):
            return line
    raise AssertionError(f"missing directive {name!r}")


def test_healthcheck_probes_systemone_endpoint():
    """The probe mirrors the guard's POST /v1/systemone request."""
    assert HEALTHCHECK_SCRIPT.exists()
    assert os.access(HEALTHCHECK_SCRIPT, os.X_OK)
    text = _read(HEALTHCHECK_SCRIPT)
    assert "POST /v1/systemone" in text
    assert '"answers"' in text
    assert "Authorization: Bearer" in text
    assert "OLLAYA_HEALTH_MODEL" in text


def test_healthcheck_script_parses():
    """The probe has valid bash syntax."""
    bash = _usable_bash()
    if bash is None:
        pytest.skip("bash is not available")
    result = subprocess.run(
        [bash, "-n", str(HEALTHCHECK_SCRIPT)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stderr


def test_ollaya_quadlet_uses_readiness_probe():
    """The Ollaya unit mounts and uses the model-aware probe."""
    text = _read(SYSTEMD_USER / "abstracts-ollaya.container")
    assert "ollaya-guard-healthcheck.sh:/usr/local/bin/ollaya-guard-healthcheck" in text
    assert _directive(text, "HealthCmd=") == "HealthCmd=/usr/local/bin/ollaya-guard-healthcheck"
    assert _directive(text, "HealthStartupCmd=") == "HealthStartupCmd=/usr/local/bin/ollaya-guard-healthcheck"
    assert "OLLAYA_HEALTH_MODEL=laya:multilingual" in text
    assert "/usr/local/bin/ollaya-healthcheck" not in text


def test_ollaya_ready_gate_waits_for_healthcheck():
    """The gate polls Ollaya's healthcheck for a bounded time."""
    text = _read(SYSTEMD_USER / "abstracts-ollaya-ready.service")
    assert "Type=oneshot" in text
    assert "podman healthcheck run abstracts-ollaya" in text
    assert "GUARD_ENABLED" in text


def test_explorer_waits_for_ollaya_ready_gate():
    """The app is ordered after the readiness gate."""
    text = _read(SYSTEMD_USER / "abstracts-explorer.container")
    assert "abstracts-ollaya-ready.service" in _directive(text, "After=")
    assert "abstracts-ollaya-ready.service" in _directive(text, "Wants=")


def test_installer_deploys_probe_and_gate():
    """The Podman installer downloads the probe and installs the gate unit."""
    text = _read(ROOT / "scripts" / "install-podman.sh")
    assert "scripts/ollaya-guard-healthcheck.sh" in text
    assert "abstracts-ollaya-ready.service" in text
    assert 'chmod 755 "$DEPLOY_DIR/ollaya-guard-healthcheck.sh"' in text


def test_installer_pulls_ollaya_model_by_default():
    """The installer starts Ollaya, pulls the guard model, and waits for health."""
    text = _read(ROOT / "scripts" / "install-podman.sh")
    assert "PULL_OLLAYA=true" in text
    assert "--no-pull-ollaya" in text
    assert 'podman exec abstracts-ollaya ollaya pull "$OLLAYA_GUARD_MODEL"' in text
    assert "podman healthcheck run abstracts-ollaya" in text
    assert "OLLAYA_MODEL_READY=1" in text


def test_compose_uses_readiness_probe_and_healthy_dependency():
    """Compose waits for the same model-aware Ollaya healthcheck."""
    compose = yaml.safe_load(_read(ROOT / "docker-compose.yml"))
    ollaya = compose["services"]["ollaya"]
    assert ollaya["healthcheck"]["test"] == ["CMD", "/usr/local/bin/ollaya-guard-healthcheck"]
    assert any("ollaya-guard-healthcheck.sh" in volume for volume in ollaya["volumes"])
    assert "/usr/local/bin/ollaya-healthcheck" not in str(ollaya["healthcheck"])

    explorer = compose["services"]["abstracts-explorer"]
    assert explorer["depends_on"]["ollaya"]["condition"] == "service_healthy"
