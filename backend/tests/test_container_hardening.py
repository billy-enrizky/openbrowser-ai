"""Static guards for the backend container hardening contract."""

from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def test_dockerfile_has_scannable_and_stripped_targets() -> None:
    dockerfile = (ROOT / "backend/Dockerfile").read_text()
    assert "AS runtime-base" in dockerfile
    assert "AS builder" in dockerfile
    assert "AS base" in dockerfile
    assert "AS runtime" in dockerfile
    assert "USER appuser" in dockerfile
    assert "--no-install-recommends" in dockerfile
    assert "PLAYWRIGHT_BROWSERS_PATH=/opt/ms-playwright" in dockerfile
    assert "HEALTHCHECK" in dockerfile
    assert "playwright==1.57.0" in dockerfile


def test_runtime_strips_package_surface() -> None:
    dockerfile = (ROOT / "backend/Dockerfile").read_text()
    runtime = dockerfile.split("FROM base AS runtime", 1)[1]
    assert "/var/lib/dpkg" in runtime
    assert "/var/lib/apt" in runtime
    assert "/usr/bin/apt-get" in runtime
    assert "/usr/bin/dpkg" in runtime
    assert "/opt/venv/bin/pip" in runtime


def test_container_security_workflow_enforces_scan_and_sbom() -> None:
    workflow = (ROOT / ".github/workflows/container-security.yml").read_text()
    assert "schedule:" in workflow
    assert "aquasecurity/trivy-action" in workflow
    assert "ignore-unfixed: true" in workflow
    assert "exit-code: \"1\"" in workflow
    assert "anchore/sbom-action" in workflow
    assert "residual package surface" in workflow
    assert "--read-only" in workflow
    assert "read-only import ok" in workflow


def test_dockerignore_keeps_build_metadata_readable() -> None:
    ignore = (ROOT / ".dockerignore").read_text()
    assert "!README.md" in ignore
    assert "!backend/README.md" in ignore
