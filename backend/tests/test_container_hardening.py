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
    assert "trivyignores: .trivyignore" in workflow
    assert "exit-code: \"1\"" in workflow
    assert "anchore/sbom-action" in workflow
    assert "residual package surface" in workflow
    assert "--read-only" in workflow
    assert "read-only import ok" in workflow


def test_dockerignore_keeps_build_metadata_readable() -> None:
    ignore = (ROOT / ".dockerignore").read_text()
    assert "!README.md" in ignore
    assert "!backend/README.md" in ignore


def test_static_api_image_has_no_python_or_package_surface() -> None:
    dockerfile = (ROOT / "backend/Dockerfile.api").read_text()
    assert "FROM scratch AS runtime" in dockerfile
    assert "/openbrowser-api" in dockerfile
    assert "USER 65532:65532" in dockerfile
    assert "pip install" not in dockerfile
    assert "site-packages" not in dockerfile
    assert "apt-get" not in dockerfile

    compose = (ROOT / "docker-compose.api.yml").read_text()
    assert "dockerfile: backend/Dockerfile.api" in compose
    assert "dockerfile: backend/Dockerfile" in compose
    assert '127.0.0.1:8000:8000' in compose
    assert "OPENBROWSER_WORKER_URL=http://worker:8000" in compose


def test_container_security_workflow_scans_the_static_api() -> None:
    workflow = (ROOT / ".github/workflows/container-security.yml").read_text()
    assert "openbrowser-api:scan" in workflow
    assert "backend/Dockerfile.api" in workflow
    assert "unexpected package surface in the API image" in workflow
    assert "OPENBROWSER_WORKER_URL=http://127.0.0.1:18000" in workflow


def test_supervised_worker_target_keeps_the_default_unsupervised() -> None:
    dockerfile = (ROOT / "backend/Dockerfile").read_text()
    assert "AS supervisor-builder" in dockerfile
    assert "AS runtime-supervised" in dockerfile
    assert "/usr/local/bin/openbrowser-worker-supervisor" in dockerfile
    assert "FROM runtime AS runtime-default" in dockerfile
    assert dockerfile.rstrip().endswith("FROM runtime AS runtime-default")

    compose = (ROOT / "docker-compose.api.yml").read_text()
    assert "target: runtime-supervised" in compose

    workflow = (ROOT / ".github/workflows/container-security.yml").read_text()
    assert "runtime-supervised" in workflow
    assert "openbrowser-worker-supervisor" in workflow
    assert "cargo test --manifest-path backend/rust_api/Cargo.toml --locked" in workflow

def test_headless_worker_drops_vnc_and_unused_packages() -> None:
    dockerfile = (ROOT / "backend/Dockerfile").read_text().lower()
    for package in ("xvfb", "x11vnc", "openbox", "novnc", "websockify", "xdg-utils"):
        assert f"    {package} \\\n" not in dockerfile
    assert "vnc_enabled=false" in dockerfile
    assert "browser_headless=true" in dockerfile
    assert "expose 6080" not in dockerfile
    assert "apt-get purge -y --auto-remove --allow-remove-essential wget systemd systemd-sysv" in dockerfile
    assert "dpkg --purge --force-depends --force-remove-essential login passwd" in dockerfile

    ignore = (ROOT / ".trivyignore").read_text()
    assert "CVE-2023-45853" in ignore
    assert "minizip" in ignore

    compose = (ROOT / "docker-compose.yml").read_text()
    assert "VNC_ENABLED=false" in compose
    assert "BROWSER_HEADLESS=true" in compose
    assert "6080-6090" not in compose
