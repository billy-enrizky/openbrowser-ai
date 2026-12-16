# syntax=docker/dockerfile:1.7

# Targets:
#   base               - installable, scannable image with OS package metadata intact. CI scans this.
#   runtime            - stripped production image with no package database, package
#                        manager, pip, or bash.
#   runtime-supervised - runtime plus the Rust worker supervisor POC.
#   runtime-default    - default `docker build` target; identical to runtime.
ARG PYTHON_IMAGE=python:3.12-slim-bookworm

FROM rust:1.100-alpine AS supervisor-builder
RUN apk add --no-cache build-base musl-dev
WORKDIR /build
COPY backend/rust_api/Cargo.toml backend/rust_api/Cargo.lock ./
COPY backend/rust_api/src ./src
RUN cargo build --release --locked --bin openbrowser-worker-supervisor \
    && strip target/release/openbrowser-worker-supervisor

FROM ${PYTHON_IMAGE} AS runtime-base
ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PLAYWRIGHT_BROWSERS_PATH=/opt/ms-playwright \
    PATH=/opt/venv/bin:$PATH

# Headless Chromium dependencies for Debian 12 from the Playwright registry.
# The public image does not install Xvfb, x11vnc, openbox, noVNC, websockify, or
# xdg-utils. VNC belongs in a separate deployment.
RUN apt-get update && apt-get upgrade -y --no-install-recommends \
    && apt-get install -y --no-install-recommends \
    ca-certificates \
    fonts-liberation \
    fonts-noto-color-emoji \
    fonts-unifont \
    xfonts-scalable \
    fonts-ipafont-gothic \
    fonts-wqy-zenhei \
    fonts-tlwg-loma-otf \
    fonts-freefont-ttf \
    libfontconfig1 \
    libfreetype6 \
    libasound2 \
    libatk-bridge2.0-0 \
    libatk1.0-0 \
    libatspi2.0-0 \
    libcairo2 \
    libcups2 \
    libdbus-1-3 \
    libdrm2 \
    libgbm1 \
    libglib2.0-0 \
    libgtk-3-0 \
    libnspr4 \
    libnss3 \
    libpango-1.0-0 \
    libx11-6 \
    libxcb1 \
    libxcomposite1 \
    libxdamage1 \
    libxext6 \
    libxfixes3 \
    libxkbcommon0 \
    libxrandr2 \
    && apt-get purge -y --auto-remove --allow-remove-essential wget systemd systemd-sysv \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

FROM runtime-base AS builder
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    && rm -rf /var/lib/apt/lists/*

RUN python -m venv /opt/venv
COPY backend/pyproject.toml backend/README.md /app/backend/
RUN pip install -e /app/backend

COPY pyproject.toml README.md hatch_native.py /app/
COPY src /app/src
ARG SETUPTOOLS_SCM_PRETEND_VERSION=0.1.119
ENV SETUPTOOLS_SCM_PRETEND_VERSION=${SETUPTOOLS_SCM_PRETEND_VERSION}
RUN pip install -e "/app[agent]"

# Pin the browser driver so the image and its SBOM are reproducible. Bump this
# together with the weekly rebuild.
RUN pip install python-xlib "playwright==1.57.0"
RUN playwright install chromium

FROM runtime-base AS base
# Scannable target: OS package metadata and pip metadata are present.
COPY --from=builder /opt/venv /opt/venv
COPY --from=builder /opt/ms-playwright /opt/ms-playwright
COPY --from=builder /app /app
COPY backend /app/backend

RUN mkdir -p /etc/chromium/policies/managed \
    && cp /app/backend/kiosk/chromium-policies.json /etc/chromium/policies/managed/kiosk.json \
    && chmod 644 /etc/chromium/policies/managed/kiosk.json \
    && rm -rf /opt/venv/lib/python3.12/site-packages/pip* /opt/venv/bin/pip* \
        /usr/local/lib/python3.12/site-packages/pip* /usr/local/bin/pip* \
    && useradd --create-home --uid 1000 --shell /bin/false appuser \
    && chown -R appuser:appuser /app /opt/venv /opt/ms-playwright /home/appuser \
    && dpkg --purge --force-depends --force-remove-essential login passwd

USER appuser
ENV HOME=/home/appuser
ENV VNC_ENABLED=false
ENV BROWSER_HEADLESS=true
WORKDIR /app/backend
EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=10s --start-period=5s --retries=3 \
    CMD ["/opt/venv/bin/python", "-c", "import urllib.request; urllib.request.urlopen('http://localhost:8000/health')"]
CMD ["/opt/venv/bin/uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]

FROM base AS runtime
# Production image: no package database, no package manager, no pip, no bash.
# This removes the OS package surface from scanners and from the runtime.
USER root
RUN rm -rf /var/lib/apt /var/lib/dpkg /var/cache/apt /var/log/apt /usr/share/doc /usr/share/man \
    && rm -f /usr/bin/apt /usr/bin/apt-get /usr/bin/apt-cache /usr/bin/apt-config /usr/bin/apt-key \
    && rm -f /usr/bin/dpkg /usr/bin/dpkg-deb /usr/bin/dpkg-query /usr/bin/dpkg-split /usr/bin/dpkg-trigger \
    && rm -f /bin/bash /usr/bin/bash \
    && rm -rf /opt/venv/bin/pip /opt/venv/bin/pip3 /opt/venv/bin/pip3.12
USER appuser

FROM runtime AS runtime-supervised
COPY --from=supervisor-builder /build/target/release/openbrowser-worker-supervisor /usr/local/bin/openbrowser-worker-supervisor
ENTRYPOINT ["/usr/local/bin/openbrowser-worker-supervisor"]
CMD []

FROM runtime AS runtime-default
