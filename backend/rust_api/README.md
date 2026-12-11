# OpenBrowser static edge

`openbrowser-api` is a static Rust edge for the backend. It owns the public HTTP
and WebSocket listener and forwards requests to the Python browser worker. The
worker remains the authority for authentication, task ownership, and browser
execution.

## Layout

- `backend/Dockerfile.api` builds the edge on `scratch`, with no shell, package
  manager, Python, or OS package database.
- `docker-compose.api.yml` runs the edge and the existing Python worker on one
  private network. Only the edge is published, on `127.0.0.1:8000`.

## Environment

- `OPENBROWSER_API_BIND` defaults to `127.0.0.1:8000`. The container sets
  `0.0.0.0:8000`.
- `OPENBROWSER_WORKER_URL` defaults to `http://127.0.0.1:8000`. The compose
  stack sets `http://worker:8000`.
- `RUST_LOG` defaults to `info`.

## Routes

- `GET /health` checks the worker and returns `200` only when the worker is
  healthy.
- `GET /ws`, `/ws/{client_id}`, `/ws/extension`, `/ws/extension/{extension_id}`
  proxy WebSocket traffic to the worker.
- `GET /api/v1/vnc/ws` proxies the VNC WebSocket to the worker.
- Every other path, including the task lifecycle, SSE, projects, and chats, is
  proxied with method, headers, query, body, and streaming response intact.

## Security

- The edge does not authenticate. It forwards the `Authorization` header and
  the worker enforces authentication and ownership.
- Default bind is loopback. Remote deployments must place the edge behind TLS
  and enable worker authentication.
- The edge is HTTP/WS to the worker in this POC. TLS to the worker is a later
  milestone.

## Build and test

```bash
cargo test --manifest-path backend/rust_api/Cargo.toml
docker build -f backend/Dockerfile.api -t openbrowser-api .
docker compose -f docker-compose.api.yml up --build
```

## Scanner surface

The API image is scratch and contains only the Rust binary. The worker image
still contains Python, Chromium, Xvfb, x11vnc, and noVNC. Trivy and Syft scan
the worker separately, and binary catalogers can identify Chromium even without
an OS package database. The edge SBOM is not a statement about the worker.
