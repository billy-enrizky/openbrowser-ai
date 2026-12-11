#!/usr/bin/env bash
# Build and scan the backend container.
#
# The base target keeps OS package metadata so Trivy and Syft can see the real
# package surface. The runtime target strips that metadata for production.
# The blocking gate is any fixable HIGH or CRITICAL finding. The full report is
# written next to the SBOM so unfixed findings stay visible instead of hidden.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
OUT="${OUT:-$ROOT/local_docs/verification/container-security}"
IMAGE_SCAN="${IMAGE_SCAN:-openbrowser-backend:scan}"
IMAGE_RUNTIME="${IMAGE_RUNTIME:-openbrowser-backend:runtime}"

command -v docker >/dev/null || { echo "docker is required" >&2; exit 2; }
command -v trivy >/dev/null || { echo "trivy is required" >&2; exit 2; }
mkdir -p "$OUT"

docker build --target base -t "$IMAGE_SCAN" -f "$ROOT/backend/Dockerfile" "$ROOT"
docker build --target runtime -t "$IMAGE_RUNTIME" -f "$ROOT/backend/Dockerfile" "$ROOT"

echo "== fixable HIGH/CRITICAL gate"
trivy image --scanners vuln --severity HIGH,CRITICAL --ignore-unfixed --exit-code 1 \
  --format table "$IMAGE_SCAN" | tee "$OUT/trivy-gate.txt"

echo "== full vulnerability report (all severities, non-blocking)"
trivy image --scanners vuln --severity UNKNOWN,LOW,MEDIUM,HIGH,CRITICAL --exit-code 0 \
  --format json --output "$OUT/trivy-full.json" "$IMAGE_SCAN"
trivy image --scanners vuln --severity UNKNOWN,LOW,MEDIUM,HIGH,CRITICAL --exit-code 0 \
  --format table "$IMAGE_SCAN" | tee "$OUT/trivy-full.txt"

if command -v syft >/dev/null; then
  syft "$IMAGE_SCAN" -o spdx-json > "$OUT/sbom.spdx.json"
  syft "$IMAGE_SCAN" -o table > "$OUT/sbom-table.txt"
else
  echo "syft not installed; SBOM skipped" | tee "$OUT/sbom-missing.txt"
fi

echo "== runtime package surface"
docker run --rm --entrypoint /opt/venv/bin/python "$IMAGE_RUNTIME" -c '
import os, sys
residual = [
    path for path in (
        "/var/lib/dpkg/status",
        "/var/lib/dpkg",
        "/var/lib/apt",
        "/lib/apk/db/installed",
        "/usr/bin/apt-get",
        "/usr/bin/dpkg",
    )
    if os.path.exists(path)
]
print("residual package surface:", residual)
sys.exit(1 if residual else 0)
'
echo "container security checks passed"
