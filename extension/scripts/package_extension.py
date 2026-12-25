"""Build a deterministic extension zip and hash manifest."""

from __future__ import annotations

import hashlib
import json
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DIST = ROOT / "dist"
BUILD = ROOT / "build"


def sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def main() -> None:
    if not DIST.is_dir():
        raise SystemExit("dist is missing; run bun run build first")
    version = json.loads((DIST / "manifest.json").read_text())["version"]
    BUILD.mkdir(exist_ok=True)
    archive = BUILD / f"openbrowser-extension-{version}.zip"
    files = sorted(path for path in DIST.rglob("*") if path.is_file())
    manifest = {"version": version, "files": []}
    with zipfile.ZipFile(archive, "w") as bundle:
        for path in files:
            relative = path.relative_to(DIST).as_posix()
            data = path.read_bytes()
            info = zipfile.ZipInfo(relative, date_time=(1980, 1, 1, 0, 0, 0))
            info.compress_type = zipfile.ZIP_DEFLATED
            info.external_attr = 0o644 << 16
            bundle.writestr(info, data)
            manifest["files"].append({"path": relative, "bytes": len(data), "sha256": sha256(data)})
    manifest["archive"] = {"path": archive.name, "bytes": archive.stat().st_size, "sha256": sha256(archive.read_bytes())}
    (BUILD / f"openbrowser-extension-{version}.manifest.json").write_text(json.dumps(manifest, indent=1) + "\n")
    print(json.dumps(manifest["archive"], indent=1))


if __name__ == "__main__":
    main()
