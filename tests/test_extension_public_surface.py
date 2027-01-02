"""The extension manifest, package, docs, and store surfaces must agree."""

from __future__ import annotations

import json
import re
import struct
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
EXT = ROOT / "extension"


def load_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def test_manifest_package_and_public_surface_versions_match() -> None:
    manifest = load_json(EXT / "manifest.json")
    package = load_json(EXT / "package.json")
    surface = load_json(EXT / "public-surface.json")
    assert manifest["version"] == package["version"] == surface["version"] == "0.2.0"
    assert manifest["manifest_version"] == 3
    assert surface["manifest"] == "extension/manifest.json"
    assert surface["package"] == "extension/package.json"


def test_public_surface_permissions_match_manifest() -> None:
    manifest = load_json(EXT / "manifest.json")
    surface = load_json(EXT / "public-surface.json")["permissions"]
    assert surface["required"] == manifest["permissions"]
    assert surface["optional"] == manifest["optional_permissions"]
    assert surface["optional_host"] == manifest.get("optional_host_permissions", [])
    assert manifest.get("optional_host_permissions", []) == []
    assert "alarms" not in manifest["optional_permissions"]


def test_all_required_surfaces_exist_and_are_nonempty() -> None:
    surface = load_json(EXT / "public-surface.json")
    missing = []
    for entry in surface["surfaces"]:
        path = ROOT / entry["path"]
        if not path.is_file() or path.stat().st_size == 0:
            missing.append(entry["path"])
    assert not missing, missing


def test_readme_privacy_permissions_and_store_listing_are_complete() -> None:
    manifest = load_json(EXT / "manifest.json")
    readme = (EXT / "README.md").read_text(encoding="utf-8")
    privacy = (EXT / "privacy.html").read_text(encoding="utf-8")
    justifications = (EXT / "permission-justifications.md").read_text(encoding="utf-8")
    listing = (EXT / "store-listing.md").read_text(encoding="utf-8")
    assert "0.2.0" in readme
    assert "first-message authentication" in readme
    assert "permission-justifications.md" in readme and "privacy.html" in readme
    for permission in manifest["permissions"] + manifest["optional_permissions"]:
        assert f"`{permission}`" in justifications, permission
    for phrase in (
        "Page text and screenshots",
        "does not sell data",
        "encrypted for your Windows account",
        "a file only your account can read",
        "data-flow",
    ):
        assert phrase in privacy, phrase
    assert "extension/privacy.html" in listing
    assert "https://openbrowser.me/privacy" in listing
    summary = listing.split("## 2. Summary", 1)[1].split("## 3.", 1)[0].strip()
    assert 0 < len(summary) <= 132, len(summary)
    for asset in (
        "extension/store/screenshot-1280x800-dark.png",
        "extension/store/screenshot-1280x800-light.png",
        "extension/store/screenshot-1280x800-intelligent-ui-dark.png",
        "extension/store/screenshot-1280x800-charts-dark.png",
        "extension/store/screenshot-1280x800-workers-dark.png",
        "extension/store/promo-440x280.png",
    ):
        assert asset in listing, asset
    assert "No host permissions are declared" in justifications
    assert "alarms" not in justifications
    assert "Optional host permissions" not in justifications
    assert "Secret redaction in logs, screenshots, prompts, and receipts" not in privacy
    assert "not pixel-redacted" in privacy
    assert "same OS user" in privacy


def test_docs_navigation_root_readme_and_skill_reference_extension() -> None:
    docs = load_json(ROOT / "docs/docs.json")
    customize = next(
        group
        for group in docs["navigation"]["tabs"][0]["groups"]
        if isinstance(group, dict) and group.get("group") == "Customize"
    )
    integration = next(
        item for item in customize["pages"] if isinstance(item, dict) and item.get("group") == "Integration"
    )
    assert "customize/integrations/chrome-extension" in integration["pages"]
    page = (ROOT / "docs/customize/integrations/chrome-extension.mdx").read_text(encoding="utf-8")
    assert "0.2.0" in page and "permission-justifications.md" in page
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    assert re.search(r"^## \d+\. Chrome extension agent workspace$", readme, re.MULTILINE)
    assert "extension/README.md" in readme
    skill = (ROOT / "plugin/skills/setup/SKILL.md").read_text(encoding="utf-8")
    assert "## 10. Chrome extension workspace" in skill
    assert "0.2.0" in skill
    manifest = load_json(EXT / "manifest.json")
    surfaces = readme + page + skill + (EXT / "README.md").read_text(encoding="utf-8")
    assert "local or remote" not in surfaces.lower()
    assert "remote runtimes must use wss://" not in surfaces.lower()
    sources = "\n".join(
        path.read_text(encoding="utf-8")
        for path in (EXT / "src").rglob("*")
        if path.suffix in {".ts", ".tsx"} and ".test." not in path.name
    )
    for permission in manifest["optional_permissions"]:
        pattern = re.compile(
            r"permissions\.request\(\{\s*permissions:\s*\[[^\]]*[\"']" + re.escape(permission) + r"[\"']"
        )
        assert pattern.search(sources), permission


def test_loopback_surfaces_do_not_claim_remote_hosts() -> None:
    surfaces = [
        EXT / "README.md",
        EXT / "store-listing.md",
        ROOT / "docs/customize/integrations/chrome-extension.mdx",
        ROOT / "plugin/skills/setup/SKILL.md",
        ROOT / "README.md",
    ]
    for path in surfaces:
        lowered = path.read_text(encoding="utf-8").lower()
        assert "remote hosts and paired devices" not in lowered, path
        assert "paired devices" not in lowered, path
        assert "b --> r[" not in lowered, path
    readme = (EXT / "README.md").read_text(encoding="utf-8")
    assert "rejects non-loopback binds" in readme


def test_experimental_adapters_are_disclosed_in_store_listing_and_workspace() -> None:
    listing = (EXT / "store-listing.md").read_text(encoding="utf-8")
    assert "experimental" in listing.lower()
    for adapter in ("Claude Code", "OpenCode", "Cursor"):
        assert adapter in listing
    views = (EXT / "src/shell/Views.tsx").read_text(encoding="utf-8")
    assert "selectedHarness?.experimental" in views
    assert "We have not tested a signed-in run with it yet" in views


def test_new_public_docs_have_no_em_dash() -> None:
    paths = [
        EXT / "README.md",
        EXT / "privacy.html",
        EXT / "permission-justifications.md",
        EXT / "store-listing.md",
        ROOT / "docs/customize/integrations/chrome-extension.mdx",
    ]
    offenders = [str(path.relative_to(ROOT)) for path in paths if "\u2014" in path.read_text(encoding="utf-8")]
    assert not offenders, offenders


def test_manifest_csp_and_action_are_mv3_safe() -> None:
    manifest = load_json(EXT / "manifest.json")
    csp = manifest["content_security_policy"]["extension_pages"]
    assert "script-src 'self'" in csp
    assert "'wasm-unsafe-eval'" in csp
    assert "'unsafe-eval'" not in csp
    assert "unsafe-inline" not in csp
    assert "default_popup" not in manifest["action"]
    assert manifest["background"]["service_worker"] == "background.js"


def test_built_html_has_no_remote_executable_assets() -> None:
    dist = EXT / "dist"
    if not dist.is_dir():
        return
    offenders = []
    for path in dist.rglob("*.html"):
        text = path.read_text(encoding="utf-8")
        if re.search(r"<(?:script|link)[^>]+(?:src|href)=[\"']https?://", text, re.I):
            offenders.append(str(path.relative_to(ROOT)))
    assert not offenders, offenders


def test_store_images_have_required_dimensions() -> None:
    expected = {
        "screenshot-1280x800-dark.png": (1280, 800),
        "screenshot-1280x800-light.png": (1280, 800),
        "screenshot-1280x800-intelligent-ui-dark.png": (1280, 800),
        "screenshot-1280x800-charts-dark.png": (1280, 800),
        "screenshot-1280x800-workers-dark.png": (1280, 800),
        "promo-440x280.png": (440, 280),
    }
    for name, dimensions in expected.items():
        data = (EXT / "store" / name).read_bytes()
        assert data[:8] == b"\x89PNG\r\n\x1a\n"
        width, height = struct.unpack(">II", data[16:24])
        assert (width, height) == dimensions


def _png_rgba_rows(path: Path) -> tuple[int, int, list[bytes]]:
    """Decode an 8-bit RGBA PNG without a third party library."""
    import zlib

    data = path.read_bytes()
    assert data[:8] == b"\x89PNG\r\n\x1a\n"
    width, height, depth, color_type = struct.unpack(">IIBB", data[16:26])
    assert (depth, color_type) == (8, 6), f"{path.name} must be 8-bit RGBA"
    position, compressed = 8, b""
    while position < len(data):
        (length,) = struct.unpack(">I", data[position : position + 4])
        kind = data[position + 4 : position + 8]
        if kind == b"IDAT":
            compressed += data[position + 8 : position + 8 + length]
        position += 12 + length
    raw, stride, rows, previous = zlib.decompress(compressed), width * 4, [], bytearray(width * 4)
    offset = 0
    for _ in range(height):
        method, line = raw[offset], bytearray(raw[offset + 1 : offset + 1 + stride])
        offset += 1 + stride
        for index in range(stride):
            left = line[index - 4] if index >= 4 else 0
            up = previous[index]
            corner = previous[index - 4] if index >= 4 else 0
            if method == 1:
                line[index] = (line[index] + left) & 255
            elif method == 2:
                line[index] = (line[index] + up) & 255
            elif method == 3:
                line[index] = (line[index] + ((left + up) >> 1)) & 255
            elif method == 4:
                estimate = left + up - corner
                distances = (abs(estimate - left), abs(estimate - up), abs(estimate - corner))
                line[index] = (line[index] + (left, up, corner)[distances.index(min(distances))]) & 255
        rows.append(bytes(line))
        previous = line
    return width, height, rows


def test_extension_icons_are_the_brand_tile_at_every_size() -> None:
    manifest = load_json(EXT / "manifest.json")
    for section in (manifest["icons"], manifest["action"]["default_icon"]):
        assert set(section) == {"16", "32", "48", "128"}
        for size, relative in section.items():
            width, height, rows = _png_rgba_rows(EXT / relative)
            assert (width, height) == (int(size), int(size)), relative
            pixels = [row[x : x + 4] for row in rows for x in range(0, len(row), 4)]
            greens = [p for p in pixels if p[3] == 255 and p[1] > p[0] + 40 and p[1] > p[2] + 20]
            whites = [p for p in pixels if p[3] == 255 and min(p[:3]) > 235]
            assert len(greens) > len(pixels) * 0.45, f"{relative} must be mostly the brand green tile"
            assert len(whites) >= max(6, len(pixels) // 40), f"{relative} must show the white pulse"
            assert pixels[0][3] < 255, f"{relative} must have transparent rounded corners"


def test_page_logo_is_the_same_ring_and_dot_as_the_extension_icon() -> None:
    icon = (EXT / "icons" / "icon.svg").read_text(encoding="utf-8")
    glyph = (EXT / "src" / "components" / "BrandGlyph.tsx").read_text(encoding="utf-8")
    ring = re.search(r'<path d="([^"]+)"[^>]*stroke-width="([^"]+)"', icon)
    dot = re.search(r'<circle cx="([^"]+)" cy="([^"]+)" r="([^"]+)"', icon)
    assert ring and dot, "icon.svg must be one ring and one dot on the tile"
    assert f'd="{ring.group(1)}"' in glyph, "BrandGlyph ring path must match icon.svg"
    assert f'strokeWidth="{ring.group(2)}"' in glyph
    assert f'r="{dot.group(3)}"' in glyph
    assert icon.count("<path") == 1 and icon.count("<circle") == 1, "no leftover pulse path in icon.svg"


def test_workspace_page_declares_the_extension_icon() -> None:
    html = (EXT / "workspace.html").read_text(encoding="utf-8")
    links = re.findall(r'<link rel="icon"[^>]*href="\./([^"]+)"', html)
    assert links, "the workspace page needs a tab icon"
    for link in links:
        assert (EXT / link).is_file(), link
    assert "icons/icon.svg" in links


def test_package_is_deterministic_and_excludes_legacy() -> None:
    dist = EXT / "dist"
    if not dist.is_dir():
        return
    command = ["uv", "run", "python", "scripts/package_extension.py"]
    first = subprocess.run(command, cwd=EXT, check=True, capture_output=True, text=True)
    first_archive = json.loads(first.stdout)
    second = subprocess.run(command, cwd=EXT, check=True, capture_output=True, text=True)
    second_archive = json.loads(second.stdout)
    assert first_archive["sha256"] == second_archive["sha256"]
    version = load_json(EXT / "manifest.json")["version"]
    package_manifest = load_json(EXT / "build" / f"openbrowser-extension-{version}.manifest.json")
    paths = [entry["path"] for entry in package_manifest["files"]]
    assert not any(path.startswith("legacy/") or path.startswith(".env") for path in paths)
    assert package_manifest["archive"]["sha256"] == first_archive["sha256"]


def test_every_docs_page_declares_a_sidebar_icon() -> None:
    pages = sorted((ROOT / "docs").rglob("*.mdx"))
    assert pages
    missing = []
    for path in pages:
        text = path.read_text(encoding="utf-8")
        frontmatter = text.split("---", 2)[1] if text.startswith("---") else ""
        if not re.search(r'^icon:\s*"[^"]+"\s*$', frontmatter, re.MULTILINE):
            missing.append(path.relative_to(ROOT).as_posix())
    assert not missing, missing
