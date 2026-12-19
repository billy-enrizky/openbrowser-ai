"""Probe the Linux stealth fingerprint with Chrome for Testing.

Diagnostic and regression probe for the Linux gaps in the stealth audit:
software WebGL, media devices, notification state, client hints, and geometry.
Core automation invariants fail the run; WebGL and media are reported.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import shutil
import tempfile
import time
from pathlib import Path

from openbrowser.browser.session import BrowserSession

JS = """(async () => {
  const out = {
    ua: navigator.userAgent,
    webdriver: navigator.webdriver,
    platform: navigator.platform,
    languages: Array.from(navigator.languages || []),
    hardwareConcurrency: navigator.hardwareConcurrency,
    deviceMemory: navigator.deviceMemory ?? null,
    plugins: navigator.plugins ? navigator.plugins.length : 0,
    mimeTypes: navigator.mimeTypes ? navigator.mimeTypes.length : 0,
    outer: [window.outerWidth, window.outerHeight],
    inner: [innerWidth, innerHeight],
    screen: [screen.width, screen.height, screen.availWidth, screen.availHeight],
    chromeKeys: window.chrome ? Object.keys(window.chrome).sort() : null,
    notification: null,
    notificationQuery: null,
    mediaDevices: null,
    brands: null,
    high: null,
    webglVendor: "",
    webglRenderer: "",
    webglLimits: null,
    webgpuAdapter: null,
    webglProbeInjected: false,
    webglOriginalVendor: "",
    webglOriginalRenderer: "",
    webglPatchSource: "",
    webglTokenNative: null,
    webgl2TokenNative: null
  };
  try {
    out.notification = Notification.permission;
    out.notificationQuery = (await navigator.permissions.query({name:'notifications'})).state;
  } catch (e) { out.notificationError = String(e); }
  try {
    const canvas = document.createElement('canvas');
    const gl = canvas.getContext('webgl') || canvas.getContext('experimental-webgl');
    if (gl) {
      const debug = gl.getExtension('WEBGL_debug_renderer_info');
      out.webglVendor = debug ? gl.getParameter(debug.UNMASKED_VENDOR_WEBGL) : gl.getParameter(gl.VENDOR);
      out.webglRenderer = debug ? gl.getParameter(debug.UNMASKED_RENDERER_WEBGL) : gl.getParameter(gl.RENDERER);
    }
  } catch (e) { out.webglError = String(e); }
  try {
    const probe = window.__obWebglProbe || null;
    out.webglProbeInjected = Boolean(probe);
    if (probe) {
      out.webglOriginalVendor = probe.original ? probe.original.vendor : "";
      out.webglOriginalRenderer = probe.original ? probe.original.renderer : "";
      out.webglPatchSource = probe.source || "";
    }
    out.webglTokenNative = WebGLRenderingContext.prototype.getParameter.toString().includes('[native code]');
    if (window.WebGL2RenderingContext) {
      out.webgl2TokenNative = WebGL2RenderingContext.prototype.getParameter.toString().includes('[native code]');
    }
    const limitsCanvas = document.createElement('canvas');
    const limitsGl = limitsCanvas.getContext('webgl') || limitsCanvas.getContext('experimental-webgl');
    if (limitsGl) {
      out.webglLimits = {
        maxTextureSize: limitsGl.getParameter(limitsGl.MAX_TEXTURE_SIZE),
        maxRenderbufferSize: limitsGl.getParameter(limitsGl.MAX_RENDERBUFFER_SIZE),
        maxViewportDims: Array.from(limitsGl.getParameter(limitsGl.MAX_VIEWPORT_DIMS) || []),
        maxVertexAttribs: limitsGl.getParameter(limitsGl.MAX_VERTEX_ATTRIBS),
        maxFragmentUniformVectors: limitsGl.getParameter(limitsGl.MAX_FRAGMENT_UNIFORM_VECTORS),
        aliasedLineWidthRange: Array.from(limitsGl.getParameter(limitsGl.ALIASED_LINE_WIDTH_RANGE) || [])
      };
    }
  } catch (e) { out.webglProbeError = String(e); }
  try {
    if (navigator.gpu && navigator.gpu.requestAdapter) {
      const adapter = await navigator.gpu.requestAdapter();
      out.webgpuAdapter = adapter ? {
        vendor: adapter.info ? adapter.info.vendor : null,
        architecture: adapter.info ? adapter.info.architecture : null,
        device: adapter.info ? adapter.info.device : null,
        description: adapter.info ? adapter.info.description : null
      } : null;
    }
  } catch (e) { out.webgpuError = String(e); }
  try {
    out.mediaDevices = navigator.mediaDevices && navigator.mediaDevices.enumerateDevices
      ? (await navigator.mediaDevices.enumerateDevices()).map((d) => d.kind)
      : null;
  } catch (e) { out.mediaError = String(e); }
  if (navigator.userAgentData) {
    out.brands = Array.from(navigator.userAgentData.brands || []);
    out.mobile = navigator.userAgentData.mobile;
    try {
      out.high = await navigator.userAgentData.getHighEntropyValues([
        'uaFullVersion', 'fullVersionList', 'platformVersion', 'architecture', 'bitness'
      ]);
    } catch (e) { out.highError = String(e); }
  }
  return out;
})()"""


RENDERER_PROFILES: dict[str, dict[str, str]] = {
    "native": {},
    "intel": {
        "vendor": "Google Inc. (Intel)",
        "renderer": "ANGLE (Intel, Mesa Intel(R) UHD Graphics 630 (CFL GT2), OpenGL 4.6)",
    },
    "amd": {
        "vendor": "Google Inc. (AMD)",
        "renderer": "ANGLE (AMD, AMD Radeon RX 6600 (RADV NAVI23), OpenGL 4.6)",
    },
    "nvidia": {
        "vendor": "Google Inc. (NVIDIA Corporation)",
        "renderer": "ANGLE (NVIDIA Corporation, NVIDIA GeForce GTX 1650/PCIe/SSE2, OpenGL 4.6.0)",
    },
}

_OVERRIDE_SCRIPT = """(() => {
  const target = {vendor: %(vendor)s, renderer: %(renderer)s};
  try {
    const canvas = document.createElement('canvas');
    const capture = canvas.getContext('webgl');
    const original = WebGLRenderingContext.prototype.getParameter;
    const originalToString = Function.prototype.toString;
    const originalValues = capture
      ? {vendor: original.call(capture, 37445), renderer: original.call(capture, 37446)}
      : null;
    const patched = function getParameter(parameter) {
      if (parameter === 37445) return target.vendor;
      if (parameter === 37446) return target.renderer;
      return original.call(this, parameter);
    };
    const source = originalToString.call(patched);
    Function.prototype.toString = function toString() {
      if (this === patched) return 'function getParameter() { [native code] }';
      return originalToString.call(this);
    };
    WebGLRenderingContext.prototype.getParameter = patched;
    if (window.WebGL2RenderingContext) {
      WebGL2RenderingContext.prototype.getParameter = patched;
    }
    Object.defineProperty(window, '__obWebglProbe', {
      value: {target: target, original: originalValues, source: source}
    });
  } catch (e) {
    Object.defineProperty(window, '__obWebglProbe', {value: {error: String(e)}});
  }
})();
"""


def renderer_override_script(profile: str) -> str:
    """Return a diagnostic document-start script for one renderer profile."""
    if profile == "native":
        return ""
    values = RENDERER_PROFILES[profile]
    return _OVERRIDE_SCRIPT % {
        "vendor": json.dumps(values["vendor"]),
        "renderer": json.dumps(values["renderer"]),
    }


def summarize(fingerprint: dict) -> dict:
    """Return the core automation checks for one fingerprint."""
    brands = fingerprint.get("brands")
    high = fingerprint.get("high")
    full = high.get("fullVersionList") if isinstance(high, dict) else None
    brand_items = [item for item in brands if isinstance(item, dict)] if isinstance(brands, list) else []
    full_items = [item for item in full if isinstance(item, dict)] if isinstance(full, list) else []
    checks = {
        "ua_not_headless": "HeadlessChrome" not in str(fingerprint.get("ua") or ""),
        "webdriver_false": fingerprint.get("webdriver") is False,
        "brands_present": bool(brand_items),
        "full_version_list_present": bool(full_items),
        "brand_strings_match": [item.get("brand") for item in brand_items]
        == [item.get("brand") for item in full_items],
        "no_headless_brand": not any(
            "headless" in str(item.get("brand", "")).lower() for item in brand_items + full_items
        ),
        "webgl_present": bool(fingerprint.get("webglVendor")) and bool(fingerprint.get("webglRenderer")),
    }
    return {"checks": checks, "passed": all(checks.values())}


async def probe(
    url: str,
    executable_path: str | None,
    extra_args: list[str] | None = None,
    renderer: str = "native",
) -> dict:
    """Run one headless stealth session and return its fingerprint."""
    profile = tempfile.mkdtemp(prefix="ob-linux-stealth-")
    session = BrowserSession(
        headless=True,
        user_data_dir=profile,
        executable_path=executable_path,
        args=extra_args or None,
    )
    try:
        await session.start()
        script = renderer_override_script(renderer)
        if script:
            cdp = await session.get_or_create_cdp_session()
            await session.cdp_client.send.Page.addScriptToEvaluateOnNewDocument(
                params={"source": script},
                session_id=str(cdp.session_id),
            )
        await session.navigate_to(url, wait_until="domcontentloaded")
        cdp = await session.get_or_create_cdp_session()
        result = await session.cdp_client.send.Runtime.evaluate(
            params={"expression": JS, "returnByValue": True, "awaitPromise": True},
            session_id=str(cdp.session_id),
        )
        return result.get("result", {}).get("value") or {}
    finally:
        await session.kill()
        shutil.rmtree(profile, ignore_errors=True)


def write_summary(payload: dict) -> None:
    """Append a compact markdown table to the GitHub job summary."""
    path = os.environ.get("GITHUB_STEP_SUMMARY")
    if not path:
        return
    fingerprint = payload["fingerprint"]
    rows = [
        ("Mode", payload["mode"]),
        ("Chrome", payload.get("chrome") or "system"),
        ("UA", fingerprint.get("ua")),
        ("webdriver", fingerprint.get("webdriver")),
        ("webglVendor", fingerprint.get("webglVendor")),
        ("webglRenderer", fingerprint.get("webglRenderer")),
        ("webglOriginalRenderer", fingerprint.get("webglOriginalRenderer")),
        ("webglTokenNative", fingerprint.get("webglTokenNative")),
        ("webgpuAdapter", fingerprint.get("webgpuAdapter")),
        ("mediaDevices", fingerprint.get("mediaDevices")),
        ("notification", f"{fingerprint.get('notification')} / {fingerprint.get('notificationQuery')}"),
        ("plugins", fingerprint.get("plugins")),
        ("outer", fingerprint.get("outer")),
        ("inner", fingerprint.get("inner")),
        ("screen", fingerprint.get("screen")),
        ("brands", fingerprint.get("brands")),
        ("fullVersionList", (fingerprint.get("high") or {}).get("fullVersionList")),
        ("checks", payload["checks"]),
        ("passed", payload["passed"]),
    ]
    lines = [f"## Linux stealth probe: {payload['mode']}", "", "| Field | Value |", "| --- | --- |"]
    for key, value in rows:
        lines.append(f"| {key} | `{json.dumps(value)}` |")
    with Path(path).open("a", encoding="utf-8") as handle:
        handle.write("\n".join(lines) + "\n")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=("software", "gpu"), required=True)
    parser.add_argument("--url", default="https://example.com")
    parser.add_argument("--output", required=True)
    parser.add_argument("--extra-arg", action="append", default=[])
    parser.add_argument("--webgl-renderer", choices=tuple(RENDERER_PROFILES), default="native")
    args = parser.parse_args()

    if args.mode == "gpu":
        os.environ["OPENBROWSER_HEADLESS_GPU"] = "1"
    else:
        os.environ.pop("OPENBROWSER_HEADLESS_GPU", None)
    os.environ.setdefault("OPENBROWSER_STEALTH", "1")
    os.environ.setdefault("OPENBROWSER_ALLOW_NO_SANDBOX", "true")
    os.environ.setdefault("OPENBROWSER_SETUP_LOGGING", "false")

    executable_path = os.environ.get("CHROME_BIN")
    fingerprint = asyncio.run(probe(args.url, executable_path, args.extra_arg, args.webgl_renderer))
    summary = summarize(fingerprint)
    payload = {
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "mode": args.mode,
        "url": args.url,
        "chrome": executable_path,
        "extra_args": args.extra_arg,
        "webgl_renderer": args.webgl_renderer,
        "fingerprint": fingerprint,
        **summary,
    }
    Path(args.output).write_text(json.dumps(payload, indent=2), encoding="utf-8")
    write_summary(payload)
    print(json.dumps(payload, indent=2))
    return 0 if summary["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
