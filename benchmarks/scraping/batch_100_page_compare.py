"""Exact 100-page batch proof: OpenBrowser HTTP batch vs Playwright CLI.

Both arms must return the same 2000 ordered row IDs. The OpenBrowser arm
uses scrape_pages over 100 URLs. The Playwright CLI arm follows the fixture
next links. Five interleaved samples per arm are reported with p50 and p95.
"""

from __future__ import annotations

import argparse
import asyncio
import contextlib
import json
import os
import random
import statistics
import sys
import threading
import time
from dataclasses import replace
from datetime import datetime, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

ROOT = Path.cwd()
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))
PAGE_COUNT = 100
PAGE_SIZE = 20
TOTAL_ROWS = PAGE_COUNT * PAGE_SIZE


def page_html(page: int) -> str:
    start = (page - 1) * PAGE_SIZE
    rows = "\n".join(
        f'<tr data-id="page-{page}-row-{index}"><td>{start + index}</td><td>Name {start + index}</td></tr>'
        for index in range(PAGE_SIZE)
    )
    next_link = f'<a id="next" href="/pagination?page={page + 1}">next</a>' if page < PAGE_COUNT else ""
    return f"""<!doctype html>
<html><head><title>Pagination {page}</title></head>
<body><h1>Pagination {page}</h1>
<table><thead><tr><th>id</th><th>name</th></tr></thead>
<tbody>{rows}</tbody></table>
{next_link}
</body></html>"""


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *_args, **_kwargs) -> None:
        return

    def do_GET(self) -> None:
        parsed = urlparse(self.path)
        if parsed.path != "/pagination":
            body = b"not found"
            self.send_response(404)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
            return
        page = int(parse_qs(parsed.query).get("page", ["1"])[0])
        body = page_html(page).encode()
        self.send_response(200)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)


class Server(ThreadingHTTPServer):
    daemon_threads = True


def ids_from_openbrowser(results: list[dict]) -> list[str]:
    ids: list[str] = []
    for result in results:
        if not result.get("ok"):
            continue
        for item in result.get("content") or []:
            row_id = (item.get("attributes") or {}).get("data-id")
            if row_id:
                ids.append(row_id)
    return ids


def exact(ids: list[str]) -> bool:
    expected = [f"page-{page}-row-{index}" for page in range(1, PAGE_COUNT + 1) for index in range(PAGE_SIZE)]
    return ids == expected


def bootstrap_ci(values: list[float], *, seed: int = 0, iterations: int = 2000) -> dict:
    rng = random.Random(seed)
    medians = []
    for _ in range(iterations):
        sample = [values[rng.randrange(len(values))] for _ in values]
        medians.append(statistics.median(sample))
    medians.sort()
    return {
        "low": round(medians[int(0.025 * iterations)], 3),
        "high": round(medians[int(0.975 * iterations) - 1], 3),
    }


def summary(values: list[float]) -> dict:
    ordered = sorted(values)
    p95_index = min(len(ordered) - 1, max(0, round(0.95 * (len(ordered) - 1))))
    return {
        "count": len(values),
        "p50_ms": round(statistics.median(values), 3),
        "p95_ms": round(ordered[p95_index], 3),
        "mean_ms": round(statistics.fmean(values), 3),
    }


PLAYWRIGHT_PROGRAM = """async (page) => {
  await page.goto(%s);
  const ids = [];
  for (;;) {
    ids.push(...await page.$$eval('tbody tr[data-id]', (rows) => rows.map((row) => row.dataset.id)));
    const next = await page.$('#next');
    if (!next) break;
    const current = new URL(page.url()).searchParams.get('page');
    await Promise.all([
      page.waitForURL((url) => new URL(url).searchParams.get('page') !== current),
      next.click(),
    ]);
  }
  return { ids };
}"""


async def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--samples", type=int, default=5)
    parser.add_argument(
        "--output",
        type=Path,
        default=ROOT / "benchmarks/scraping/results/results-scraping-batch-100p-ob128-2026-12-11.json",
    )
    args = parser.parse_args()
    if args.samples < 2:
        parser.error("--samples must be at least 2")
    os.environ.setdefault("ANONYMIZED_TELEMETRY", "false")
    from benchmarks.interactive.adapters.playwright_cli import PlaywrightCliArm
    from benchmarks.interactive.warm_benchmark import make_context
    from openbrowser.browser import BrowserProfile, BrowserSession
    from openbrowser.code_use.namespace import create_namespace
    from openbrowser.tools.service import CodeAgentTools

    server = Server(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    host, port = server.server_address[:2]
    base_url = f"http://{host}:{port}"
    urls = [f"{base_url}/pagination?page={page}" for page in range(1, PAGE_COUNT + 1)]
    playwright_code = PLAYWRIGHT_PROGRAM % json.dumps(f"{base_url}/pagination?page=1")

    work = Path("/tmp/ob-100-page-batch")
    ctx = make_context(work, "playwright-cli")
    session = BrowserSession(
        browser_profile=BrowserProfile(
            headless=True,
            enable_default_extensions=False,
            args=["--use-mock-keychain"],
        )
    )
    namespace = create_namespace(browser_session=session, tools=CodeAgentTools())
    playwright = PlaywrightCliArm()
    samples: list[dict] = []
    load_before = list(os.getloadavg()) if hasattr(os, "getloadavg") else []
    try:
        await namespace["scrape_pages"](urls, concurrency=5, format="json", selector="tbody tr", engine="http")
        playwright.warmup(ctx)
        warm = playwright.execute_program(ctx, playwright_code, timeout=300)
        if not warm.ok or not exact(list((warm.reported or {}).get("ids") or [])):
            raise RuntimeError(f"Playwright warmup oracle failed: {warm.error}")

        for sample in range(args.samples):
            order = ["openbrowser", "playwright"] if sample % 2 == 0 else ["playwright", "openbrowser"]
            for arm in order:
                started = time.perf_counter_ns()
                if arm == "openbrowser":
                    results = await namespace["scrape_pages"](
                        urls, concurrency=5, format="json", selector="tbody tr", engine="http"
                    )
                    ids = ids_from_openbrowser(results)
                    ok = exact(ids)
                    detail = "" if ok else f"ids={len(ids)} unique={len(set(ids))}"
                else:
                    result = playwright.execute_program(ctx, playwright_code, timeout=300)
                    ids = list((result.reported or {}).get("ids") or [])
                    ok = result.ok and exact(ids)
                    detail = result.error or ("" if ok else f"ids={len(ids)} unique={len(set(ids))}")
                elapsed_ms = (time.perf_counter_ns() - started) / 1_000_000
                samples.append(
                    {"arm": arm, "sample": sample, "ok": ok, "latency_ms": round(elapsed_ms, 3), "detail": detail}
                )
                print(f"{arm} sample {sample} {'ok' if ok else 'fail'} {elapsed_ms:.1f} ms", flush=True)
    finally:
        with contextlib.suppress(Exception):
            playwright.cleanup(ctx)
        with contextlib.suppress(Exception):
            await session.kill()
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)

    groups = {arm: [sample for sample in samples if sample["arm"] == arm] for arm in ("openbrowser", "playwright")}
    report = {
        "verified_at": datetime.now(timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z"),
        "pages": PAGE_COUNT,
        "rows": TOTAL_ROWS,
        "samples_per_arm": args.samples,
        "concurrency": 5,
        "load_before": load_before,
        "load_after": list(os.getloadavg()) if hasattr(os, "getloadavg") else [],
        "samples": samples,
        "groups": {},
    }
    for arm, group in groups.items():
        ok = [sample for sample in group if sample["ok"]]
        report["groups"][arm] = {
            "ok": len(ok),
            "runs": len(group),
            "latency": summary([sample["latency_ms"] for sample in ok]),
            "errors": sorted({sample["detail"] for sample in group if sample["detail"]}),
        }
    openbrowser_p50 = report["groups"]["openbrowser"]["latency"].get("p50_ms")
    playwright_p50 = report["groups"]["playwright"]["latency"].get("p50_ms")
    if openbrowser_p50 and playwright_p50:
        report["p50_speedup"] = round(playwright_p50 / openbrowser_p50, 3)
    paired_ratios = []
    for sample in range(args.samples):
        openbrowser_sample = next(
            item for item in groups["openbrowser"] if item["sample"] == sample and item["ok"]
        )
        playwright_sample = next(
            item for item in groups["playwright"] if item["sample"] == sample and item["ok"]
        )
        paired_ratios.append(playwright_sample["latency_ms"] / openbrowser_sample["latency_ms"])
    if paired_ratios:
        report["paired_ratios"] = [round(value, 3) for value in paired_ratios]
        report["paired_speedup_p50"] = round(statistics.median(paired_ratios), 3)
        report["paired_speedup_ci95"] = bootstrap_ci(paired_ratios)
    report["result"] = "PASS" if all(group["ok"] == group["runs"] for group in report["groups"].values()) else "FAIL"

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    path = args.output
    print("RESULT", report["result"], "p50_speedup", report.get("p50_speedup"))
    print("EVIDENCE", path)
    return 0 if report["result"] == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main()))
