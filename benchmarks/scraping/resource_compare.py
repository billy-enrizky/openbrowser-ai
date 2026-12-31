"""Measure peak RSS and CPU time for the local scraping arms.

The task oracle and arm implementations come from scrape_compare.py. This lane
adds a process-tree sampler around each measured task. It is a resource lane,
not a latency lane: the sampler adds a small amount of overhead. Use the normal
scraping lane for clean wall-clock comparisons.

No LLM, cloud service, Docker, or external network is used.
"""

from __future__ import annotations

import argparse
import asyncio
import contextlib
import hashlib
import json
import os
import platform
import resource as resource_module
import statistics
import subprocess
import sys
import tempfile
import threading
from pathlib import Path

import psutil

from .scrape_compare import (
    FIRECRAWL_ASSET_WAIT_MS,
    TASKS,
    BrowserArm,
    EgoLiteArm,
    FirecrawlArm,
    FirecrawlServer,
    FixtureServer,
    LightpandaArm,
    _measure,
    _prepare,
    _resolve_firecrawl_binary,
    _source_commit,
    _summary,
    assets_outcome,
    js_list_outcome,
    make_scrape_arm,
    pagination_outcome,
    static_outcome,
    table_outcome,
)

DEFAULT_ARMS = (
    "openbrowser-full",
    "openbrowser-lightweight",
    "openbrowser-no-render",
    "firecrawl-local",
)
METHOD_IN_PROCESS = "scraping-resource-native-tree-v3"
METHOD_EXTERNAL = "scraping-resource-external-tree-v4"
WORKER_PROTOCOL_VERSION = "ob-scrape-worker-v1"
OB_MODES = {
    "openbrowser-full": "full",
    "openbrowser-lightweight": "lightweight",
    "openbrowser-no-render": "no-render",
}


class OpenBrowserWorkerArm:
    """OpenBrowser render mode running in its own process tree (method v4).

    The benchmark controller owns the sampler, the fixture server, and the
    oracle. This worker owns only the shipped product and its Chrome, so
    ``resource_root_pids`` is the worker pid and the sampler's own CPU is never
    charged to the arm.
    """

    # The native scraping worker launches one headless shell per browser task.
    # These flags keep one process tree for text scraping. The shell is already
    # the product's default headless scrape engine; single-process avoids the
    # renderer/GPU fan-out that makes the resource lane pay for unused UI work.
    NATIVE_BROWSER_ARGS = (
        "--use-mock-keychain",
        "--single-process",
        "--no-zygote",
        "--disable-dev-shm-usage",
        "--disable-gpu",
        "--js-flags=--jitless",
        "--max-connections-per-host=1",
    )

    def __init__(
        self,
        name: str,
        render_mode: str,
        engine: str = "auto",
        chrome_path: str | None = None,
        root: Path | None = None,
        request_timeout: float = 180.0,
        worker_module: str = "benchmarks.scraping.ob_worker",
        native_binary: str | None = None,
        native_browser_path: str | None = None,
    ) -> None:
        self.name = name
        self.render_mode = render_mode
        self.engine = engine
        self.chrome_path = chrome_path
        self._root = Path(root) if root is not None else Path(__file__).resolve().parents[2]
        self._request_timeout = request_timeout
        self._worker_module = worker_module
        self._native_binary = native_binary
        self._native_browser_path = native_browser_path
        self._native_profile_root: Path | None = None
        self._native_backend = native_binary is not None
        self._process: asyncio.subprocess.Process | None = None
        self.stdout_skipped = 0

    async def start(self) -> None:
        if self._process is not None:
            return
        env = dict(os.environ)
        env.setdefault("ANONYMIZED_TELEMETRY", "false")
        if self._native_backend:
            await self._start_native(env)
            return
        self._process = await asyncio.create_subprocess_exec(
            sys.executable,
            "-m",
            self._worker_module,
            stdin=asyncio.subprocess.PIPE,
            stdout=asyncio.subprocess.PIPE,
            cwd=str(self._root),
            env=env,
        )
        await self._request(
            {
                "op": "init",
                "name": self.name,
                "mode": self.render_mode,
                "engine": self.engine,
                "chrome_path": self.chrome_path,
            }
        )

    async def _start_native(self, env: dict[str, str]) -> None:
        """Start the product-native scrape worker before any sample is timed."""
        from openbrowser.browser import BrowserProfile
        from openbrowser.browser.watchdogs.local_browser_watchdog import LocalBrowserWatchdog

        browser_path = self._native_browser_path
        if not browser_path:
            browser_path = LocalBrowserWatchdog._find_installed_browser_path(prefer_headless_shell=True)
        if not browser_path:
            raise RuntimeError("native OpenBrowser browser path could not be resolved")
        browser_path = await asyncio.to_thread(lambda: str(Path(browser_path).expanduser().resolve()))
        self._native_browser_path = browser_path
        self._native_profile_root = Path(tempfile.mkdtemp(prefix=f"openbrowser-native-{self.render_mode}-"))
        profile_dir = self._native_profile_root / "profile"
        downloads_dir = self._native_profile_root / "downloads"
        profile_dir.mkdir(parents=True, exist_ok=True)
        downloads_dir.mkdir(parents=True, exist_ok=True)
        profile = BrowserProfile(
            headless=True,
            render_mode=self.render_mode,
            enable_default_extensions=False,
            executable_path=browser_path,
            args=list(self.NATIVE_BROWSER_ARGS),
            keep_alive=False,
            user_data_dir=str(profile_dir),
            downloads_path=str(downloads_dir),
            chromium_sandbox=False,
        )
        argv = profile.get_args()
        env = dict(env)
        env["CHROME_BIN"] = browser_path
        env.setdefault("OPENBROWSER_SETUP_LOGGING", "false")
        assert self._native_binary is not None
        self._process = await asyncio.create_subprocess_exec(
            self._native_binary,
            "__scrape-worker",
            stdin=asyncio.subprocess.PIPE,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
            cwd=str(self._root),
            env=env,
        )
        await self._request(
            {
                "op": "init",
                "name": self.name,
                "mode": self.render_mode,
                "engine": self.engine,
                "chrome_path": browser_path,
                "argv": argv,
                "profile_dir": str(profile_dir.resolve()),
                "downloads_dir": str(downloads_dir.resolve()),
                "config_dir": str(self._native_profile_root.resolve()),
                "cwd": str(self._root),
                "engine_pin": {"CHROME_BIN": browser_path},
            }
        )

    async def _request(self, payload: dict) -> dict:
        process = self._process
        if process is None or process.stdin is None or process.stdout is None:
            raise RuntimeError("worker is not running")
        if process.returncode is not None:
            raise RuntimeError(f"worker exited before request: rc={process.returncode}")
        process.stdin.write((json.dumps(payload) + "\n").encode())
        await process.stdin.drain()
        skipped: list[str] = []
        for _ in range(200):
            try:
                raw = await asyncio.wait_for(process.stdout.readline(), self._request_timeout)
            except TimeoutError as error:
                raise RuntimeError(f"worker request timed out: {payload.get('op')}") from error
            if not raw:
                raise RuntimeError(f"worker closed the pipe: rc={process.returncode}")
            text = raw.decode(errors="replace").strip()
            if not text:
                continue
            try:
                response = json.loads(text)
            except json.JSONDecodeError:
                skipped.append(text[:300])
                continue
            if isinstance(response, dict) and "ok" in response:
                break
            skipped.append(text[:300])
        else:
            raise RuntimeError(f"worker sent no protocol response for {payload.get('op')}")
        self.stdout_skipped += len(skipped)
        for line in skipped:
            print(f"[worker stdout skipped] {line}", file=sys.stderr, flush=True)
        if not response.get("ok"):
            raise RuntimeError(response.get("error") or "worker request failed")
        return response

    async def prepare(self, task_name: str) -> None:
        payload: dict = {"op": "prepare", "task": task_name}
        if self._native_backend:
            # The native worker decides whether a page needs the lightweight
            # JavaScript DOM or the browser. Prelaunching Chrome for every
            # JavaScript task would charge an unused browser tree to the arm.
            payload["needs_browser"] = self.engine == "browser"
        await self._request(payload)

    async def _scrape(self, params: dict) -> dict:
        response = await self._request({"op": "scrape", "params": params})
        result = response.get("result")
        if not isinstance(result, dict):
            raise RuntimeError("worker returned no scrape result")
        self.last_engine = str(result.get("engine_used") or "")
        return result

    async def run_static(self, base: str):
        return static_outcome(await self._scrape({"url": f"{base}/static", "format": "markdown"}))

    async def run_js_list(self, base: str):
        return js_list_outcome(
            await self._scrape(
                {
                    "url": f"{base}/js-list",
                    "format": "json",
                    "selector": "#items [data-sku]",
                    "wait_for": '#items[data-count="30"]',
                }
            )
        )

    async def run_pagination(self, base: str):
        results = []
        for page in range(1, 6):
            results.append(
                await self._scrape(
                    {
                        "url": f"{base}/pagination?page={page}",
                        "format": "json",
                        "selector": "tbody tr",
                    }
                )
            )
        return pagination_outcome(results)

    async def run_table(self, base: str):
        return table_outcome(await self._scrape({"url": f"{base}/table", "format": "json", "selector": "tbody tr"}))

    async def run_assets(self, base: str):
        return assets_outcome(
            await self._scrape(
                {
                    "url": f"{base}/assets",
                    "format": "text",
                    "wait_for": '#headlines[data-count="20"]',
                }
            )
        )

    def resource_root_pids(self) -> list[int]:
        """Return the worker process; Chrome is its child."""
        process = self._process
        return [process.pid] if process is not None and process.returncode is None else []

    async def stop(self) -> None:
        process = self._process
        if process is None:
            return
        if self._native_backend:
            # The native worker exits when its stdin closes. Do not require a
            # final protocol line for a completed stop request.
            try:
                if process.stdin is not None:
                    process.stdin.write(b'{"op":"stop"}\n')
                    await process.stdin.drain()
                    process.stdin.close()
            except (BrokenPipeError, ConnectionResetError, RuntimeError):
                pass
        else:
            with contextlib.suppress(Exception):
                await self._request({"op": "stop"})
        try:
            await asyncio.wait_for(process.wait(), self._request_timeout)
        except TimeoutError:
            process.terminate()
            try:
                await asyncio.wait_for(process.wait(), 10.0)
            except TimeoutError:
                process.kill()
                await process.wait()
        finally:
            self._process = None
            if self._native_profile_root is not None:
                import shutil

                shutil.rmtree(self._native_profile_root, ignore_errors=True)
                self._native_profile_root = None


class ResourceSampler:
    """Sample the benchmark tree and the arm's native service tree.

    The legacy ``peak_rss_mb`` covers the controller plus every descendant. The
    ``service_tree_*`` fields cover only the roots the arm declares as its
    native service. Detached daemons such as the Playwright CLI session are
    included there and excluded from the controller's own memory.
    """

    def __init__(self, interval: float = 0.05, roots: list[int] | None = None) -> None:
        self.interval = interval
        self._root = psutil.Process(os.getpid())
        self._roots: list[psutil.Process] = []
        for pid in roots or []:
            try:
                if pid == os.getpid():
                    self._roots.append(self._root)
                else:
                    self._roots.append(psutil.Process(pid))
            except psutil.Error:
                continue
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._peak_rss = 0
        self._peak_service_rss = 0
        self._start_cpu: dict[int, float] = {}
        self._start_service_cpu: dict[int, float] = {}
        self._start_children = resource_module.getrusage(resource_module.RUSAGE_CHILDREN)

    def _tree(self) -> list[psutil.Process]:
        processes: list[psutil.Process] = []
        seen: set[int] = set()
        for root in [self._root, *self._roots]:
            try:
                for process in [root, *root.children(recursive=True)]:
                    if process.pid not in seen:
                        seen.add(process.pid)
                        processes.append(process)
            except psutil.Error:
                continue
        return processes

    def _service_processes(self) -> list[psutil.Process]:
        processes: list[psutil.Process] = []
        seen: set[int] = set()
        for root in self._roots:
            try:
                for process in [root, *root.children(recursive=True)]:
                    if process.pid not in seen:
                        seen.add(process.pid)
                        processes.append(process)
            except psutil.Error:
                continue
        return processes

    @staticmethod
    def _cpu_seconds(process: psutil.Process) -> float:
        if sys.platform.startswith("linux"):
            schedstat = _linux_schedstat_cpu_seconds(process.pid)
            if schedstat is not None:
                return schedstat
        times = process.cpu_times()
        return float(times.user + times.system)

    def _cpu_map(self, processes: list[psutil.Process]) -> dict[int, float]:
        """Read start/end CPU without crashing when a child exits between the walk and the read."""
        values: dict[int, float] = {}
        for process in processes:
            try:
                values[process.pid] = self._cpu_seconds(process)
            except psutil.Error:
                continue
        return values

    def _sample_once(self) -> None:
        total = 0
        for process in self._tree():
            try:
                if process.is_running():
                    total += process.memory_info().rss
            except psutil.Error:
                continue
        self._peak_rss = max(self._peak_rss, total)
        service_total = 0
        for process in self._service_processes():
            try:
                if process.is_running():
                    service_total += process.memory_info().rss
            except psutil.Error:
                continue
        self._peak_service_rss = max(self._peak_service_rss, service_total)

    def _loop(self) -> None:
        while not self._stop.is_set():
            self._sample_once()
            self._stop.wait(self.interval)

    def start(self) -> None:
        self._sample_once()
        self._start_cpu = self._cpu_map(self._tree())
        self._start_service_cpu = self._cpu_map(self._service_processes())
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()

    def stop(self) -> dict:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=2)
        self._sample_once()
        end_cpu = self._cpu_map(self._tree())
        live_cpu = 0.0
        for pid, started in self._start_cpu.items():
            if pid in end_cpu:
                live_cpu += max(0.0, end_cpu[pid] - started)
        end_service_cpu = self._cpu_map(self._service_processes())
        service_cpu = 0.0
        for pid, started in self._start_service_cpu.items():
            if pid in end_service_cpu:
                service_cpu += max(0.0, end_service_cpu[pid] - started)
        end_children = resource_module.getrusage(resource_module.RUSAGE_CHILDREN)
        reaped_cpu = max(
            0.0,
            (end_children.ru_utime - self._start_children.ru_utime)
            + (end_children.ru_stime - self._start_children.ru_stime),
        )
        if sys.platform == "darwin":
            maxrss_mb = end_children.ru_maxrss / (1024 * 1024)
        else:
            maxrss_mb = end_children.ru_maxrss / 1024
        return {
            "peak_rss_mb": round(self._peak_rss / (1024 * 1024), 3),
            "service_tree_rss_mb": round(self._peak_service_rss / (1024 * 1024), 3) if self._roots else None,
            "live_tree_cpu_ms": round(live_cpu * 1000, 3),
            "service_tree_cpu_ms": round(service_cpu * 1000, 3) if self._roots else None,
            "reaped_child_cpu_ms": round(reaped_cpu * 1000, 3),
            "child_maxrss_mb": round(maxrss_mb, 3),
            "service_root_count": len(self._roots),
        }


def _read_schedstat_nanoseconds(path: str) -> int | None:
    """Read the first ``/proc`` schedstat field (CPU time in nanoseconds).

    Returns None for a missing, empty, or malformed file so the caller can
    fall back to the tick-based psutil reading.
    """
    try:
        with open(path, "rb") as handle:
            line = handle.readline(128)
    except OSError:
        return None
    fields = line.split()
    if not fields:
        return None
    try:
        nanoseconds = int(fields[0])
    except ValueError:
        return None
    return nanoseconds if nanoseconds >= 0 else None


def _linux_schedstat_cpu_seconds(pid: int) -> float | None:
    """Return a Linux process CPU time in seconds at nanosecond resolution.

    ``psutil.Process.cpu_times`` reads ``/proc/<pid>/stat``, where utime and
    stime advance in 10 ms clock ticks on most kernels, so sub-tick CPU work
    rounds to zero. ``/proc/<pid>/task/<tid>/schedstat`` exposes each thread's
    scheduler runtime in nanoseconds. Sum the whole thread group the same way
    ``/proc/<pid>/stat`` aggregates utime and stime, and fall back to the
    process leader file when the task directory is unavailable. Returns None
    when no readable schedstat exists so the caller uses psutil.
    """
    task_dir = f"/proc/{pid}/task"
    try:
        tids = os.listdir(task_dir)
    except OSError:
        tids = []
    total = 0
    found = False
    for tid in tids:
        nanoseconds = _read_schedstat_nanoseconds(f"{task_dir}/{tid}/schedstat")
        if nanoseconds is not None:
            total += nanoseconds
            found = True
    if found:
        return total / 1_000_000_000
    nanoseconds = _read_schedstat_nanoseconds(f"/proc/{pid}/schedstat")
    if nanoseconds is None:
        return None
    return nanoseconds / 1_000_000_000


def _chrome_version(path: str | None) -> str:
    """Return the pinned Chrome version string, or an empty string when absent."""
    if not path:
        return ""
    try:
        completed = subprocess.run([path, "--version"], capture_output=True, text=True, timeout=20)
    except (OSError, subprocess.SubprocessError):
        return ""
    text = (completed.stdout or completed.stderr or "").strip()
    return text.rsplit(" ", 1)[-1] if text else ""


def _command_version(path: str | None, *args: str) -> str:
    """Return the version printed by a pinned binary, or an empty string."""
    if not path:
        return ""
    try:
        completed = subprocess.run([path, *args], capture_output=True, text=True, timeout=20, check=False)
    except (OSError, subprocess.SubprocessError):
        return ""
    text = (completed.stdout or completed.stderr or "").strip()
    return text.rsplit(" ", 1)[-1] if text else ""


def _lightpanda_version(path: str | None) -> str:
    return _command_version(path, "version")


def _playwright_provenance() -> dict:
    """Return the pinned Playwright surfaces without launching them."""
    try:
        from benchmarks.interactive.adapters.playwright_common import (
            CLI_VERSION,
            DEFAULT_CLI_BINARY,
            DEFAULT_MCP_BINARY,
            MCP_VERSION,
            PLAYWRIGHT_VERSION,
        )
    except Exception:
        return {}
    mcp = str(DEFAULT_MCP_BINARY)
    cli = str(DEFAULT_CLI_BINARY)
    return {
        "playwright": PLAYWRIGHT_VERSION,
        "mcp": MCP_VERSION,
        "cli": CLI_VERSION,
        "mcp_binary": mcp,
        "mcp_binary_sha256": _file_sha256(mcp),
        "cli_binary": cli,
        "cli_binary_sha256": _file_sha256(cli),
    }


def _file_sha256(path: str | None) -> str:
    """Return the file digest for provenance without loading the binary into memory."""
    if not path:
        return ""
    digest = hashlib.sha256()
    try:
        with open(path, "rb") as handle:
            for chunk in iter(lambda: handle.read(1024 * 1024), b""):
                digest.update(chunk)
    except OSError:
        return ""
    return digest.hexdigest()


def _build_arm(name: str, args: argparse.Namespace, firecrawl_server: FirecrawlServer | None):
    if name in OB_MODES:
        if getattr(args, "ob_in_process", False):
            return BrowserArm(name, OB_MODES[name], chrome_path=args.chrome)
        return OpenBrowserWorkerArm(
            name,
            OB_MODES[name],
            chrome_path=args.chrome,
            native_binary=getattr(args, "ob_native_bin", None),
            native_browser_path=getattr(args, "ob_native_browser", None),
        )
    if name in {"playwright-mcp", "playwright-cli"}:
        return make_scrape_arm(name)
    if name == "firecrawl-local":
        assert firecrawl_server is not None
        return FirecrawlArm(name, firecrawl_server, {"asset_heavy": FIRECRAWL_ASSET_WAIT_MS})
    if name == "firecrawl-local-auto":
        assert firecrawl_server is not None
        return FirecrawlArm(name, firecrawl_server, {})
    if name == "lightpanda":
        binary = args.lightpanda_bin or os.environ.get("LIGHTPANDA_BIN")
        if not binary:
            raise SystemExit("lightpanda needs --lightpanda-bin or LIGHTPANDA_BIN")
        return LightpandaArm(binary)
    if name == "blood-browser":
        return make_scrape_arm("blood-browser", blood_browser_bin=getattr(args, "blood_browser_bin", None))
    if name == "bareweb":
        return make_scrape_arm("bareweb", bareweb_bin=getattr(args, "bareweb_bin", None))
    if name == "ego-lite":
        return EgoLiteArm()
    raise SystemExit(f"unknown arm: {name}")


def _group(records: list[dict]) -> list[dict]:
    grouped: dict[tuple[str, str], list[dict]] = {}
    for record in records:
        grouped.setdefault((record["task"], record["arm"]), []).append(record)
    groups = []
    for (task, arm), items in sorted(grouped.items()):
        ok = [item for item in items if item["ok"]]
        groups.append(
            {
                "task": task,
                "arm": arm,
                "successes": len(ok),
                "runs": len(items),
                "ok": len(ok) == len(items) and bool(items),
                "latency": _summary([item["latency_ms"] for item in ok]),
                "peak_rss_mb_max": max((item["peak_rss_mb"] for item in ok), default=None),
                "peak_rss_mb_p50": statistics.median([item["peak_rss_mb"] for item in ok]) if ok else None,
                "service_tree_rss_mb_max": max(
                    (item.get("service_tree_rss_mb") for item in ok if item.get("service_tree_rss_mb") is not None),
                    default=None,
                ),
                "service_tree_rss_mb_p50": statistics.median(
                    [item["service_tree_rss_mb"] for item in ok if item.get("service_tree_rss_mb") is not None]
                )
                if any(item.get("service_tree_rss_mb") is not None for item in ok)
                else None,
                "primary_rss_mb_max": max(
                    (
                        item.get("service_tree_rss_mb")
                        if item.get("service_tree_rss_mb") is not None
                        else item["child_maxrss_mb"]
                        for item in ok
                    ),
                    default=None,
                ),
                "primary_rss_mb_p50": statistics.median(
                    [
                        item.get("service_tree_rss_mb")
                        if item.get("service_tree_rss_mb") is not None
                        else item["child_maxrss_mb"]
                        for item in ok
                    ]
                )
                if ok
                else None,
                "service_tree_cpu_ms_p50": statistics.median(
                    [item["service_tree_cpu_ms"] for item in ok if item.get("service_tree_cpu_ms") is not None]
                )
                if any(item.get("service_tree_cpu_ms") is not None for item in ok)
                else None,
                "primary_cpu_ms_p50": statistics.median(
                    [
                        item.get("service_tree_cpu_ms")
                        if item.get("service_tree_cpu_ms") is not None
                        else item["reaped_child_cpu_ms"]
                        for item in ok
                    ]
                )
                if ok
                else None,
                "live_tree_cpu_ms_p50": statistics.median([item["live_tree_cpu_ms"] for item in ok]) if ok else None,
                "reaped_child_cpu_ms_p50": statistics.median([item["reaped_child_cpu_ms"] for item in ok])
                if ok
                else None,
                "child_maxrss_mb_max": max((item["child_maxrss_mb"] for item in ok), default=None),
                "mean_requests": round(statistics.fmean(item["requests"] for item in items), 1) if items else 0,
                "mean_response_bytes": round(statistics.fmean(item["response_bytes"] for item in items), 1)
                if items
                else 0,
                "errors": sorted({item["detail"] for item in items if item["detail"]}),
            }
        )
    return groups


def _arm_environment(
    arm_name: str,
    arm: object,
    args: argparse.Namespace,
    firecrawl_server: FirecrawlServer | None,
) -> dict:
    entry: dict = {
        "loaded": True,
        "version": getattr(firecrawl_server, "version", "") if firecrawl_server else "",
    }
    if arm_name in OB_MODES:
        entry.update(
            {
                "worker_backend": "native" if getattr(args, "ob_native_bin", None) else "python",
                "version": _command_version(getattr(args, "ob_native_bin", None), "--version"),
                "native_binary": getattr(args, "ob_native_bin", None),
                "native_binary_sha256": _file_sha256(getattr(args, "ob_native_bin", None)),
                "native_browser_path": getattr(args, "ob_native_browser", None),
                "native_browser_version": _chrome_version(getattr(args, "ob_native_browser", None)),
            }
        )
    elif arm_name == "lightpanda":
        binary = getattr(arm, "binary", "") or args.lightpanda_bin
        entry.update(
            {
                "version": _lightpanda_version(binary),
                "binary": binary,
                "binary_sha256": _file_sha256(binary),
            }
        )
    elif arm_name in {"playwright-mcp", "playwright-cli"}:
        wrapped = getattr(arm, "arm", None)
        binary = getattr(wrapped, "binary", "")
        provenance = _playwright_provenance()
        entry.update(
            {
                "version": provenance.get("mcp" if arm_name == "playwright-mcp" else "cli", ""),
                "playwright": provenance.get("playwright", ""),
                "binary": str(binary),
                "binary_sha256": _file_sha256(str(binary)) if binary else "",
            }
        )
    return entry


def _firecrawl_server(args: argparse.Namespace) -> FirecrawlServer:
    if args.firecrawl_url:
        return FirecrawlServer(url=args.firecrawl_url, chrome_path=args.chrome)
    binary = _resolve_firecrawl_binary(args.firecrawl_bin)
    if not binary:
        raise SystemExit(
            "Firecrawl arms need firecrawl-local. Pass --firecrawl-bin, "
            "set FIRECRAWL_LOCAL_BIN, or attach with --firecrawl-url."
        )
    return FirecrawlServer(binary=binary, chrome_path=args.chrome)


def _sample_record(arm_name: str, task_name: str, sample: int, result, resources: dict) -> dict:
    return {
        "task": task_name,
        "arm": arm_name,
        "sample": sample,
        "ok": result.ok,
        "latency_ms": round(result.latency_ms, 3),
        "output_bytes": result.output_bytes,
        "requests": result.requests,
        "response_bytes": result.response_bytes,
        "engine": result.engine,
        "detail": result.detail,
        **resources,
    }


def _print_sample(arm_name: str, task_name: str, sample: int, result, resources: dict) -> None:
    service_rss = (
        resources["service_tree_rss_mb"]
        if resources["service_tree_rss_mb"] is not None
        else resources["child_maxrss_mb"]
    )
    service_cpu = (
        resources["service_tree_cpu_ms"]
        if resources["service_tree_cpu_ms"] is not None
        else resources["reaped_child_cpu_ms"]
    )
    print(
        f"{arm_name:<24} {task_name:<15} sample {sample} "
        f"{'ok' if result.ok else 'fail'} "
        f"rss={resources['peak_rss_mb']:.1f}MB "
        f"service_rss={service_rss:.1f}MB "
        f"cpu={resources['live_tree_cpu_ms']:.0f}ms "
        f"service_cpu={service_cpu:.0f}ms "
        f"latency={result.latency_ms:.0f}ms",
        flush=True,
    )
    if result.detail:
        print(f"    error: {result.detail[:200]}", flush=True)


async def _run(args: argparse.Namespace) -> int:
    os.environ.setdefault("ANONYMIZED_TELEMETRY", "false")
    server = FixtureServer()
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    base = server.base_url
    records: list[dict] = []
    environments: dict[str, dict] = {}
    cleanup_errors: list[str] = []
    load_average_start = list(os.getloadavg()) if hasattr(os, "getloadavg") else None
    shared_firecrawl: FirecrawlServer | None = None
    try:
        if args.interleave:
            if any(name.startswith("firecrawl") for name in args.arms):
                shared_firecrawl = _firecrawl_server(args)
                shared_firecrawl.start()
                print(f"firecrawl-local {shared_firecrawl.version} at {shared_firecrawl.url}", flush=True)
            live_arms: list[tuple[str, object]] = []
            for arm_name in args.arms:
                try:
                    arm = _build_arm(arm_name, args, shared_firecrawl)
                    environments[arm_name] = _arm_environment(arm_name, arm, args, shared_firecrawl)
                    await arm.start()
                    live_arms.append((arm_name, arm))
                except FileNotFoundError as error:
                    environments[arm_name] = {"loaded": False, "error": str(error)}
                    print(f"{arm_name} unavailable: {error}", flush=True)
            try:
                for task_name in args.tasks:
                    method = TASKS[task_name]
                    for _, arm in live_arms:
                        await _prepare(arm, task_name)
                    for warmup_index in range(args.warmups):
                        order = live_arms if warmup_index % 2 == 0 else list(reversed(live_arms))
                        for _, arm in order:
                            await _measure(arm, task_name, method, base, server.state)
                    for sample in range(args.samples):
                        order = live_arms if sample % 2 == 0 else list(reversed(live_arms))
                        for arm_name, arm in order:
                            root_provider = getattr(arm, "resource_root_pids", None)
                            roots = root_provider() if callable(root_provider) else []
                            sampler = ResourceSampler(roots=list(roots))
                            sampler.start()
                            result = await _measure(arm, task_name, method, base, server.state)
                            resources = sampler.stop()
                            records.append(_sample_record(arm_name, task_name, sample, result, resources))
                            _print_sample(arm_name, task_name, sample, result, resources)
            finally:
                for arm_name, arm in live_arms:
                    try:
                        await arm.stop()
                    except Exception as error:
                        cleanup_errors.append(f"{arm_name}: {type(error).__name__}: {error}")
                    skipped = getattr(arm, "stdout_skipped", None)
                    if skipped is not None:
                        environments[arm_name]["worker_skipped_stdout_lines"] = skipped
        else:
            for arm_name in args.arms:
                firecrawl_server: FirecrawlServer | None = None
                try:
                    if arm_name.startswith("firecrawl"):
                        firecrawl_server = _firecrawl_server(args)
                        firecrawl_server.start()
                        print(f"firecrawl-local {firecrawl_server.version} at {firecrawl_server.url}", flush=True)
                    arm = _build_arm(arm_name, args, firecrawl_server)
                    environments[arm_name] = _arm_environment(arm_name, arm, args, firecrawl_server)
                    await arm.start()
                    try:
                        for task_name in args.tasks:
                            method = TASKS[task_name]
                            await _prepare(arm, task_name)
                            for _ in range(args.warmups):
                                await _measure(arm, task_name, method, base, server.state)
                            for sample in range(args.samples):
                                root_provider = getattr(arm, "resource_root_pids", None)
                                roots = root_provider() if callable(root_provider) else []
                                sampler = ResourceSampler(roots=list(roots))
                                sampler.start()
                                result = await _measure(arm, task_name, method, base, server.state)
                                resources = sampler.stop()
                                records.append(_sample_record(arm_name, task_name, sample, result, resources))
                                _print_sample(arm_name, task_name, sample, result, resources)
                    finally:
                        try:
                            await arm.stop()
                        except Exception as error:
                            cleanup_errors.append(f"{arm_name}: {type(error).__name__}: {error}")
                        skipped = getattr(arm, "stdout_skipped", None)
                        if skipped is not None:
                            environments[arm_name]["worker_skipped_stdout_lines"] = skipped
                except FileNotFoundError as error:
                    environments[arm_name] = {"loaded": False, "error": str(error)}
                    print(f"{arm_name} unavailable: {error}", flush=True)
                finally:
                    if firecrawl_server is not None:
                        firecrawl_server.stop()
    finally:
        if shared_firecrawl is not None:
            shared_firecrawl.stop()
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)

    groups = _group(records)
    load_average_end = list(os.getloadavg()) if hasattr(os, "getloadavg") else None
    output = {
        "samples": args.samples,
        "warmups": args.warmups,
        "tasks": args.tasks,
        "arms": args.arms,
        "sample_order": "alternating" if args.interleave else "grouped",
        "environment": {
            "platform": platform.platform(),
            "machine": platform.machine(),
            "python": sys.version.split()[0],
            "chrome_path": args.chrome or "",
            "chrome_version": _chrome_version(args.chrome),
            "openbrowser_native_binary": getattr(args, "ob_native_bin", None),
            "openbrowser_native_version": _command_version(getattr(args, "ob_native_bin", None), "--version"),
            "openbrowser_native_binary_sha256": _file_sha256(getattr(args, "ob_native_bin", None)),
            "openbrowser_native_browser_path": getattr(args, "ob_native_browser", None),
            "openbrowser_native_browser_version": _chrome_version(getattr(args, "ob_native_browser", None)),
            "lightpanda_binary": args.lightpanda_bin or os.environ.get("LIGHTPANDA_BIN"),
            "lightpanda_version": _lightpanda_version(args.lightpanda_bin or os.environ.get("LIGHTPANDA_BIN")),
            "lightpanda_binary_sha256": _file_sha256(args.lightpanda_bin or os.environ.get("LIGHTPANDA_BIN")),
            "playwright": _playwright_provenance(),
            "source_commit": os.environ.get("OPENBROWSER_SOURCE_COMMIT", "") or _source_commit(),
            "load_average": load_average_end,
            "load_average_start": load_average_start,
            "load_average_end": load_average_end,
            "arms": environments,
            "method": METHOD_IN_PROCESS if args.ob_in_process else METHOD_EXTERNAL,
            "ob_surface": "in-process" if args.ob_in_process else "worker-process",
            "worker_protocol": None if args.ob_in_process else WORKER_PROTOCOL_VERSION,
            "cleanup_completed": not cleanup_errors,
            "cleanup_errors": cleanup_errors,
            "sampler_interval_ms": 50,
            "scope": (
                "arm process tree only; sampler, fixture, controller, and oracle excluded"
                if not args.ob_in_process
                else "controller process tree, including every live descendant and reaped child CPU"
            ),
            "note": "Resource lane. The sampler adds overhead; use scrape_compare for clean latency.",
        },
        "groups": groups,
        "records": records,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(output, indent=2) + "\n")
    if args.raw_jsonl is not None:
        args.raw_jsonl.parent.mkdir(parents=True, exist_ok=True)
        with args.raw_jsonl.open("w", encoding="utf-8") as handle:
            for record in records:
                handle.write(json.dumps(record) + "\n")
    print(
        f"{'task':<16} {'arm':<24} {'ok':>5} {'rss max':>9} {'primary':>9} {'cpu p50':>8} {'primary':>8} {'lat p50':>8}"
    )
    for group in groups:
        print(
            f"{group['task']:<16} {group['arm']:<24} "
            f"{group['successes']}/{group['runs']:<3} "
            f"{group['peak_rss_mb_max'] or 0:9.1f} {group['primary_rss_mb_p50'] or 0:9.1f} "
            f"{group['live_tree_cpu_ms_p50'] or 0:8.0f} {group['primary_cpu_ms_p50'] or 0:8.0f} "
            f"{group['latency'].get('p50_ms') or 0:8.0f}"
        )
        for error in group["errors"]:
            print(f"    error: {error[:160]}")
    print(f"Wrote {args.output}")
    # Some arms are expected to fail JavaScript tasks. Correctness is recorded
    # per group; the benchmark command itself completes after writing evidence.
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--arms", nargs="+", default=list(DEFAULT_ARMS))
    parser.add_argument("--tasks", nargs="+", default=sorted(TASKS))
    parser.add_argument("--samples", type=int, default=3)
    parser.add_argument("--warmups", type=int, default=1)
    parser.add_argument(
        "--interleave",
        action="store_true",
        help="Alternate arm order for each measured sample instead of arm blocks.",
    )
    parser.add_argument("--chrome", default=None)
    parser.add_argument(
        "--ob-native-bin",
        default=os.environ.get("OPENBROWSER_NATIVE_BIN"),
        help="Ship-built native openbrowser-ai binary used by the external worker.",
    )
    parser.add_argument(
        "--ob-native-browser",
        default=os.environ.get("OPENBROWSER_NATIVE_BROWSER"),
        help="Headless shell or Chromium executable used by the native OpenBrowser worker.",
    )
    parser.add_argument("--firecrawl-bin", default=None)
    parser.add_argument("--firecrawl-url", default=None)
    parser.add_argument("--lightpanda-bin", default=None)
    parser.add_argument("--blood-browser-bin", default=None)
    parser.add_argument("--bareweb-bin", default=None)
    parser.add_argument(
        "--ob-in-process",
        action="store_true",
        help="Reproduce method v3 (in-process OpenBrowser arms; CPU includes the sampler).",
    )
    parser.add_argument("--output", type=Path, default=Path("benchmarks/scraping/results-resources.json"))
    parser.add_argument("--raw-jsonl", type=Path, default=None)
    args = parser.parse_args()
    return asyncio.run(_run(args))


if __name__ == "__main__":
    sys.exit(main())
