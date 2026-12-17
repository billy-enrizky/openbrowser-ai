"""Process-tree RSS sampling shared by the head-to-head runners."""

from __future__ import annotations

import threading
import time
from dataclasses import dataclass, field

import psutil


def tree_rss(pid: int) -> tuple[float, int]:
    """Return total RSS in MiB and the live process count for one tree."""
    try:
        root = psutil.Process(pid)
        processes = [root, *root.children(recursive=True)]
    except psutil.Error:
        return 0.0, 0
    total = 0
    live = 0
    for process in processes:
        try:
            total += process.memory_info().rss
            live += 1
        except psutil.Error:
            continue
    return total / (1024 * 1024), live


@dataclass
class TreeSampler:
    pid: int
    interval: float = 0.1
    baseline_mb: float = 0.0
    peak_mb: float = 0.0
    samples: int = 0
    peak_processes: int = 0
    _stop: threading.Event = field(default_factory=threading.Event)
    _thread: threading.Thread | None = None

    def start(self) -> None:
        self.baseline_mb, _ = tree_rss(self.pid)
        self.peak_mb = self.baseline_mb
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def _run(self) -> None:
        while not self._stop.is_set():
            rss, count = tree_rss(self.pid)
            if rss:
                self.samples += 1
                if rss > self.peak_mb:
                    self.peak_mb = rss
                    self.peak_processes = count
            self._stop.wait(self.interval)

    def stop(self) -> dict:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=2)
        return {
            "baseline_mb": round(self.baseline_mb, 1),
            "peak_mb": round(self.peak_mb, 1),
            "delta_mb": round(max(0.0, self.peak_mb - self.baseline_mb), 1),
            "samples": self.samples,
            "peak_processes": self.peak_processes,
        }


def find_pid(marker: str) -> int | None:
    for process in psutil.process_iter(["pid", "cmdline"]):
        try:
            cmdline = " ".join(process.info.get("cmdline") or [])
        except psutil.Error:
            continue
        if marker in cmdline:
            return int(process.info["pid"])
    return None


def read_pid_file(path) -> int | None:
    try:
        return int(path.read_text().strip())
    except (OSError, ValueError):
        return None


class MarkerSampler:
    """Sample total RSS of processes whose command line contains a marker."""

    def __init__(self, marker: str, interval: float = 0.1) -> None:
        self.marker = marker
        self.interval = interval
        self.baseline_mb = 0.0
        self.peak_mb = 0.0
        self.samples = 0
        self.peak_processes = 0
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

    def _rss(self) -> tuple[float, int]:
        total = 0
        count = 0
        for process in psutil.process_iter(["pid", "cmdline"]):
            try:
                cmdline = " ".join(process.info.get("cmdline") or [])
                if self.marker not in cmdline:
                    continue
                total += process.memory_info().rss
                count += 1
            except psutil.Error:
                continue
        return total / (1024 * 1024), count

    def start(self) -> None:
        self.baseline_mb, _ = self._rss()
        self.peak_mb = self.baseline_mb
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def _run(self) -> None:
        while not self._stop.is_set():
            rss, count = self._rss()
            if rss:
                self.samples += 1
                if rss > self.peak_mb:
                    self.peak_mb = rss
                    self.peak_processes = count
            self._stop.wait(self.interval)

    def stop(self) -> dict:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=2)
        return {
            "baseline_mb": round(self.baseline_mb, 1),
            "peak_mb": round(self.peak_mb, 1),
            "delta_mb": round(max(0.0, self.peak_mb - self.baseline_mb), 1),
            "samples": self.samples,
            "peak_processes": self.peak_processes,
        }
