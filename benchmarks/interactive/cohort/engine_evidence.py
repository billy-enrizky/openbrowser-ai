"""Independent pure checks for actual matched-engine and timing evidence."""

from __future__ import annotations

import math
import re

MEASUREMENT_METHOD = "native-task-external-validation-v1"
ENGINE_KEYS = ("lane", "revision", "version", "launcher_sha256", "engine_image_sha256")


def _sha(value):
    return isinstance(value, str) and re.fullmatch("[0-9a-f]{64}", value) is not None


def _finite(value, *, positive=False):
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return False
    try:
        return math.isfinite(float(value)) and (value > 0 if positive else value >= 0)
    except (OverflowError, ValueError):
        return False


def _stat_valid(value):
    keys = {"device", "inode", "size", "mtime_ns", "ctime_ns"}
    return (
        isinstance(value, dict)
        and set(value) == keys
        and all(type(value[key]) is int and value[key] >= 0 for key in keys)
        and value["size"] > 0
    )


def pin_valid(pin):
    keys = {
        "schema",
        "lane",
        "revision",
        "version",
        "platform",
        "machine",
        "launcher_sha256",
        "engine_image_sha256",
        "launcher_stat",
        "engine_image_stat",
        "launcher_kind",
        "engine_image_kind",
    }
    if (
        not isinstance(pin, dict)
        or set(pin) != keys
        or pin.get("schema") != "openbrowser-engine-pin-v2"
        or pin.get("lane") not in ("matched-shell-1255", "matched-full-1255")
        or pin.get("revision") != "1255"
        or pin.get("version") != "159.0.8154.6"
    ):
        return False
    if (
        pin.get("platform") not in ("darwin", "linux")
        or pin.get("machine") not in ("arm64", "aarch64", "x86_64", "amd64")
        or not all(_sha(pin.get(key)) for key in ("launcher_sha256", "engine_image_sha256"))
        or not all(_stat_valid(pin.get(key)) for key in ("launcher_stat", "engine_image_stat"))
    ):
        return False
    shell = pin["lane"] == "matched-shell-1255"
    if shell:
        return (
            pin["launcher_kind"] == pin["engine_image_kind"] == "headless-shell"
            and pin["launcher_sha256"] == pin["engine_image_sha256"]
            and pin["launcher_stat"] == pin["engine_image_stat"]
        )
    if pin["launcher_kind"] != "chrome-for-testing" or pin["engine_image_kind"] != (
        "framework" if pin["platform"] == "darwin" else "binary"
    ):
        return False
    return pin["platform"] == "darwin" or (
        pin["launcher_sha256"] == pin["engine_image_sha256"] and pin["launcher_stat"] == pin["engine_image_stat"]
    )


def observation_valid(proof, pin):
    if not isinstance(proof, dict) or not pin_valid(pin):
        return False
    expected_exe = (
        "chrome-headless-shell"
        if pin.get("launcher_kind") == "headless-shell"
        else ("Google Chrome for Testing" if pin.get("platform") == "darwin" else "chrome")
    )
    return (
        proof.get("schema") == "openbrowser-session-observation-v1"
        and proof.get("status") == "valid"
        and proof.get("eligible") is True
        and proof.get("keychain_verified") is True
        and all(proof.get(key) == pin[key] for key in ENGINE_KEYS)
        and type(proof.get("pid")) is int
        and proof["pid"] > 0
        and _finite(proof.get("created_at"), positive=True)
        and _sha(proof.get("profile_digest"))
        and proof.get("executable_basename") == expected_exe
    )


def _identity(proof):
    return tuple(proof.get(key) for key in ("pid", "created_at", "profile_digest", "executable_basename"))


def engine_row_valid(row, pin, *, warm):
    if not isinstance(row, dict) or not pin_valid(pin):
        return False
    engine = row.get("engine")
    if (
        not isinstance(engine, dict)
        or engine.get("required") is not True
        or engine.get("verified") is not True
        or engine.get("pin") != pin
    ):
        return False
    after = engine.get("after")
    if not isinstance(after, dict) or not observation_valid(after, pin) or row.get("browser_version") != pin["version"]:
        return False
    launches = engine.get("launches")
    if not isinstance(launches, list) or any(not observation_valid(item, pin) for item in launches):
        return False
    if warm:
        stages = (engine.get("before"), engine.get("warmup"))
        return not launches and all(
            observation_valid(item, pin) and _identity(item) == _identity(after) for item in stages
        )
    if engine.get("before") is not None or engine.get("warmup") is not None:
        return False
    if row.get("task") == "auth":
        return (
            len(launches) == 1
            and launches[0]["profile_digest"] == after["profile_digest"]
            and (launches[0]["pid"], launches[0]["created_at"])
            != (
                after["pid"],
                after["created_at"],
            )
        )
    return launches == []


def timing_row_valid(row, *, warm):
    if not isinstance(row, dict) or row.get("measurement_method") != MEASUREMENT_METHOD:
        return False
    value = row.get("measurement")
    if not isinstance(value, dict) or set(value) != set(("wall_ns", "validation_ns", "task_ns", "validation_calls")):
        return False
    if any(type(value.get(key)) is not int or value[key] < 0 for key in value):
        return False
    if value["task_ns"] <= 0 or value["wall_ns"] != value["task_ns"] + value["validation_ns"]:
        return False
    if value["validation_calls"] == 0 and value["validation_ns"] != 0:
        return False
    if not _finite(row.get("latency_ms")) or row["latency_ms"] != value["task_ns"] / 1_000_000:
        return False
    return warm or (type(row.get("adapter_setup_ns")) is int and row["adapter_setup_ns"] >= 0)
