"""Build the sub-60-second Odysseys2 montage from recorded captures.

The manifest maps all 100 task IDs to a video, a frame directory, or an explicit
title card. Title cards are always labeled ``NO AGENT CAPTURE`` and are never
presented as agent-run footage. An optional ``input_demo`` entry is always
labeled ``INPUT DEMO - NOT AGENT-RUN FOOTAGE``.

Frame allocation is exact: the montage uses an even frame budget of 1798 frames
at 30 fps (59.933 s), allocates every frame in two-frame units, and pads short
or odd frame sequences by repeating the final frame. This keeps all 100 cuts and
the final H.264 encode on an even, deterministic timeline.

Usage:
    python build_montage.py --manifest /tmp/odysseys2-manifest.json \
        --out /tmp/odysseys2.mp4 --poster /tmp/odysseys2-poster.jpg
"""

from __future__ import annotations

import argparse
import json
import logging
import re
import subprocess
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
logger = logging.getLogger("odysseys2.montage")

FPS = 30
WIDTH = 1280
HEIGHT = 720
MAX_SECONDS = 60
MAX_FRAMES = 1798  # 59.933 s at 30 fps; even so two-frame units fill it exactly.
REQUIRED_TASKS = 100
VIDEO_SUFFIXES = {".mp4", ".mov", ".webm", ".mkv", ".m4v"}
IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".webp"}
META_KEYS = {"tasks", "input_demo", "title", "music", "task_ids", "metadata"}
FONT_CANDIDATES = (
    "/System/Library/Fonts/Supplemental/Arial.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf",
)


@dataclass(frozen=True)
class Manifest:
    tasks: dict[str, Any]
    input_demo: Any = None
    title: str = "OpenBrowser Odysseys2"
    music: str | None = None
    task_ids: list[str] | None = None


@dataclass(frozen=True)
class Segment:
    key: str
    task_id: str | None
    kind: str  # video, frames, title
    role: str  # task, demo
    source: Path | None
    title: str
    score: Any
    label: str
    frames: int


def pad_to_even(value: int) -> int:
    """Round an odd frame count up to the next even count."""
    if value < 0:
        raise ValueError("frame count cannot be negative")
    return value if value % 2 == 0 else value + 1


def pad_frame_sequence(frames: Sequence[Path], target_count: int) -> list[Path]:
    """Return exactly ``target_count`` frames, padding with the final frame.

    Odd targets are rounded up first. This is the odd-frame padding rule used
    for source sequences so every segment has an even, non-zero frame count.
    """
    target = pad_to_even(target_count)
    if target == 0:
        return []
    if not frames:
        raise ValueError("cannot pad an empty frame sequence")
    if len(frames) >= target:
        return list(frames[:target])
    return [*frames, *([frames[-1]] * (target - len(frames)))]


def allocate_frame_budget(
    weights: Sequence[int],
    budget: int = MAX_FRAMES,
    *,
    minimum: int = 2,
) -> list[int]:
    """Allocate an even frame budget exactly with a per-segment frame floor.

    Allocation uses the largest-remainder method in two-frame units. The result
    sums to ``budget`` exactly, every value is even and at least ``minimum``, and
    the distribution is deterministic for a given weight sequence.
    """
    if budget < 0 or budget % 2:
        raise ValueError("frame budget must be a non-negative even integer")
    if minimum < 2 or minimum % 2:
        raise ValueError("minimum must be a positive even integer")
    if not weights:
        return []
    if any(weight < 1 for weight in weights):
        raise ValueError("weights must be positive integers")
    units = budget // 2
    base_units = minimum // 2
    count = len(weights)
    if units < count * base_units:
        raise ValueError(f"budget {budget} cannot give {count} segments {minimum} frames each")
    remaining = units - count * base_units
    total_weight = sum(weights)
    quotas = [remaining * weight / total_weight for weight in weights]
    additions = [int(quota) for quota in quotas]
    leftover = remaining - sum(additions)
    order = sorted(range(count), key=lambda index: (-(quotas[index] - additions[index]), index))
    for index in order[:leftover]:
        additions[index] += 1
    return [minimum + 2 * addition for addition in additions]


def _resolve_media_value(value: Any, manifest_path: Path) -> Any:
    if not isinstance(value, str) or not value.strip():
        return value
    candidate = Path(value).expanduser()
    if candidate.is_absolute():
        return str(candidate)
    for base in (Path.cwd(), manifest_path.parent):
        resolved = (base / candidate).resolve()
        if resolved.exists():
            return str(resolved)
    return str((manifest_path.parent / candidate).resolve())


def _resolve_entry_media(entry: Any, manifest_path: Path) -> Any:
    if not isinstance(entry, dict):
        return entry
    resolved = dict(entry)
    for key in ("video", "frames", "frame_dir", "path"):
        if key in resolved:
            resolved[key] = _resolve_media_value(resolved[key], manifest_path)
    return resolved


def _validate_claim_metadata(task_id: str, entry: Any) -> None:
    """Reject stale or hand-edited manifests that overstate score evidence."""
    if not isinstance(entry, dict):
        return
    score = entry.get("score")
    verified = entry.get("verified_perfect") is True
    claim_status = entry.get("claim_status")
    label = str(entry.get("label") or "")
    if score is not None and not (verified and claim_status == "verified_perfect" and score == 100):
        raise ValueError(f"{task_id}: score display requires verified-perfect evidence")
    if "VERIFIED PERFECT" in label and not (verified and claim_status == "verified_perfect"):
        raise ValueError(f"{task_id}: verified-perfect label lacks matching provenance")


def load_manifest(path: Path) -> Manifest:
    """Load either a top-level task mapping or a ``{"tasks": ...}`` document."""
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError("manifest must be a JSON object")
    if isinstance(payload.get("tasks"), dict):
        tasks = {task_id: _resolve_entry_media(entry, path) for task_id, entry in payload["tasks"].items()}
    else:
        tasks = {key: _resolve_entry_media(value, path) for key, value in payload.items() if key not in META_KEYS}
    for task_id, entry in tasks.items():
        _validate_claim_metadata(task_id, entry)
    if isinstance(payload.get("input_demo"), dict):
        payload["input_demo"] = _resolve_entry_media(payload["input_demo"], path)
    task_ids = payload.get("task_ids")
    if task_ids is not None and (
        not isinstance(task_ids, list) or not all(isinstance(value, str) for value in task_ids)
    ):
        raise ValueError("task_ids must be a list of strings")
    return Manifest(
        tasks=tasks,
        input_demo=payload.get("input_demo"),
        title=str(payload.get("title") or "OpenBrowser Odysseys2"),
        music=payload.get("music"),
        task_ids=task_ids,
    )


def _source_kind(raw: dict[str, Any]) -> str | None:
    if raw.get("video"):
        return "video"
    if raw.get("frames") or raw.get("frame_dir") or raw.get("path"):
        return "frames"
    return None


def normalize_task_entry(task_id: str, raw: Any) -> dict[str, Any]:
    """Normalize one manifest entry into a segment specification."""
    if isinstance(raw, str):
        raw = {"video": raw} if Path(raw).suffix.lower() in VIDEO_SUFFIXES else {"frames": raw}
    elif raw is None:
        raw = {}
    elif not isinstance(raw, dict):
        raise TypeError(f"{task_id}: manifest entry must be an object, string, or null")
    title = str(raw.get("title") or "")
    score = raw.get("score")
    if score is not None and not (
        raw.get("verified_perfect") is True and raw.get("claim_status") == "verified_perfect" and score == 100
    ):
        score = None
    custom_label = raw.get("label")
    source_kind = _source_kind(raw)
    if raw.get("title_card") or raw.get("kind") == "title" or source_kind is None:
        label = f"TITLE CARD - NO AGENT CAPTURE - {task_id}"
        if custom_label and not custom_label.startswith("TITLE CARD - NO AGENT CAPTURE -"):
            label += f" - {custom_label}"
        elif custom_label:
            label = custom_label
        return {
            "kind": "title",
            "role": "task",
            "source": None,
            "title": title,
            "score": score,
            "label": label,
        }
    source_value = raw.get("video") or raw.get("frames") or raw.get("frame_dir") or raw.get("path")
    label = f"AGENT RUN - {task_id}"
    if custom_label:
        label += f" - {custom_label}"
    return {
        "kind": source_kind,
        "role": "task",
        "source": Path(source_value),
        "title": title,
        "score": score,
        "label": label,
    }


def normalize_demo(raw: Any) -> dict[str, Any]:
    """Normalize the input-demo entry and force an explicit non-agent label."""
    if isinstance(raw, str):
        raw = {"video": raw} if Path(raw).suffix.lower() in VIDEO_SUFFIXES else {"frames": raw}
    elif not isinstance(raw, dict):
        raise TypeError("input_demo must be an object or string")
    source_kind = _source_kind(raw)
    if source_kind is None:
        raise ValueError("input_demo requires a video or frame directory")
    source_value = raw.get("video") or raw.get("frames") or raw.get("frame_dir") or raw.get("path")
    custom = raw.get("label")
    label = "INPUT DEMO - NOT AGENT-RUN FOOTAGE"
    if custom:
        label += f" - {custom}"
    return {
        "kind": source_kind,
        "role": "demo",
        "source": Path(source_value),
        "title": str(raw.get("title") or "Input overlay demonstration"),
        "score": None,
        "label": label,
    }


def resolve_expected_ids(
    manifest: Manifest,
    *,
    benchmark_root: Path | None = None,
    required_count: int = REQUIRED_TASKS,
) -> list[str]:
    """Resolve and validate the complete ordered task-ID set."""
    if manifest.task_ids is not None:
        expected = list(manifest.task_ids)
    elif benchmark_root is not None:
        payload = json.loads((benchmark_root / "odysseys2-tasks.json").read_text(encoding="utf-8"))
        expected = [task["id"] for task in payload["tasks"]]
    else:
        expected = sorted(manifest.tasks)
    if len(expected) != required_count:
        raise ValueError(f"manifest must cover exactly {required_count} task IDs, got {len(expected)}")
    if len(set(expected)) != len(expected):
        raise ValueError("task IDs must be unique")
    missing = [task_id for task_id in expected if task_id not in manifest.tasks]
    extra = [task_id for task_id in manifest.tasks if task_id not in set(expected)]
    if missing or extra:
        raise ValueError(f"manifest task mismatch: missing={missing[:5]} extra={extra[:5]}")
    return expected


def plan_segments(
    manifest: Manifest,
    expected_ids: Sequence[str],
    *,
    budget: int = MAX_FRAMES,
) -> list[Segment]:
    """Plan one segment per task plus the optional input demo."""
    specs = [normalize_task_entry(task_id, manifest.tasks[task_id]) for task_id in expected_ids]
    demo = normalize_demo(manifest.input_demo) if manifest.input_demo is not None else None
    weights = [2 if spec["kind"] == "title" else 1 for spec in specs]
    if demo is not None:
        weights.append(8)
    allocations = allocate_frame_budget(weights, budget, minimum=16)
    segments = [
        Segment(
            key=f"task-{task_id}",
            task_id=task_id,
            kind=spec["kind"],
            role=spec["role"],
            source=spec["source"],
            title=spec["title"],
            score=spec["score"],
            label=spec["label"],
            frames=frames,
        )
        for task_id, spec, frames in zip(expected_ids, specs, allocations[: len(specs)], strict=True)
    ]
    if demo is not None:
        segments.append(
            Segment(
                key="input-demo",
                task_id=None,
                kind=demo["kind"],
                role="demo",
                source=demo["source"],
                title=demo["title"],
                score=None,
                label=demo["label"],
                frames=allocations[-1],
            )
        )
    return segments


def build_scale_filter(fps: int = FPS) -> str:
    return (
        f"scale={WIDTH}:{HEIGHT}:force_original_aspect_ratio=decrease,"
        f"pad={WIDTH}:{HEIGHT}:(ow-iw)/2:(oh-ih)/2,setsar=1,fps={fps}"
    )


def find_font() -> str | None:
    for candidate in FONT_CANDIDATES:
        if Path(candidate).is_file():
            return candidate
    return None


def shorten(text: str, limit: int = 78) -> str:
    compact = " ".join(str(text).split())
    return compact if len(compact) <= limit else compact[: limit - 1].rstrip() + "\u2026"


def segment_text_lines(segment: Segment) -> list[str]:
    """Return the exact labels burned into a segment, for tests and rendering."""
    if segment.kind == "title":
        lines = [
            segment.label,
            segment.task_id or "",
            segment.title or "No capture recorded",
        ]
        if segment.score is not None:
            lines.append(f"Score: {segment.score} (post-production label)")
        lines.append("Not agent-run footage")
        return lines
    lines = [segment.label]
    if segment.title:
        lines.append(segment.title)
    if segment.score is not None:
        lines.append(f"Score: {segment.score} (post-production label)")
    return lines


def _font(font_path: str | None, size: int):
    from PIL import ImageFont

    if font_path:
        try:
            return ImageFont.truetype(font_path, size=size)
        except OSError:
            pass
    return ImageFont.load_default()


def _wrap_lines(draw, text: str, font, max_width: int, max_lines: int = 3) -> list[str]:
    words = str(text).split()
    if not words:
        return [""]
    lines = [words[0]]
    for word in words[1:]:
        candidate = f"{lines[-1]} {word}"
        if draw.textlength(candidate, font=font) <= max_width:
            lines[-1] = candidate
        else:
            lines.append(word)
    if len(lines) > max_lines:
        kept = lines[:max_lines]
        kept[-1] = shorten(" ".join(lines[max_lines - 1 :]), 70)
        lines = kept
    return lines


def render_title_card_png(
    segment: Segment,
    path: Path,
    *,
    font_path: str | None = None,
) -> Path:
    """Render an explicitly labeled no-capture title card."""
    from PIL import Image, ImageDraw

    image = Image.new("RGB", (WIDTH, HEIGHT), (16, 20, 24))
    draw = ImageDraw.Draw(image)
    yellow = (255, 209, 102)
    white = (245, 245, 245)
    muted = (196, 203, 212)
    draw.rectangle((0, 0, WIDTH, 10), fill=yellow)
    y = 56
    header_font = _font(font_path, 26)
    for line in _wrap_lines(draw, segment.label, header_font, WIDTH - 120, 2):
        draw.text((60, y), line, font=header_font, fill=yellow)
        y += 36
    draw.text((60, 220), segment.task_id or "", font=_font(font_path, 64), fill=white)
    y = 320
    title_font = _font(font_path, 32)
    for line in _wrap_lines(draw, segment.title or "No capture recorded", title_font, WIDTH - 120, 2):
        draw.text((60, y), line, font=title_font, fill=white)
        y += 44
    if segment.score is not None:
        draw.text(
            (60, y + 10),
            f"Score: {segment.score} (post-production label)",
            font=_font(font_path, 28),
            fill=muted,
        )
    draw.text(
        (60, HEIGHT - 90),
        "Not agent-run footage",
        font=_font(font_path, 28),
        fill=yellow,
    )
    image.save(path)
    return path


def render_capture_overlay_png(
    segment: Segment,
    path: Path,
    *,
    font_path: str | None = None,
) -> Path:
    """Render the task/label/score overlay burned into a capture segment."""
    from PIL import Image, ImageDraw

    image = Image.new("RGBA", (WIDTH, HEIGHT), (0, 0, 0, 0))
    draw = ImageDraw.Draw(image)
    yellow = (255, 209, 102, 255)
    white = (245, 245, 245, 255)
    entries: list[tuple[str, Any, tuple[int, int, int, int], int]] = []
    y = 24
    for text, size, color in (
        (segment.label, 24, yellow),
        (segment.title, 22, white),
        (
            f"Score: {segment.score} (post-production label)" if segment.score is not None else "",
            22,
            white,
        ),
    ):
        if not text:
            continue
        font = _font(font_path, size)
        for line in _wrap_lines(draw, text, font, WIDTH - 100, 2):
            entries.append((line, font, color, y))
            y += size + 12
    if entries:
        text_width = max(draw.textlength(line, font=font) for line, font, _color, _y in entries)
        draw.rounded_rectangle(
            (12, 12, min(WIDTH - 12, int(text_width) + 48), y + 8),
            radius=10,
            fill=(0, 0, 0, 178),
        )
        for line, font, color, text_y in entries:
            draw.text((24, text_y), line, font=font, fill=color)
    image.save(path)
    return path


def natural_key(name: str) -> list[Any]:
    return [int(part) if part.isdigit() else part.lower() for part in re.split(r"(\d+)", name)]


def sample_frame_sequence(frames: Sequence[Path], target_count: int) -> list[Path]:
    """Sample the full source sequence uniformly, including its final frame."""
    target = pad_to_even(target_count)
    if target == 0:
        return []
    if not frames:
        raise ValueError("cannot sample an empty frame sequence")
    if len(frames) == 1:
        return [frames[0]] * target
    return [frames[round(index * (len(frames) - 1) / (target - 1))] for index in range(target)]


def write_image_concat(frames_dir: Path, list_path: Path, fps: int = FPS) -> Path:
    images = sorted(
        (path for path in frames_dir.iterdir() if path.suffix.lower() in IMAGE_SUFFIXES),
        key=lambda path: natural_key(path.name),
    )
    if not images:
        raise ValueError(f"no image frames in {frames_dir}")
    lines: list[str] = []
    for image in images:
        lines.append(f"file '{image.as_posix()}'")
        lines.append(f"duration {1.0 / fps:.6f}")
    lines.append(f"file '{images[-1].as_posix()}'")
    list_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return list_path


def write_sampled_image_concat(
    frames_dir: Path,
    list_path: Path,
    target_count: int,
    fps: int = FPS,
) -> Path:
    """Write a concat file that spans the whole capture, not only its opening."""
    images = sorted(
        (path for path in frames_dir.iterdir() if path.suffix.lower() in IMAGE_SUFFIXES),
        key=lambda path: natural_key(path.name),
    )
    sampled = sample_frame_sequence(images, target_count)
    lines: list[str] = []
    for image in sampled:
        lines.append(f"file '{image.as_posix()}'")
        lines.append(f"duration {1.0 / fps:.6f}")
    lines.append(f"file '{sampled[-1].as_posix()}'")
    list_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return list_path


def _source_duration_seconds(path: Path) -> float | None:
    try:
        value = float(probe_media(path)["format"]["duration"])
    except (OSError, ValueError, KeyError, TypeError, subprocess.CalledProcessError):
        return None
    return value if value > 0 else None


def build_title_card_command(
    segment: Segment,
    output: Path,
    *,
    image_path: Path,
    fps: int = FPS,
) -> list[str]:
    return [
        "ffmpeg",
        "-y",
        "-v",
        "error",
        "-loop",
        "1",
        "-framerate",
        str(fps),
        "-i",
        str(image_path),
        "-vf",
        f"scale={WIDTH}:{HEIGHT},format=yuv420p",
        "-frames:v",
        str(segment.frames),
        "-an",
        "-c:v",
        "libx264",
        "-preset",
        "medium",
        "-crf",
        "20",
        "-pix_fmt",
        "yuv420p",
        "-r",
        str(fps),
        str(output),
    ]


def build_capture_command(
    segment: Segment,
    output: Path,
    *,
    work_dir: Path,
    overlay_path: Path,
    fps: int = FPS,
) -> list[str]:
    if segment.source is None:
        raise ValueError(f"{segment.key}: capture source is required")
    target_duration = segment.frames / fps
    if segment.kind == "video":
        if not segment.source.is_file():
            raise FileNotFoundError(f"{segment.key}: video not found: {segment.source}")
        source_args = ["-i", str(segment.source)]
        source_duration = _source_duration_seconds(segment.source) or target_duration
        tempo = target_duration / source_duration
        timing = f"setpts=PTS*{tempo:.9f}"
    elif segment.kind == "frames":
        if not segment.source.is_dir():
            raise FileNotFoundError(f"{segment.key}: frame directory not found: {segment.source}")
        concat = write_sampled_image_concat(
            segment.source,
            work_dir / f"{segment.key}-frames.txt",
            segment.frames,
            fps,
        )
        source_args = ["-f", "concat", "-safe", "0", "-i", str(concat)]
        timing = "setpts=PTS-STARTPTS"
    else:
        raise ValueError(f"{segment.key}: unsupported capture kind {segment.kind}")
    base = (
        f"{build_scale_filter(fps)},"
        f"{timing},"
        f"trim=end_frame={segment.frames},"
        f"tpad=stop_mode=clone:stop={segment.frames},"
        f"trim=end_frame={segment.frames},"
        "setpts=PTS-STARTPTS"
    )
    filter_complex = f"[0:v]{base}[base];[base][1:v]overlay=0:0:format=auto,format=yuv420p[v]"
    return [
        "ffmpeg",
        "-y",
        "-v",
        "error",
        *source_args,
        "-loop",
        "1",
        "-framerate",
        str(fps),
        "-i",
        str(overlay_path),
        "-filter_complex",
        filter_complex,
        "-map",
        "[v]",
        "-frames:v",
        str(segment.frames),
        "-an",
        "-c:v",
        "libx264",
        "-preset",
        "medium",
        "-crf",
        "20",
        "-pix_fmt",
        "yuv420p",
        "-r",
        str(fps),
        str(output),
    ]


def build_segment_command(
    segment: Segment,
    output: Path,
    *,
    work_dir: Path,
    font: str | None = None,
    fps: int = FPS,
) -> list[str]:
    if segment.kind == "title":
        image_path = render_title_card_png(segment, work_dir / f"{segment.key}.png", font_path=font)
        return build_title_card_command(segment, output, image_path=image_path, fps=fps)
    overlay_path = render_capture_overlay_png(segment, work_dir / f"{segment.key}-overlay.png", font_path=font)
    return build_capture_command(segment, output, work_dir=work_dir, overlay_path=overlay_path, fps=fps)


def build_final_command(
    concat_file: Path,
    output: Path,
    total_frames: int,
    *,
    music: Path | None = None,
    fps: int = FPS,
) -> list[str]:
    """Build the final concat, H.264, and AAC command with an exact frame count."""
    duration = total_frames / fps
    command = ["ffmpeg", "-y", "-v", "error", "-f", "concat", "-safe", "0", "-i", str(concat_file)]
    if music is not None:
        command.extend(["-stream_loop", "-1", "-i", str(music)])
    else:
        command.extend(["-f", "lavfi", "-i", "anullsrc=r=48000:cl=stereo"])
    command.extend(
        [
            "-map",
            "0:v:0",
            "-map",
            "1:a:0",
            "-vf",
            f"{build_scale_filter(fps)},format=yuv420p,setrange=tv",
            "-frames:v",
            str(total_frames),
            "-c:v",
            "libx264",
            "-preset",
            "medium",
            "-crf",
            "20",
            "-pix_fmt",
            "yuv420p",
            "-color_range",
            "tv",
            "-r",
            str(fps),
            "-c:a",
            "aac",
            "-b:a",
            "128k",
            "-t",
            f"{duration:.6f}",
            "-movflags",
            "+faststart",
            str(output),
        ]
    )
    return command


def build_poster_command(video: Path, poster: Path, frame_index: int, *, fps: int = FPS) -> list[str]:
    return [
        "ffmpeg",
        "-y",
        "-v",
        "error",
        "-i",
        str(video),
        "-vf",
        f"select=eq(n\\,{frame_index})",
        "-frames:v",
        "1",
        "-q:v",
        "2",
        str(poster),
    ]


def probe_media(path: Path) -> dict[str, Any]:
    output = subprocess.run(
        [
            "ffprobe",
            "-v",
            "error",
            "-count_frames",
            "-show_entries",
            "stream=codec_name,codec_type,width,height,pix_fmt,r_frame_rate,avg_frame_rate,nb_read_frames,duration",
            "-show_entries",
            "format=duration",
            "-of",
            "json",
            str(path),
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    return json.loads(output.stdout)


def verify_montage(path: Path, expected_frames: int, *, fps: int = FPS) -> dict[str, Any]:
    """Verify codec, pixel format, dimensions, frame rate, frames, audio, and duration."""
    probe = probe_media(path)
    streams = probe.get("streams") or []
    stream = next((item for item in streams if item.get("codec_type") == "video"), {})
    audio = next((item for item in streams if item.get("codec_type") == "audio"), {})
    frames = int(stream.get("nb_read_frames") or 0)
    duration = float(probe["format"]["duration"])
    frame_rate = stream.get("avg_frame_rate") or stream.get("r_frame_rate") or "0/0"
    try:
        numerator, denominator = frame_rate.split("/", 1)
        measured_fps = float(numerator) / float(denominator)
    except (ValueError, ZeroDivisionError):
        measured_fps = 0.0
    checks = {
        "codec": stream.get("codec_name") == "h264",
        "pixel_format": stream.get("pix_fmt") == "yuv420p",
        "width": stream.get("width") == WIDTH,
        "height": stream.get("height") == HEIGHT,
        "fps": abs(measured_fps - fps) < 0.001,
        "frames": frames == expected_frames,
        "under_60_seconds": duration < MAX_SECONDS,
        "audio_codec": not audio or audio.get("codec_name") == "aac",
    }
    if not all(checks.values()):
        raise ValueError(f"montage verification failed: {checks} duration={duration} frames={frames}")
    return {
        "checks": checks,
        "frames": frames,
        "duration_seconds": duration,
        "fps": fps,
        "probe": probe,
    }


def _vtt_timestamp(seconds: float) -> str:
    total_ms = max(0, round(seconds * 1000))
    hours, remainder = divmod(total_ms, 3_600_000)
    minutes, remainder = divmod(remainder, 60_000)
    secs, millis = divmod(remainder, 1000)
    return f"{hours:02d}:{minutes:02d}:{secs:02d}.{millis:03d}"


def build_webvtt(segments: Sequence[Segment], *, fps: int = FPS) -> str:
    """Return one caption cue per task/demo segment on the exact frame timeline."""
    lines = ["WEBVTT", ""]
    start_frame = 0
    for segment in segments:
        end_frame = start_frame + segment.frames
        label = segment.label.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
        title = segment.title.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
        text = f"{label} | {title}" if title else label
        lines.extend(
            [
                f"{_vtt_timestamp(start_frame / fps)} --> {_vtt_timestamp(end_frame / fps)}",
                text,
                "",
            ]
        )
        start_frame = end_frame
    return "\n".join(lines)


def _segment_provenance(manifest: Manifest, segment: Segment) -> dict[str, Any]:
    if segment.task_id is None:
        return {}
    entry = manifest.tasks.get(segment.task_id)
    if not isinstance(entry, dict):
        return {}
    return {
        key: entry.get(key)
        for key in (
            "claim_status",
            "verified_perfect",
            "selected_run_score",
            "score_provenance",
            "media_run_id",
            "media_transport",
        )
    }


def choose_poster_frame(segments: Sequence[Segment]) -> int:
    start = 0
    fallback = segments[0].frames // 2 if segments else 0
    for segment in segments:
        if segment.role == "task" and segment.kind != "title":
            return start + segment.frames // 2
        start += segment.frames
    return fallback


def build_montage(
    *,
    manifest_path: Path,
    out: Path,
    poster: Path,
    work_dir: Path | None = None,
    benchmark_root: Path | None = None,
    music: Path | None = None,
    title: str | None = None,
    verify: bool = True,
    expected_ids: Sequence[str] | None = None,
    required_count: int = REQUIRED_TASKS,
    fps: int = FPS,
) -> dict[str, Any]:
    """Render the montage and return its ffprobe-verifiable report."""
    manifest = load_manifest(manifest_path)
    task_ids = (
        list(expected_ids)
        if expected_ids is not None
        else resolve_expected_ids(manifest, benchmark_root=benchmark_root, required_count=required_count)
    )
    segments = plan_segments(manifest, task_ids)
    total_frames = sum(segment.frames for segment in segments)
    if total_frames > MAX_FRAMES or total_frames % 2:
        raise ValueError(f"invalid total frame allocation: {total_frames}")
    work = work_dir or out.parent / f"{out.stem}-work"
    work.mkdir(parents=True, exist_ok=True)
    font = find_font()
    for index, segment in enumerate(segments):
        segment_path = work / f"segment-{index:03d}.mp4"
        subprocess.run(
            build_segment_command(segment, segment_path, work_dir=work, font=font, fps=fps),
            check=True,
        )
    concat = work / "segments.txt"
    concat.write_text(
        "".join(f"file '{(work / f'segment-{index:03d}.mp4').as_posix()}'\n" for index in range(len(segments))),
        encoding="utf-8",
    )
    out.parent.mkdir(parents=True, exist_ok=True)
    poster.parent.mkdir(parents=True, exist_ok=True)
    music_path = music or (Path(manifest.music) if manifest.music else None)
    subprocess.run(
        build_final_command(concat, out, total_frames, music=music_path, fps=fps),
        check=True,
    )
    subprocess.run(build_poster_command(out, poster, choose_poster_frame(segments), fps=fps), check=True)
    report: dict[str, Any] = {
        "title": title or manifest.title,
        "video": str(out),
        "poster": str(poster),
        "codec": "h264",
        "width": WIDTH,
        "height": HEIGHT,
        "fps": fps,
        "frames": total_frames,
        "duration_seconds": total_frames / fps,
        "task_ids": task_ids,
        "segments": [
            {
                "key": segment.key,
                "task_id": segment.task_id,
                "kind": segment.kind,
                "role": segment.role,
                "label": segment.label,
                "title": segment.title,
                "score": segment.score,
                "frames": segment.frames,
                "source": str(segment.source) if segment.source else None,
                "provenance": _segment_provenance(manifest, segment),
            }
            for segment in segments
        ],
        "note": (
            "Title cards are labeled no-agent-capture placeholders. The input demo is labeled "
            "not agent-run footage. Score labels are post-production metadata."
        ),
    }
    if verify:
        report["verification"] = verify_montage(out, total_frames, fps=fps)
    captions_path = out.with_name(out.stem + "-captions.vtt")
    captions_text = build_webvtt(segments, fps=fps)
    captions_path.write_text(captions_text, encoding="utf-8")
    static_captions_path = out.with_name(out.stem + "-captions.txt")
    static_captions_path.write_text(captions_text, encoding="utf-8")
    report["captions"] = str(captions_path)
    report["static_captions"] = str(static_captions_path)
    report_path = out.with_name(out.stem + "-montage.json")
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    report["report"] = str(report_path)
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--out", type=Path, default=Path("/tmp/odysseys2-montage.mp4"))
    parser.add_argument("--poster", type=Path, default=Path("/tmp/odysseys2-poster.jpg"))
    parser.add_argument("--work", type=Path, default=None)
    parser.add_argument("--benchmark-root", type=Path, default=None)
    parser.add_argument("--music", type=Path, default=None)
    parser.add_argument("--title", default=None)
    parser.add_argument("--no-verify", action="store_true")
    args = parser.parse_args()
    report = build_montage(
        manifest_path=args.manifest,
        out=args.out,
        poster=args.poster,
        work_dir=args.work,
        benchmark_root=args.benchmark_root,
        music=args.music,
        title=args.title,
        verify=not args.no_verify,
    )
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
