"""Local sherpa-onnx Whisper backend for reCAPTCHA audio challenges.

This backend is an opt-in alternative to faster-whisper. It uses the
sherpa-onnx runtime and a local Whisper ONNX model, so it needs the
``captcha-audio-onnx`` extra and a downloaded model directory. The default
OpenBrowser audio backend stays faster-whisper.
"""

from __future__ import annotations

import asyncio
import io
import logging
import os
import re
import threading
from pathlib import Path
from typing import Any

from openbrowser.browser.captcha_audio import CaptchaAudioError

LOGGER = logging.getLogger(__name__)

MODEL_DIR_ENV = "OPENBROWSER_CAPTCHA_SHERPA_MODEL_DIR"
THREADS_ENV = "OPENBROWSER_CAPTCHA_SHERPA_THREADS"
MODEL_URL = "https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/sherpa-onnx-whisper-tiny.en.tar.bz2"
DEFAULT_MODEL_DIR = Path.home() / ".cache" / "openbrowser" / "models" / "sherpa-onnx-whisper-tiny.en"
SAMPLE_RATE = 16000
DEFAULT_LANGUAGE = "en"

_RECOGNIZERS: dict[tuple[str, int], Any] = {}
_RECOGNIZER_LOCK = threading.Lock()
_MODEL_VARIANTS = (
    ("-encoder.int8.onnx", "-decoder.int8.onnx"),
    ("-encoder.onnx", "-decoder.onnx"),
)


def model_dir_from_env() -> Path:
    """Return the configured model directory or the default cache path."""
    raw = os.environ.get(MODEL_DIR_ENV, "").strip()
    return Path(raw).expanduser() if raw else DEFAULT_MODEL_DIR


def resolve_model_files(model_dir: Path) -> tuple[Path, Path, Path]:
    """Return the encoder, decoder, and tokens files for the first usable model."""
    for encoder_suffix, decoder_suffix in _MODEL_VARIANTS:
        for encoder in sorted(model_dir.glob(f"*{encoder_suffix}")):
            prefix = encoder.name.removesuffix(encoder_suffix)
            decoder = model_dir / f"{prefix}{decoder_suffix}"
            tokens = model_dir / f"{prefix}-tokens.txt"
            if decoder.is_file() and tokens.is_file():
                return encoder, decoder, tokens
    raise CaptchaAudioError(
        "captcha_audio_asr_model_missing",
        (
            f"sherpa-onnx model files not found in {model_dir}; download {MODEL_URL} "
            f"and extract it there, or set {MODEL_DIR_ENV}"
        ),
    )


def normalize_language(value: str | None) -> str:
    """Normalize a challenge language to a two or three letter code."""
    raw = str(value or "").strip().lower().replace("_", "-")
    primary = raw.split("-")[0]
    return primary if re.fullmatch(r"[a-z]{2,3}", primary) else DEFAULT_LANGUAGE


def is_english_only_model(encoder: Path, encoder_suffix: str) -> bool:
    """Return True when the model file name marks an English-only Whisper model."""
    return encoder.name.removesuffix(encoder_suffix).endswith(".en")


def _import_sherpa() -> Any:
    try:
        import sherpa_onnx  # pyright: ignore[reportMissingImports]
    except ImportError as error:
        raise CaptchaAudioError(
            "captcha_audio_asr_missing_dependency",
            "install the captcha audio ONNX extra: pip install 'openbrowser-ai[captcha-audio-onnx]'",
        ) from error
    return sherpa_onnx


def decode_audio(audio: bytes) -> Any:
    """Decode challenge audio bytes to 16 kHz mono float samples with PyAV."""
    try:
        import av  # pyright: ignore[reportMissingImports]
        import numpy as np  # pyright: ignore[reportMissingImports]
    except ImportError as error:
        raise CaptchaAudioError(
            "captcha_audio_asr_missing_dependency",
            "install the captcha audio ONNX extra: pip install 'openbrowser-ai[captcha-audio-onnx]'",
        ) from error
    chunks: list[Any] = []
    try:
        with av.open(io.BytesIO(audio), mode="r") as container:
            if not container.streams.audio:
                raise CaptchaAudioError("captcha_audio_asr_decode_failed", "challenge audio has no audio stream")
            stream = container.streams.audio[0]
            resampler = av.AudioResampler(format="flt", layout="mono", rate=SAMPLE_RATE)
            for frame in container.decode(stream):
                for output in resampler.resample(frame):
                    chunks.append(output.to_ndarray().reshape(-1))
            for output in resampler.resample(None):
                chunks.append(output.to_ndarray().reshape(-1))
    except CaptchaAudioError:
        raise
    except Exception as error:
        raise CaptchaAudioError(
            "captcha_audio_asr_decode_failed",
            f"challenge audio decode failed: {type(error).__name__}",
        ) from error
    if not chunks:
        raise CaptchaAudioError("captcha_audio_asr_decode_failed", "challenge audio decoded to no samples")
    return np.concatenate(chunks).astype(np.float32, copy=False)


def recognizer_for(model_dir: Path, num_threads: int) -> Any:
    """Return a cached recognizer per model directory and thread count.

    Whisper language is selected per stream, so one recognizer serves every
    language the model supports instead of retaining one model copy per language.
    """
    key = (str(model_dir), num_threads)
    with _RECOGNIZER_LOCK:
        cached = _RECOGNIZERS.get(key)
        if cached is not None:
            return cached
        encoder, decoder, tokens = resolve_model_files(model_dir)
        sherpa_onnx = _import_sherpa()
        recognizer = sherpa_onnx.OfflineRecognizer.from_whisper(
            encoder=str(encoder),
            decoder=str(decoder),
            tokens=str(tokens),
            language=DEFAULT_LANGUAGE,
            task="transcribe",
            num_threads=num_threads,
            decoding_method="greedy_search",
            provider="cpu",
        )
        _RECOGNIZERS[key] = recognizer
        return recognizer


class SherpaOnnxTranscriber:
    """Local speech recognition through sherpa-onnx and a local Whisper model."""

    backend_name = "sherpa-onnx"

    def __init__(self, model_dir: str | Path | None = None, num_threads: int | None = None) -> None:
        raw_threads = os.environ.get(THREADS_ENV, "").strip()
        if num_threads is not None:
            self.num_threads = max(1, int(num_threads))
        elif raw_threads:
            try:
                self.num_threads = max(1, int(raw_threads))
            except ValueError:
                self.num_threads = 1
        else:
            self.num_threads = 1
        self.model_dir = Path(model_dir).expanduser() if model_dir is not None else None
        self.last_confidence = None
        self.last_escalation = None
        self.last_primary_text: str | None = None

    def _transcribe_sync(self, audio: bytes, language: str | None) -> str:
        directory = self.model_dir if self.model_dir is not None else model_dir_from_env()
        encoder, _, _ = resolve_model_files(directory)
        selected_language = normalize_language(language)
        english_only = False
        for encoder_suffix, _decoder_suffix in _MODEL_VARIANTS:
            if encoder.name.endswith(encoder_suffix) and is_english_only_model(encoder, encoder_suffix):
                english_only = True
                if selected_language != DEFAULT_LANGUAGE:
                    raise CaptchaAudioError(
                        "captcha_audio_asr_language_unsupported",
                        (
                            f"the {encoder.name} model is English only; use a multilingual model "
                            f"directory or the faster-whisper backend for {selected_language}"
                        ),
                    )
                break
        samples = decode_audio(audio)
        recognizer = recognizer_for(directory, self.num_threads)
        stream = recognizer.create_stream()
        if not english_only and selected_language != DEFAULT_LANGUAGE:
            stream.set_option("language", selected_language)
        stream.accept_waveform(SAMPLE_RATE, samples)
        recognizer.decode_stream(stream)
        return str(stream.result.text or "").strip()

    async def transcribe(self, audio: bytes, *, language: str | None = None) -> str:
        try:
            text = await asyncio.to_thread(self._transcribe_sync, audio, language)
        except CaptchaAudioError:
            raise
        except ImportError as error:
            raise CaptchaAudioError(
                "captcha_audio_backend_missing",
                "install the captcha audio ONNX extra: pip install 'openbrowser-ai[captcha-audio-onnx]'",
            ) from error
        except Exception as error:
            raise CaptchaAudioError(
                "captcha_audio_backend_error",
                f"sherpa-onnx speech recognition failed: {type(error).__name__}",
            ) from error
        self.last_confidence = None
        self.last_escalation = None
        self.last_primary_text = text
        return text
