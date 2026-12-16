"""Tests for the opt-in sherpa-onnx captcha audio backend."""

from __future__ import annotations

import asyncio
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace

import pytest

from openbrowser.browser import captcha_audio_sherpa as sherpa
from openbrowser.browser.captcha_audio import CaptchaAudioError


def _write_model(directory: Path, prefix: str = "tiny.en", int8: bool = True) -> None:
    suffix = ".int8" if int8 else ""
    (directory / f"{prefix}-encoder{suffix}.onnx").write_bytes(b"encoder")
    (directory / f"{prefix}-decoder{suffix}.onnx").write_bytes(b"decoder")
    (directory / f"{prefix}-tokens.txt").write_text("token\n")


def test_resolve_model_files_prefers_int8(tmp_path: Path) -> None:
    _write_model(tmp_path, int8=False)
    _write_model(tmp_path, int8=True)

    encoder, decoder, tokens = sherpa.resolve_model_files(tmp_path)

    assert encoder.name == "tiny.en-encoder.int8.onnx"
    assert decoder.name == "tiny.en-decoder.int8.onnx"
    assert tokens.name == "tiny.en-tokens.txt"


def test_resolve_model_files_missing_raises(tmp_path: Path) -> None:
    with pytest.raises(CaptchaAudioError) as error:
        sherpa.resolve_model_files(tmp_path)

    assert error.value.code == "captcha_audio_asr_model_missing"


def test_normalize_language() -> None:
    assert sherpa.normalize_language(None) == "en"
    assert sherpa.normalize_language("FR") == "fr"
    assert sherpa.normalize_language("pt-BR") == "pt"
    assert sherpa.normalize_language("not a language") == "en"


def test_is_english_only_model() -> None:
    assert sherpa.is_english_only_model(Path("tiny.en-encoder.int8.onnx"), "-encoder.int8.onnx")
    assert not sherpa.is_english_only_model(Path("whisper-tiny-encoder.int8.onnx"), "-encoder.int8.onnx")


class _FakeStream:
    def __init__(self) -> None:
        self.result = SimpleNamespace(text=" 1 2 3 ")
        self.accepted: tuple[int, list[float]] | None = None
        self.options: dict[str, str] = {}

    def accept_waveform(self, sample_rate: int, samples: list[float]) -> None:
        self.accepted = (sample_rate, list(samples))

    def set_option(self, name: str, value: str) -> None:
        self.options[name] = value


class _FakeRecognizer:
    def __init__(self) -> None:
        self.stream = _FakeStream()
        self.decoded = False

    def create_stream(self) -> _FakeStream:
        return self.stream

    def decode_stream(self, stream: _FakeStream) -> None:
        self.decoded = True


def test_transcriber_returns_text_and_sets_no_confidence(tmp_path: Path, monkeypatch) -> None:
    _write_model(tmp_path)
    fake = _FakeRecognizer()
    monkeypatch.setattr(sherpa, "decode_audio", lambda audio: [0.0, 0.1, -0.1])
    monkeypatch.setattr(sherpa, "recognizer_for", lambda directory, threads: fake)

    transcriber = sherpa.SherpaOnnxTranscriber(model_dir=tmp_path)
    text = asyncio.run(transcriber.transcribe(b"audio", language="en"))

    assert text == "1 2 3"
    assert fake.stream.accepted == (16000, [0.0, 0.1, -0.1])
    assert fake.decoded is True
    assert transcriber.last_primary_text == "1 2 3"
    assert transcriber.last_confidence is None
    assert transcriber.last_escalation is None


def test_transcriber_rejects_non_english_for_english_only_model(tmp_path: Path) -> None:
    _write_model(tmp_path)
    transcriber = sherpa.SherpaOnnxTranscriber(model_dir=tmp_path)

    with pytest.raises(CaptchaAudioError) as error:
        asyncio.run(transcriber.transcribe(b"audio", language="fr"))

    assert error.value.code == "captcha_audio_asr_language_unsupported"


def test_transcriber_missing_model_is_typed(tmp_path: Path) -> None:
    transcriber = sherpa.SherpaOnnxTranscriber(model_dir=tmp_path)

    with pytest.raises(CaptchaAudioError) as error:
        asyncio.run(transcriber.transcribe(b"audio"))

    assert error.value.code == "captcha_audio_asr_model_missing"


def test_recognizer_for_caches_by_model_and_threads(tmp_path: Path, monkeypatch) -> None:
    _write_model(tmp_path)
    calls: list[dict[str, object]] = []

    class _OfflineRecognizer:
        @staticmethod
        def from_whisper(**kwargs: object) -> object:
            calls.append(kwargs)
            return object()

    monkeypatch.setattr(sherpa, "_import_sherpa", lambda: SimpleNamespace(OfflineRecognizer=_OfflineRecognizer))
    sherpa._RECOGNIZERS.clear()

    first = sherpa.recognizer_for(tmp_path, 1)
    second = sherpa.recognizer_for(tmp_path, 1)

    assert first is second
    assert len(calls) == 1
    assert calls[0]["language"] == "en"
    assert calls[0]["num_threads"] == 1
    assert calls[0]["provider"] == "cpu"
    sherpa._RECOGNIZERS.clear()


def test_recognizer_for_is_single_load_under_concurrency(tmp_path: Path, monkeypatch) -> None:
    _write_model(tmp_path)
    calls: list[object] = []

    class _OfflineRecognizer:
        @staticmethod
        def from_whisper(**kwargs: object) -> object:
            calls.append(kwargs)
            time.sleep(0.05)
            return object()

    monkeypatch.setattr(sherpa, "_import_sherpa", lambda: SimpleNamespace(OfflineRecognizer=_OfflineRecognizer))
    sherpa._RECOGNIZERS.clear()
    with ThreadPoolExecutor(max_workers=4) as pool:
        results = list(pool.map(lambda _: sherpa.recognizer_for(tmp_path, 1), range(4)))

    assert len(calls) == 1
    assert all(result is results[0] for result in results)
    sherpa._RECOGNIZERS.clear()


def test_multilingual_model_sets_stream_language(tmp_path: Path, monkeypatch) -> None:
    _write_model(tmp_path, prefix="tiny")
    fake = _FakeRecognizer()
    monkeypatch.setattr(sherpa, "decode_audio", lambda audio: [0.0, 0.1])
    monkeypatch.setattr(sherpa, "recognizer_for", lambda directory, threads: fake)

    transcriber = sherpa.SherpaOnnxTranscriber(model_dir=tmp_path)
    asyncio.run(transcriber.transcribe(b"audio", language="de"))

    assert fake.stream.options.get("language") == "de"


def test_multilingual_model_keeps_default_language_for_english(tmp_path: Path, monkeypatch) -> None:
    _write_model(tmp_path, prefix="tiny")
    fake = _FakeRecognizer()
    monkeypatch.setattr(sherpa, "decode_audio", lambda audio: [0.0, 0.1])
    monkeypatch.setattr(sherpa, "recognizer_for", lambda directory, threads: fake)

    transcriber = sherpa.SherpaOnnxTranscriber(model_dir=tmp_path)
    asyncio.run(transcriber.transcribe(b"audio", language="en"))

    assert "language" not in fake.stream.options
