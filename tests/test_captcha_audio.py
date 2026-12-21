"""Tests for the reCAPTCHA v2 audio challenge solver."""

from __future__ import annotations

import asyncio
import base64
import json
import sys
from types import SimpleNamespace
from unittest.mock import AsyncMock

import httpx
import pytest

from openbrowser.browser import captcha_audio
from openbrowser.browser.captcha_audio import (
    _CLICK_AUDIO_JS,
    CaptchaAudioError,
    CdpChallengeDriver,
    GroqWhisperTranscriber,
    TranscriptConfidence,
    _answer_expression,
    _answer_key_event_params,
    _select_reset_target,
    _wait_for_audio,
    _wait_for_frame_ready,
    _with_query_language,
    audio_unsupported_provider,
    confidence_is_low,
    create_audio_transcriber,
    empty_primary_decision,
    escalated_transcript_is_better,
    escalated_word_is_better,
    escalation_decision,
    is_audio_provider,
    normalize_language,
    normalize_transcript,
    solve_recaptcha_audio,
    word_escalation_decision,
)


def _fake_faster_whisper(monkeypatch, calls, *, samples=None, decode_error=None):
    from types import SimpleNamespace

    from openbrowser.browser import captcha_audio

    def decode_audio(path, sampling_rate=16000):
        calls["decoded_path"] = path
        calls["sampling_rate"] = sampling_rate
        if decode_error is not None:
            raise decode_error
        return samples

    class Model:
        def transcribe(self, audio, **kwargs):
            calls["audio"] = audio
            calls["kwargs"] = kwargs
            return ([SimpleNamespace(text=" hello", avg_logprob=-0.25, no_speech_prob=0.1)], None)

    module = SimpleNamespace(decode_audio=decode_audio, WhisperModel=lambda *args, **kwargs: Model())
    monkeypatch.setitem(sys.modules, "faster_whisper", module)
    captcha_audio._MODEL_CACHE.clear()
    return captcha_audio.FasterWhisperTranscriber(model_size="test")


def _fake_two_models(
    monkeypatch,
    calls,
    *,
    primary_text,
    escalated_text,
    primary_confidence=-0.25,
    escalated_confidence=-0.10,
):
    from types import SimpleNamespace

    from openbrowser.browser import captcha_audio

    monkeypatch.delenv("OPENBROWSER_CAPTCHA_WHISPER_MODEL", raising=False)
    monkeypatch.delenv("OPENBROWSER_CAPTCHA_WHISPER_ESCALATION_MODEL", raising=False)

    def decode_audio(path, sampling_rate=16000):
        calls["decode_count"] = calls.get("decode_count", 0) + 1
        calls["sampling_rate"] = sampling_rate
        return [0.0] * 16000

    class Model:
        def __init__(self, text, confidence):
            self.text = text
            self.confidence = confidence

        def transcribe(self, audio, **kwargs):
            calls.setdefault("transcribe", []).append(self.text)
            return (
                [SimpleNamespace(text=self.text, avg_logprob=self.confidence, no_speech_prob=0.1)],
                None,
            )

    def factory(size, **kwargs):
        calls.setdefault("loaded", []).append(size)
        if size == "base":
            return Model(escalated_text, escalated_confidence)
        return Model(primary_text, primary_confidence)

    module = SimpleNamespace(decode_audio=decode_audio, WhisperModel=factory)
    monkeypatch.setitem(sys.modules, "faster_whisper", module)
    captcha_audio._MODEL_CACHE.clear()
    return captcha_audio.FasterWhisperTranscriber()


def _explicit_tiny_base(monkeypatch, calls, **kwargs):
    """Keep tiny-to-base decision tests independent of the early small route."""
    transcriber = _fake_two_models(monkeypatch, calls, **kwargs)
    transcriber.model_size = "tiny"
    transcriber.explicit_model = True
    transcriber.escalation_model_size = "base"
    return transcriber


def _fake_size_models(monkeypatch, calls, *, texts, confidence=-0.25):
    from types import SimpleNamespace

    from openbrowser.browser import captcha_audio

    monkeypatch.delenv("OPENBROWSER_CAPTCHA_WHISPER_MODEL", raising=False)
    monkeypatch.delenv("OPENBROWSER_CAPTCHA_WHISPER_ESCALATION_MODEL", raising=False)

    def decode_audio(path, sampling_rate=16000):
        calls["sampling_rate"] = sampling_rate
        return [0.0] * 16000

    class Model:
        def __init__(self, text):
            self.text = text

        def transcribe(self, audio, **kwargs):
            calls.setdefault("transcribe", []).append(self.text)
            calls.setdefault("kwargs", []).append(kwargs)
            return (
                [SimpleNamespace(text=self.text, avg_logprob=confidence, no_speech_prob=0.1)],
                None,
            )

    def factory(size, **kwargs):
        calls.setdefault("loaded", []).append(size)
        return Model(texts.get(size, ""))

    module = SimpleNamespace(decode_audio=decode_audio, WhisperModel=factory)
    monkeypatch.setitem(sys.modules, "faster_whisper", module)
    captcha_audio._MODEL_CACHE.clear()
    return captcha_audio.FasterWhisperTranscriber


def test_default_korean_and_vietnamese_use_small_primary(monkeypatch):
    for language in ("ko", "vi"):
        calls = {}
        factory = _fake_size_models(
            monkeypatch,
            calls,
            texts={"tiny": "mot hai ba", "base": "mot hai ba", "small": "42719"},
        )

        transcriber = factory()
        text = asyncio.run(transcriber.transcribe(b"mp3", language=language))

        assert normalize_transcript(text) == "42719"
        assert calls["loaded"] == ["small"]
        assert transcriber.last_model_size == "small"
        assert transcriber.last_escalation is None


def test_faster_whisper_uses_recorded_language_when_omitted(monkeypatch):
    calls = {}
    factory = _fake_size_models(
        monkeypatch,
        calls,
        texts={"tiny": "mot hai ba", "base": "mot hai ba", "small": "42719"},
    )

    transcriber = factory()
    transcriber.set_language("vi-VN")
    text = asyncio.run(transcriber.transcribe(b"mp3"))

    assert normalize_transcript(text) == "42719"
    assert calls["loaded"] == ["small"]
    assert calls["kwargs"][0]["language"] == "vi"
    assert transcriber.last_model_size == "small"


def test_faster_whisper_explicit_language_overrides_recorded_language(monkeypatch):
    calls = {}
    factory = _fake_size_models(
        monkeypatch,
        calls,
        texts={"tiny": "5", "base": "8", "small": "42719"},
    )

    transcriber = factory()
    transcriber.set_language("vi")
    text = asyncio.run(transcriber.transcribe(b"mp3", language="en"))

    assert normalize_transcript(text) == "5"
    assert calls["loaded"] == ["tiny"]
    assert calls["kwargs"][0]["language"] == "en"
    assert transcriber.last_model_size == "tiny"


def test_default_hindi_and_spanish_keep_tiny_primary(monkeypatch):
    for language in ("hi", "es"):
        calls = {}
        factory = _fake_size_models(
            monkeypatch,
            calls,
            texts={"tiny": "8", "base": "9", "small": "10"},
        )

        transcriber = factory()
        text = asyncio.run(transcriber.transcribe(b"mp3", language=language))

        assert normalize_transcript(text) == "8"
        assert calls["loaded"] == ["tiny"]
        assert transcriber.last_model_size == "tiny"
        assert transcriber.last_escalation is None


def test_effective_escalation_never_downgrades():
    transcriber = captcha_audio.FasterWhisperTranscriber()

    transcriber.escalation_model_size = "base"
    assert transcriber._effective_escalation("small") == ""
    assert transcriber._effective_escalation("tiny") == "base"

    transcriber.escalation_model_size = ""
    assert transcriber._effective_escalation("tiny") == ""

    transcriber.escalation_model_size = "large-v3"
    assert transcriber._effective_escalation("small") == "large-v3"


def test_default_english_keeps_tiny_primary(monkeypatch):
    calls = {}
    factory = _fake_size_models(
        monkeypatch,
        calls,
        texts={"tiny": "5", "base": "8", "small": "9"},
    )

    transcriber = factory()
    text = asyncio.run(transcriber.transcribe(b"mp3", language="en"))

    assert normalize_transcript(text) == "5"
    assert calls["loaded"] == ["tiny"]
    assert transcriber.last_model_size == "tiny"
    assert transcriber.last_escalation is None


def test_explicit_tiny_korean_is_respected(monkeypatch):
    calls = {}
    factory = _fake_size_models(
        monkeypatch,
        calls,
        texts={"tiny": "", "base": "123", "small": "456"},
    )

    transcriber = factory(model_size="tiny")
    text = asyncio.run(transcriber.transcribe(b"mp3", language="ko"))

    assert text == ""
    assert calls["loaded"] == ["tiny"]
    assert transcriber.last_model_size == "tiny"
    assert transcriber.last_escalation is None


def test_early_small_primary_never_downgrades_to_base(monkeypatch):
    calls = {}
    factory = _fake_size_models(
        monkeypatch,
        calls,
        texts={"small": "42719", "base": "wrong"},
    )

    transcriber = factory(model_size="small", escalation_model_size="base")
    text = asyncio.run(transcriber.transcribe(b"mp3", language="vi"))

    assert normalize_transcript(text) == "42719"
    assert calls["loaded"] == ["small"]
    assert transcriber.last_model_size == "small"
    assert transcriber.last_escalation is None


def test_early_small_round_two_does_not_downgrade(monkeypatch):
    calls = {}
    factory = _fake_size_models(
        monkeypatch,
        calls,
        texts={"small": "42719", "base": "wrong"},
    )

    transcriber = factory()
    transcriber.set_round(2)
    text = asyncio.run(transcriber.transcribe(b"mp3", language="vi"))

    assert normalize_transcript(text) == "42719"
    assert calls["loaded"] == ["small"]
    assert transcriber.last_model_size == "small"


def test_faster_whisper_default_model_is_multilingual(monkeypatch):
    from openbrowser.browser import captcha_audio

    monkeypatch.delenv("OPENBROWSER_CAPTCHA_WHISPER_MODEL", raising=False)
    assert captcha_audio.FasterWhisperTranscriber().model_size == "tiny"

    monkeypatch.setenv("OPENBROWSER_CAPTCHA_WHISPER_MODEL", "tiny.en")
    assert captcha_audio.FasterWhisperTranscriber().model_size == "tiny.en"


def test_faster_whisper_transcriber_trims_both_edges(monkeypatch):
    from openbrowser.browser import captcha_audio

    calls = {}
    samples = [0.0] * (10 * captcha_audio.AUDIO_SAMPLE_RATE)
    transcriber = _fake_faster_whisper(monkeypatch, calls, samples=samples)

    text = asyncio.run(transcriber.transcribe(b"mp3", language="en"))

    assert text == " hello"
    assert calls["sampling_rate"] == captcha_audio.AUDIO_SAMPLE_RATE
    assert len(calls["audio"]) == 7 * captcha_audio.AUDIO_SAMPLE_RATE
    assert calls["kwargs"]["language"] == "en"
    assert calls["kwargs"]["vad_filter"] is True
    assert transcriber.last_confidence is not None
    assert transcriber.last_confidence.avg_logprob == -0.25
    assert transcriber.last_confidence.no_speech_prob == 0.1
    assert transcriber.last_confidence.segments == 1


def test_faster_whisper_transcriber_keeps_short_clips(monkeypatch):
    from openbrowser.browser import captcha_audio

    calls = {}
    samples = [0.0] * (3 * captcha_audio.AUDIO_SAMPLE_RATE)
    transcriber = _fake_faster_whisper(monkeypatch, calls, samples=samples)

    asyncio.run(transcriber.transcribe(b"mp3"))

    assert len(calls["audio"]) == 3 * captcha_audio.AUDIO_SAMPLE_RATE


def test_faster_whisper_transcriber_boundary_at_four_seconds(monkeypatch):
    from openbrowser.browser import captcha_audio

    calls = {}
    samples = [0.0] * (4 * captcha_audio.AUDIO_SAMPLE_RATE)
    transcriber = _fake_faster_whisper(monkeypatch, calls, samples=samples)

    asyncio.run(transcriber.transcribe(b"mp3"))

    assert len(calls["audio"]) == 4 * captcha_audio.AUDIO_SAMPLE_RATE


def test_faster_whisper_transcriber_keeps_a_positive_tail(monkeypatch):
    from openbrowser.browser import captcha_audio

    calls = {}
    samples = [0.0] * (4 * captcha_audio.AUDIO_SAMPLE_RATE + 1)
    transcriber = _fake_faster_whisper(monkeypatch, calls, samples=samples)

    asyncio.run(transcriber.transcribe(b"mp3"))

    assert len(calls["audio"]) == 16001


def test_faster_whisper_transcriber_falls_back_to_the_file(monkeypatch):
    from pathlib import Path

    calls = {}
    transcriber = _fake_faster_whisper(monkeypatch, calls, decode_error=RuntimeError("decode failed"))

    text = asyncio.run(transcriber.transcribe(b"mp3"))

    assert text == " hello"
    assert isinstance(calls["audio"], str)
    assert calls["audio"].endswith(".mp3")
    assert not Path(calls["audio"]).exists()


def test_faster_whisper_escalates_non_english_partial_numeric(monkeypatch):
    calls = {}
    transcriber = _explicit_tiny_base(
        monkeypatch,
        calls,
        primary_text="0.9m",
        escalated_text="0 5 9",
    )

    text = asyncio.run(transcriber.transcribe(b"mp3", language="es"))

    assert text == "0 5 9"
    assert calls["loaded"] == ["tiny", "base"]
    assert calls["decode_count"] == 1
    assert transcriber.last_confidence is not None
    assert transcriber.last_confidence.avg_logprob == -0.10
    assert transcriber.last_escalation == {
        "from": "tiny",
        "to": "base",
        "reason": "partial_numeric",
        "primary_answer": "09m",
        "escalated_answer": "059",
        "primary_digits": 2,
        "escalated_digits": 3,
        "primary_logprob": -0.25,
        "escalated_logprob": -0.10,
        "chosen": "escalated",
    }


def test_faster_whisper_does_not_escalate_english(monkeypatch):
    calls = {}
    transcriber = _fake_two_models(
        monkeypatch,
        calls,
        primary_text="0.9m",
        escalated_text="0 5 9",
    )

    text = asyncio.run(transcriber.transcribe(b"mp3", language="en"))

    assert text == "0.9m"
    assert calls["loaded"] == ["tiny"]
    assert transcriber.last_escalation is None


def test_faster_whisper_does_not_escalate_word_or_all_digit_transcripts(monkeypatch):
    for text in ("hola mundo", "42719", "零五九"):
        calls = {}
        transcriber = _explicit_tiny_base(
            monkeypatch,
            calls,
            primary_text=text,
            escalated_text="0 5 9",
        )

        result = asyncio.run(transcriber.transcribe(b"mp3", language="es"))

        assert result == text
        assert calls["loaded"] == ["tiny"]
        assert transcriber.last_escalation is None


def test_faster_whisper_keeps_primary_when_escalated_is_not_better(monkeypatch):
    calls = {}
    transcriber = _explicit_tiny_base(
        monkeypatch,
        calls,
        primary_text="4 2 7 x",
        escalated_text="4 2",
    )

    text = asyncio.run(transcriber.transcribe(b"mp3", language="es"))

    assert text == "4 2 7 x"
    assert calls["loaded"] == ["tiny", "base"]
    assert transcriber.last_escalation is not None
    assert transcriber.last_escalation["chosen"] == "primary"
    assert transcriber.last_escalation["primary_digits"] == 3
    assert transcriber.last_escalation["escalated_digits"] == 2


def test_faster_whisper_explicit_model_disables_escalation(monkeypatch):
    calls = {}
    _fake_two_models(monkeypatch, calls, primary_text="0.9m", escalated_text="0 5 9")
    from openbrowser.browser import captcha_audio

    transcriber = captcha_audio.FasterWhisperTranscriber(model_size="tiny")
    text = asyncio.run(transcriber.transcribe(b"mp3", language="es"))

    assert text == "0.9m"
    assert calls["loaded"] == ["tiny"]
    assert transcriber.last_escalation is None


def test_faster_whisper_escalation_env_can_disable(monkeypatch):
    calls = {}
    _fake_two_models(monkeypatch, calls, primary_text="", escalated_text="8")
    from openbrowser.browser import captcha_audio

    monkeypatch.setenv("OPENBROWSER_CAPTCHA_WHISPER_ESCALATION_MODEL", "")
    transcriber = captcha_audio.FasterWhisperTranscriber()
    text = asyncio.run(transcriber.transcribe(b"mp3", language="en"))

    assert text == ""
    assert calls["loaded"] == ["tiny"]
    assert transcriber.last_escalation is None


def test_faster_whisper_escalates_low_confidence_non_english_word(monkeypatch):
    calls = {}
    transcriber = _explicit_tiny_base(
        monkeypatch,
        calls,
        primary_text="hola mondo",
        escalated_text="hola mundo",
        primary_confidence=-0.90,
        escalated_confidence=-0.50,
    )

    text = asyncio.run(transcriber.transcribe(b"mp3", language="es"))

    assert text == "hola mundo"
    assert calls["loaded"] == ["tiny", "base"]
    assert transcriber.last_escalation is not None
    assert transcriber.last_escalation["reason"] == "low_confidence_word"
    assert transcriber.last_escalation["chosen"] == "escalated"
    assert transcriber.last_escalation["primary_logprob"] == -0.90
    assert transcriber.last_escalation["escalated_logprob"] == -0.50


def test_faster_whisper_keeps_primary_when_word_escalation_confidence_is_lower(monkeypatch):
    calls = {}
    transcriber = _explicit_tiny_base(
        monkeypatch,
        calls,
        primary_text="hola mundo",
        escalated_text="hola mondo",
        primary_confidence=-0.90,
        escalated_confidence=-1.00,
    )

    text = asyncio.run(transcriber.transcribe(b"mp3", language="es"))

    assert text == "hola mundo"
    assert calls["loaded"] == ["tiny", "base"]
    assert transcriber.last_escalation is not None
    assert transcriber.last_escalation["reason"] == "low_confidence_word"
    assert transcriber.last_escalation["chosen"] == "primary"


def test_faster_whisper_does_not_word_escalate_english_or_high_confidence(monkeypatch):
    for language, primary_confidence in (("en", -0.90), ("es", -0.50)):
        calls = {}
        transcriber = _explicit_tiny_base(
            monkeypatch,
            calls,
            primary_text="hola mondo",
            escalated_text="hola mundo",
            primary_confidence=primary_confidence,
            escalated_confidence=-0.30,
        )

        text = asyncio.run(transcriber.transcribe(b"mp3", language=language))

        assert text == "hola mondo"
        assert calls["loaded"] == ["tiny"]
        assert transcriber.last_escalation is None


def test_empty_primary_decision_requires_a_distinct_model_and_empty_text():
    assert empty_primary_decision(model_size="tiny", escalation_model_size="base", text="")
    assert empty_primary_decision(model_size="tiny", escalation_model_size="base", text=" ,. ")
    assert not empty_primary_decision(model_size="tiny", escalation_model_size="base", text=" Thanks.")
    assert not empty_primary_decision(model_size="tiny", escalation_model_size="", text="")
    assert not empty_primary_decision(model_size="tiny", escalation_model_size="tiny", text="")


def test_faster_whisper_retries_an_empty_primary_with_the_escalation_model(monkeypatch):
    calls = {}
    transcriber = _fake_two_models(
        monkeypatch,
        calls,
        primary_text="",
        escalated_text=" 8",
        primary_confidence=-1.10,
        escalated_confidence=-0.70,
    )

    text = asyncio.run(transcriber.transcribe(b"mp3", language="en"))

    assert normalize_transcript(text) == "8"
    assert calls["loaded"] == ["tiny", "base"]
    assert transcriber.last_escalation is not None
    assert transcriber.last_escalation["reason"] == "empty_primary"
    assert transcriber.last_escalation["chosen"] == "escalated"
    assert transcriber.last_escalation["primary_answer"] == ""
    assert transcriber.last_escalation["escalated_answer"] == "8"


def test_faster_whisper_keeps_empty_primary_when_escalation_is_also_empty(monkeypatch):
    calls = {}
    transcriber = _fake_two_models(
        monkeypatch,
        calls,
        primary_text="",
        escalated_text=" ",
        primary_confidence=-1.10,
        escalated_confidence=-0.70,
    )

    text = asyncio.run(transcriber.transcribe(b"mp3", language="en"))

    assert text == ""
    assert calls["loaded"] == ["tiny", "base"]
    assert transcriber.last_escalation is not None
    assert transcriber.last_escalation["reason"] == "empty_primary"
    assert transcriber.last_escalation["chosen"] == "primary"


def test_faster_whisper_does_not_empty_retry_a_non_empty_transcript(monkeypatch):
    calls = {}
    transcriber = _fake_two_models(
        monkeypatch,
        calls,
        primary_text=" Thanks.",
        escalated_text=" 8",
    )

    text = asyncio.run(transcriber.transcribe(b"mp3", language="en"))

    assert text == " Thanks."
    assert calls["loaded"] == ["tiny"]
    assert transcriber.last_escalation is None


def test_word_escalation_decision_and_comparison():
    low = TranscriptConfidence(avg_logprob=-0.90, no_speech_prob=0.1, segments=1)
    high = TranscriptConfidence(avg_logprob=-0.30, no_speech_prob=0.1, segments=1)
    assert word_escalation_decision(
        model_size="tiny",
        escalation_model_size="base",
        language="es",
        text="hola mundo",
        confidence=low,
    )
    assert not word_escalation_decision(
        model_size="tiny",
        escalation_model_size="base",
        language="en",
        text="hola mundo",
        confidence=low,
    )
    assert not word_escalation_decision(
        model_size="tiny",
        escalation_model_size="base",
        language="es",
        text="hola mundo",
        confidence=high,
    )
    assert not word_escalation_decision(
        model_size="tiny",
        escalation_model_size="base",
        language="es",
        text="4 2 7 x",
        confidence=low,
    )
    assert not word_escalation_decision(
        model_size="tiny",
        escalation_model_size="",
        language="es",
        text="hola mundo",
        confidence=low,
    )
    assert not word_escalation_decision(
        model_size="tiny",
        escalation_model_size="tiny",
        language="es",
        text="hola mundo",
        confidence=low,
    )
    assert not word_escalation_decision(
        model_size="tiny",
        escalation_model_size="base",
        language="es",
        text="hola mundo",
        confidence=None,
    )
    assert escalated_word_is_better(low, "hola mundo", high)
    assert not escalated_word_is_better(high, "hola mundo", low)
    assert not escalated_word_is_better(high, "hola mundo", high)
    assert not escalated_word_is_better(high, "", low)
    assert not escalated_word_is_better(None, "hola mundo", low)


def test_escalation_decision_and_comparison():
    assert escalation_decision(
        model_size="tiny",
        escalation_model_size="base",
        language="es",
        text="0.9m",
    )
    assert not escalation_decision(
        model_size="tiny",
        escalation_model_size="base",
        language="en",
        text="0.9m",
    )
    assert not escalation_decision(
        model_size="tiny",
        escalation_model_size="base",
        language="es",
        text="hola mundo",
    )
    assert not escalation_decision(
        model_size="tiny",
        escalation_model_size="base",
        language="es",
        text="42719",
    )
    assert not escalation_decision(
        model_size="tiny",
        escalation_model_size="",
        language="es",
        text="0.9m",
    )
    assert not escalation_decision(
        model_size="tiny",
        escalation_model_size="tiny",
        language="es",
        text="0.9m",
    )
    assert escalated_transcript_is_better("4 2 7 x", "4 2 7 1 9")
    assert not escalated_transcript_is_better("4 2 7 1 9", "4 2 7 x")
    assert not escalated_transcript_is_better("4 2 7", "4 2 7")


NEEDS_HUMAN = {"state": "needs_human", "details": [{"provider": "recaptcha", "kind": "v2_checkbox"}]}
SOLVED = {"state": "solved", "details": [{"provider": "recaptcha", "kind": "v2_checkbox", "token_present": True}]}


class FakeDriver:
    def __init__(self, responses):
        self.responses = list(responses)
        self.expressions = []
        self.force_calls = []
        self.mute_state = {
            "armed": True,
            "playing": True,
            "ended": False,
            "fallback": False,
            "muted": True,
        }

    async def evaluate(self, expression):
        self.expressions.append(expression)
        if not self.responses:
            raise AssertionError("FakeDriver ran out of scripted responses")
        response = self.responses.pop(0)
        if isinstance(response, Exception):
            raise response
        return response

    async def force_language(self, language="en"):
        self.force_calls.append(language)
        return {"forced": True, "reason": "navigated", "from": "de", "to": language}

    async def audio_mute_state(self):
        return dict(self.mute_state)


class FakeTranscriber:
    def __init__(self, text, confidences=None):
        self.text = text
        self.calls = 0
        self.audio = None
        self.language = None
        self.last_confidence = None
        self.confidences = list(confidences or [])

    async def transcribe(self, audio, *, language=None):
        self.calls += 1
        self.audio = audio
        self.language = language
        if self.confidences:
            self.last_confidence = self.confidences.pop(0)
        return self.text


def detect_sequence(states):
    remaining = list(states)

    async def detect():
        if len(remaining) > 1:
            return remaining.pop(0)
        return remaining[0]

    return detect


def probe(audio_src=None, *, button=True, response=True, verify=True, body=""):
    return json.dumps(
        {
            "audio_src": audio_src,
            "has_audio_button": button,
            "has_response": response,
            "has_verify": verify,
            "body": body,
        }
    )


def audio_payload(data=b"mp3"):
    return json.dumps({"base64": base64.b64encode(data).decode(), "bytes": len(data)})


def one_round_responses():
    return [probe(), True, probe("https://example.test/audio.mp3"), audio_payload(), True]


def advancing_clock():
    now = [0.0]

    def clock():
        now[0] += 1.0
        return now[0]

    return clock


async def no_sleep(_seconds):
    return None


@pytest.mark.asyncio
async def test_already_solved_returns_without_touching_the_driver():
    driver = FakeDriver([])

    result = await solve_recaptcha_audio(detect_sequence([SOLVED]), driver=driver)

    assert result["state"] == "solved"
    assert result["provider"] == "audio"
    assert result["rounds"] == 0
    assert result["phase"] == "already_solved"
    assert driver.expressions == []


@pytest.mark.asyncio
async def test_already_absent_returns_uniform_fields():
    result = await solve_recaptcha_audio(
        detect_sequence([{"state": "absent", "details": []}]),
        driver=FakeDriver([]),
    )

    assert result["state"] == "absent"
    assert result["provider"] == "audio"
    assert result["rounds"] == 0
    assert result["phase"] == "already_absent"


@pytest.mark.asyncio
async def test_hcaptcha_only_audio_request_returns_typed_unsupported():
    result = await solve_recaptcha_audio(
        detect_sequence([{"state": "needs_human", "details": [{"provider": "hcaptcha", "kind": "checkbox"}]}]),
    )

    assert result["state"] == "needs_human"
    assert result["phase"] == "failed"
    assert result["rounds"] == 0
    assert result["error"]["code"] == "captcha_audio_provider_unsupported"
    assert "hcaptcha" in result["error"]["message"].lower()
    assert "reCAPTCHA frame" not in result["error"]["message"]


@pytest.mark.asyncio
async def test_supplied_driver_keeps_audio_route_for_hcaptcha_only_scan():
    driver = FakeDriver(one_round_responses())
    transcriber = FakeTranscriber("12345")

    result = await solve_recaptcha_audio(
        detect_sequence(
            [
                {"state": "needs_human", "details": [{"provider": "hcaptcha", "kind": "checkbox"}]},
                SOLVED,
            ]
        ),
        driver=driver,
        transcriber=transcriber,
        sleep=no_sleep,
        clock=advancing_clock(),
        verify_timeout=5.0,
    )

    assert result.get("error") is None
    assert result["state"] == "solved"
    assert result["provider"] == "audio"
    assert result["rounds"] == 1
    assert transcriber.calls == 1


def test_audio_unsupported_provider_prefers_recaptcha_when_both_exist():
    assert (
        audio_unsupported_provider(
            [
                {"provider": "hcaptcha", "kind": "checkbox"},
                {"provider": "recaptcha", "kind": "v2_checkbox"},
            ]
        )
        is None
    )
    assert audio_unsupported_provider([{"provider": "hcaptcha", "kind": "checkbox"}]) == "hcaptcha"
    assert audio_unsupported_provider([{"provider": "turnstile", "kind": "managed"}]) is None
    assert audio_unsupported_provider(None) is None


@pytest.mark.asyncio
async def test_solves_one_audio_round():
    driver = FakeDriver(one_round_responses())
    transcriber = FakeTranscriber("Hello, World!")

    result = await solve_recaptcha_audio(
        detect_sequence([NEEDS_HUMAN, SOLVED]),
        driver=driver,
        transcriber=transcriber,
        sleep=no_sleep,
        clock=advancing_clock(),
        verify_timeout=5.0,
    )

    assert result["state"] == "solved"
    assert result["provider"] == "audio"
    assert result["rounds"] == 1
    assert result["phase"] == "solved"
    assert transcriber.calls == 1
    assert transcriber.audio == b"mp3"
    assert len(driver.expressions) == 5
    assert "#recaptcha-audio-button" in driver.expressions[1]
    assert "#audio-response" in driver.expressions[4]
    assert "#recaptcha-verify-button" in driver.expressions[4]
    assert '"hello world"' in driver.expressions[4]


@pytest.mark.asyncio
async def test_retry_requests_a_new_audio_source():
    driver = FakeDriver(
        [
            probe(),
            True,
            probe("https://example.test/one.mp3"),
            audio_payload(b"one"),
            True,
            probe("https://example.test/one.mp3"),
            True,
            probe("https://example.test/two.mp3"),
            audio_payload(b"two"),
            True,
        ]
    )

    class TwoTexts:
        def __init__(self):
            self.calls = 0
            self.last_confidence = None

        async def transcribe(self, audio, *, language=None):
            self.calls += 1
            return "one" if self.calls == 1 else "two"

    async def detect():
        answers = sum("input.value =" in expression for expression in driver.expressions)
        return SOLVED if answers >= 2 else NEEDS_HUMAN

    result = await solve_recaptcha_audio(
        detect,
        driver=driver,
        transcriber=TwoTexts(),
        max_rounds=2,
        sleep=no_sleep,
        clock=advancing_clock(),
        verify_timeout=5.0,
    )

    answers = [expression for expression in driver.expressions if "input.value =" in expression]
    assert result["state"] == "solved"
    assert result["rounds"] == 2
    assert len(answers) == 2
    assert '"one"' in answers[0]
    assert '"two"' in answers[1]


@pytest.mark.asyncio
async def test_stale_clip_without_a_button_is_reused():
    driver = FakeDriver(
        [
            probe(),
            True,
            probe("https://example.test/one.mp3"),
            audio_payload(b"one"),
            True,
            False,
            probe("https://example.test/one.mp3", button=False),
            audio_payload(b"one"),
            True,
        ]
    )

    async def detect():
        answers = sum("input.value =" in expression for expression in driver.expressions)
        return SOLVED if answers >= 2 else NEEDS_HUMAN

    result = await solve_recaptcha_audio(
        detect,
        driver=driver,
        transcriber=FakeTranscriber("one"),
        max_rounds=2,
        sleep=no_sleep,
        clock=advancing_clock(),
        verify_timeout=5.0,
    )

    answers = [expression for expression in driver.expressions if "input.value =" in expression]
    assert result["state"] == "solved"
    assert len(answers) == 2


@pytest.mark.asyncio
async def test_empty_transcript_never_submits_an_answer():
    driver = FakeDriver(one_round_responses()[:4])
    transcriber = FakeTranscriber(" ,.! ")

    result = await solve_recaptcha_audio(
        detect_sequence([NEEDS_HUMAN]),
        driver=driver,
        transcriber=transcriber,
        max_rounds=1,
        sleep=no_sleep,
        clock=advancing_clock(),
    )

    assert result["error"]["code"] == "captcha_audio_transcription_empty"
    assert result["phase"] == "failed"
    assert len(driver.expressions) == 4
    assert all("input.value =" not in expression for expression in driver.expressions)


@pytest.mark.asyncio
async def test_missing_frame_returns_typed_error():
    driver = FakeDriver([CaptchaAudioError("captcha_audio_frame_missing", "no frame")])

    result = await solve_recaptcha_audio(detect_sequence([NEEDS_HUMAN]), driver=driver)

    assert result["error"]["code"] == "captcha_audio_frame_missing"
    assert result["rounds"] == 1


@pytest.mark.asyncio
async def test_frame_without_audio_button_returns_typed_error():
    driver = FakeDriver([probe(button=False)] * 2)

    result = await solve_recaptcha_audio(
        detect_sequence([NEEDS_HUMAN]),
        driver=driver,
        max_rounds=1,
        audio_source_timeout=1.0,
        sleep=no_sleep,
        clock=advancing_clock(),
        timeout=100.0,
    )

    assert result["error"]["code"] == "captcha_audio_frame_not_ready"
    assert len(driver.expressions) >= 1


@pytest.mark.asyncio
async def test_solve_uses_the_driver_language():
    class LanguageDriver(FakeDriver):
        def resolve_audio_language(self):
            return "fr"

    driver = LanguageDriver(one_round_responses())
    transcriber = FakeTranscriber("Bonjour")

    result = await solve_recaptcha_audio(
        detect_sequence([NEEDS_HUMAN, SOLVED]),
        driver=driver,
        transcriber=transcriber,
        sleep=no_sleep,
        clock=advancing_clock(),
        verify_timeout=5.0,
    )

    assert result["state"] == "solved"
    assert transcriber.language == "fr"


LOW_CONFIDENCE = TranscriptConfidence(avg_logprob=-2.0, no_speech_prob=0.1, segments=1)
HIGH_CONFIDENCE = TranscriptConfidence(avg_logprob=-0.2, no_speech_prob=0.1, segments=1)


class LanguageDriver(FakeDriver):
    def __init__(self, responses, language="de"):
        super().__init__(responses)
        self.language = language

    def resolve_audio_language(self):
        return self.language


class LanguageTranscriber:
    def __init__(self, results):
        self.results = results
        self.languages = []
        self.last_confidence = None

    async def transcribe(self, audio, *, language=None):
        self.languages.append(language)
        text, confidence = self.results[language]
        self.last_confidence = confidence
        return text


@pytest.mark.asyncio
async def test_empty_transcript_retries_with_english(monkeypatch):
    monkeypatch.delenv("OPENBROWSER_CAPTCHA_AUDIO_ENGLISH_FALLBACK", raising=False)
    driver = LanguageDriver(one_round_responses())
    transcriber = LanguageTranscriber({"de": ("", HIGH_CONFIDENCE), "en": ("hello", HIGH_CONFIDENCE)})

    result = await solve_recaptcha_audio(
        detect_sequence([NEEDS_HUMAN, SOLVED]),
        driver=driver,
        transcriber=transcriber,
        max_rounds=1,
        sleep=no_sleep,
        clock=advancing_clock(),
        verify_timeout=5.0,
    )

    assert result["state"] == "solved"
    assert transcriber.languages == ["de", "en"]
    assert any('input.value = "hello"' in expression for expression in driver.expressions)


@pytest.mark.asyncio
async def test_english_fallback_can_be_disabled(monkeypatch):
    monkeypatch.setenv("OPENBROWSER_CAPTCHA_AUDIO_ENGLISH_FALLBACK", "false")
    driver = LanguageDriver(one_round_responses()[:4])
    transcriber = LanguageTranscriber({"de": ("", HIGH_CONFIDENCE), "en": ("hello", HIGH_CONFIDENCE)})

    result = await solve_recaptcha_audio(
        detect_sequence([NEEDS_HUMAN]),
        driver=driver,
        transcriber=transcriber,
        max_rounds=1,
        sleep=no_sleep,
        clock=advancing_clock(),
        verify_timeout=5.0,
    )

    assert result["error"]["code"] == "captcha_audio_transcription_empty"
    assert transcriber.languages == ["de"]


@pytest.mark.asyncio
async def test_good_non_english_transcript_does_not_retry_english(monkeypatch):
    monkeypatch.delenv("OPENBROWSER_CAPTCHA_AUDIO_ENGLISH_FALLBACK", raising=False)
    driver = LanguageDriver(one_round_responses())
    transcriber = LanguageTranscriber({"de": ("hallo", HIGH_CONFIDENCE), "en": ("hello", HIGH_CONFIDENCE)})

    result = await solve_recaptcha_audio(
        detect_sequence([NEEDS_HUMAN, SOLVED]),
        driver=driver,
        transcriber=transcriber,
        sleep=no_sleep,
        clock=advancing_clock(),
        verify_timeout=5.0,
    )

    assert result["state"] == "solved"
    assert transcriber.languages == ["de"]
    assert any('input.value = "hallo"' in expression for expression in driver.expressions)


@pytest.mark.asyncio
async def test_low_confidence_transcript_retries_with_english(monkeypatch):
    monkeypatch.setenv("OPENBROWSER_CAPTCHA_AUDIO_CONFIDENCE_GATE", "1")
    monkeypatch.delenv("OPENBROWSER_CAPTCHA_AUDIO_ENGLISH_FALLBACK", raising=False)
    driver = LanguageDriver(one_round_responses())
    transcriber = LanguageTranscriber({"de": ("hallo", LOW_CONFIDENCE), "en": ("hello", HIGH_CONFIDENCE)})

    result = await solve_recaptcha_audio(
        detect_sequence([NEEDS_HUMAN, SOLVED]),
        driver=driver,
        transcriber=transcriber,
        sleep=no_sleep,
        clock=advancing_clock(),
        verify_timeout=5.0,
    )

    assert result["state"] == "solved"
    assert transcriber.languages == ["de", "en"]
    assert any('input.value = "hello"' in expression for expression in driver.expressions)


@pytest.mark.asyncio
async def test_confidence_is_reported_without_a_gate(monkeypatch):
    monkeypatch.delenv("OPENBROWSER_CAPTCHA_AUDIO_CONFIDENCE_GATE", raising=False)
    driver = FakeDriver(one_round_responses())
    transcriber = FakeTranscriber("Hello", [LOW_CONFIDENCE])

    result = await solve_recaptcha_audio(
        detect_sequence([NEEDS_HUMAN, SOLVED]),
        driver=driver,
        transcriber=transcriber,
        sleep=no_sleep,
        clock=advancing_clock(),
        verify_timeout=5.0,
    )

    assert result["state"] == "solved"
    assert result["confidence"] == {"avg_logprob": -2.0, "no_speech_prob": 0.1, "segments": 1}
    assert sum("input.value =" in expression for expression in driver.expressions) == 1


@pytest.mark.asyncio
async def test_low_confidence_gate_retries_without_submitting(monkeypatch):
    monkeypatch.setenv("OPENBROWSER_CAPTCHA_AUDIO_CONFIDENCE_GATE", "1")
    driver = FakeDriver([*one_round_responses()[:4], False, *one_round_responses()])
    transcriber = FakeTranscriber("Hello", [LOW_CONFIDENCE, HIGH_CONFIDENCE])

    result = await solve_recaptcha_audio(
        detect_sequence([NEEDS_HUMAN, SOLVED]),
        driver=driver,
        transcriber=transcriber,
        max_rounds=2,
        sleep=no_sleep,
        clock=advancing_clock(),
        verify_timeout=5.0,
    )

    assert result["state"] == "solved"
    assert result["rounds"] == 2
    assert transcriber.calls == 2
    assert sum("input.value =" in expression for expression in driver.expressions) == 1


@pytest.mark.asyncio
async def test_low_confidence_gate_exhausts_rounds(monkeypatch):
    monkeypatch.setenv("OPENBROWSER_CAPTCHA_AUDIO_CONFIDENCE_GATE", "1")
    driver = FakeDriver([*one_round_responses()[:4], False, *one_round_responses()[:4]])
    transcriber = FakeTranscriber("Hello", [LOW_CONFIDENCE, LOW_CONFIDENCE])

    result = await solve_recaptcha_audio(
        detect_sequence([NEEDS_HUMAN, SOLVED]),
        driver=driver,
        transcriber=transcriber,
        max_rounds=2,
        sleep=no_sleep,
        clock=advancing_clock(),
        verify_timeout=5.0,
    )

    assert result["phase"] == "failed"
    assert result["error"]["code"] == "captcha_audio_low_confidence"
    assert transcriber.calls == 2
    assert sum("input.value =" in expression for expression in driver.expressions) == 0


def test_confidence_default_threshold_fits_a_live_solve(monkeypatch):
    monkeypatch.delenv("OPENBROWSER_CAPTCHA_AUDIO_MIN_AVG_LOGPROB", raising=False)
    monkeypatch.delenv("OPENBROWSER_CAPTCHA_AUDIO_MAX_NO_SPEECH", raising=False)

    assert not confidence_is_low(TranscriptConfidence(-0.928, 0.191, 1))
    assert not confidence_is_low(TranscriptConfidence(-1.2, 0.2, 1))
    assert confidence_is_low(TranscriptConfidence(-1.6, 0.2, 1))


def test_confidence_thresholds(monkeypatch):
    monkeypatch.setenv("OPENBROWSER_CAPTCHA_AUDIO_MIN_AVG_LOGPROB", "-0.5")
    monkeypatch.setenv("OPENBROWSER_CAPTCHA_AUDIO_MAX_NO_SPEECH", "0.2")

    assert confidence_is_low(TranscriptConfidence(-0.6, 0.1, 1))
    assert not confidence_is_low(TranscriptConfidence(-0.4, 0.1, 1))
    assert confidence_is_low(TranscriptConfidence(-0.1, 0.3, 1))


@pytest.mark.asyncio
async def test_rounds_are_bounded_when_the_challenge_never_settles():
    driver = FakeDriver([*one_round_responses(), False, *one_round_responses()])
    transcriber = FakeTranscriber("answer")

    result = await solve_recaptcha_audio(
        detect_sequence([NEEDS_HUMAN]),
        driver=driver,
        transcriber=transcriber,
        max_rounds=2,
        sleep=no_sleep,
        clock=advancing_clock(),
        verify_timeout=2.0,
    )

    assert result["error"]["code"] == "captcha_audio_rounds_exhausted"
    assert result["rounds"] == 2
    assert transcriber.calls == 2


@pytest.mark.asyncio
async def test_backend_error_returns_typed_error_without_submitting():
    class MissingTranscriber:
        async def transcribe(self, audio, *, language=None):
            raise CaptchaAudioError("captcha_audio_backend_missing", "install openbrowser-ai[captcha-audio]")

    driver = FakeDriver(one_round_responses()[:4])
    result = await solve_recaptcha_audio(
        detect_sequence([NEEDS_HUMAN]),
        driver=driver,
        transcriber=MissingTranscriber(),
        sleep=no_sleep,
        clock=advancing_clock(),
    )

    assert result["error"]["code"] == "captcha_audio_backend_missing"
    assert all("input.value =" not in expression for expression in driver.expressions)


def test_audio_provider_aliases(monkeypatch):
    assert is_audio_provider("audio")
    assert is_audio_provider("Buster")
    assert is_audio_provider("recaptcha-audio")
    assert not is_audio_provider("2captcha")
    monkeypatch.setenv("OPENBROWSER_CAPTCHA_PROVIDER", "audio")
    assert is_audio_provider()


def test_normalize_transcript_matches_the_challenge_format():
    assert normalize_transcript("Hello, WORLD! 123.") == "hello world 123"
    assert normalize_transcript("  multiple   spaces  ") == "multiple spaces"


def test_normalize_transcript_compacts_numeric_answers():
    assert normalize_transcript("4 2 7 1 9") == "42719"
    assert normalize_transcript("4, 2, 7, 1, 9.") == "42719"
    assert normalize_transcript("one two three") == "123"
    assert normalize_transcript("zero five nine") == "059"
    assert normalize_transcript("oh five nine") == "059"
    assert normalize_transcript("3 4") == "34"
    assert normalize_transcript("4 27") == "427"
    assert normalize_transcript("42719") == "42719"


def test_normalize_transcript_preserves_word_answers():
    assert normalize_transcript("seven") == "seven"
    assert normalize_transcript("hello 7") == "hello 7"
    assert normalize_transcript("the quick brown fox") == "the quick brown fox"
    assert normalize_transcript("river stone") == "river stone"


def test_normalize_transcript_compacts_multilingual_numeric_answers():
    assert normalize_transcript("cuatro dos siete y una nueve") == "42719"
    assert normalize_transcript("um dois três") == "123"
    assert normalize_transcript("vier zwei sieben eins neun") == "42719"
    assert normalize_transcript("zéro cinq neuf") == "059"
    assert normalize_transcript("один два три") == "123"
    assert normalize_transcript("bir iki üç") == "123"
    assert normalize_transcript("một hai ba") == "123"
    assert normalize_transcript("零五九") == "059"
    assert normalize_transcript("ゼロ59") == "059"
    assert normalize_transcript("일 이 삼") == "123"
    assert normalize_transcript("एक दो तीन") == "123"
    assert normalize_transcript("un deux trois") == "123"
    assert normalize_transcript("uno y dos") == "12"


def test_normalize_transcript_preserves_non_latin_words():
    assert normalize_transcript("Привет, мир!") == "привет мир"
    assert normalize_transcript("日本語のテスト") == "日本語のテスト"
    assert normalize_transcript("Merhaba dünya!") == "merhaba dünya"
    assert normalize_transcript("Xin chào") == "xin chào"
    assert normalize_transcript("안녕하세요") == "안녕하세요"
    assert normalize_transcript("مرحبا بالعالم") == "مرحبا بالعالم"


def test_normalize_transcript_handles_turkish_casefold_artifacts():
    assert normalize_transcript("İyi geceler") == "iyi geceler"
    assert normalize_transcript("i̇yi geceler") == "iyi geceler"
    assert normalize_transcript("sıfır beş") == "05"  # noqa: RUF001
    assert normalize_transcript("dünya") == "dünya"
    assert normalize_transcript("éclair") == "éclair"


def test_normalize_transcript_preserves_single_digit_words_in_any_language():
    assert normalize_transcript("seven") == "seven"
    assert normalize_transcript("uno") == "uno"
    assert normalize_transcript("один") == "один"
    assert normalize_transcript("零") == "零"


def test_normalize_transcript_compacts_concatenated_digit_words():
    assert normalize_transcript("onetwothree") == "123"
    assert normalize_transcript("零五九") == "059"


def test_answer_expression_escapes_quotes_and_newlines():
    answer = 'a"b\nc'
    expression = _answer_expression(answer)
    assert json.dumps(answer) in expression
    assert "#audio-response" in expression
    assert "#recaptcha-verify-button" in expression


class ResettableDriver(FakeDriver):
    def __init__(self, responses):
        super().__init__(responses)
        self.resets = 0
        self.widget_resets = 0
        self.round = 0

    async def reset(self):
        self.resets += 1
        self.round += 1

    async def reset_widget(self):
        self.widget_resets += 1
        return True


@pytest.mark.asyncio
async def test_driver_resets_between_rounds():
    driver = ResettableDriver([*one_round_responses(), False, *one_round_responses()])

    async def detect():
        return NEEDS_HUMAN if driver.round == 0 else SOLVED

    result = await solve_recaptcha_audio(
        detect,
        driver=driver,
        transcriber=FakeTranscriber("answer"),
        max_rounds=2,
        sleep=no_sleep,
        clock=advancing_clock(),
        verify_timeout=2.0,
    )

    assert result["state"] == "solved"
    assert result["rounds"] == 2
    assert driver.resets == 1
    assert driver.widget_resets == 1


@pytest.mark.asyncio
async def test_driver_reset_widget_uses_the_challenge_url_and_standard_api():
    expressions = []

    class Runtime:
        def __init__(self):
            self.calls = 0

        async def evaluate(self, **kwargs):
            expressions.append(kwargs["params"]["expression"])
            self.calls += 1
            if self.calls == 1:
                return {
                    "result": {
                        "value": {
                            "challenge_url": "https://www.google.com/recaptcha/api2/bframe?k=site-key",
                            "url_matches": ["1"],
                            "widgets": [
                                {"id": "0", "sitekey": "other", "source": "config", "order": 0},
                                {"id": "1", "sitekey": "site-key", "source": "config", "order": 1},
                            ],
                            "enterprise": False,
                            "standard_ready": True,
                            "enterprise_ready": False,
                        }
                    }
                }
            return {"result": {"value": True}}

    session = SimpleNamespace(
        session_id="top",
        cdp_client=SimpleNamespace(send=SimpleNamespace(Runtime=Runtime())),
    )

    class Session:
        async def get_or_create_cdp_session(self, focus=True):
            return session

    driver = CdpChallengeDriver(
        Session(),
        sitekey="site-key",
        challenge_url="https://www.google.com/recaptcha/api2/bframe?k=site-key",
    )

    assert await driver.reset_widget() is True
    assert len(expressions) == 2
    assert "challengeUrl" in expressions[0]
    assert "___grecaptcha_cfg" in expressions[0]
    assert '"id":"1"' in expressions[1]
    assert '"api":"standard"' in expressions[1]


@pytest.mark.asyncio
async def test_driver_reset_widget_uses_the_enterprise_api():
    expressions = []

    class Runtime:
        def __init__(self):
            self.calls = 0

        async def evaluate(self, **kwargs):
            expressions.append(kwargs["params"]["expression"])
            self.calls += 1
            if self.calls == 1:
                return {
                    "result": {
                        "value": {
                            "challenge_url": "https://www.google.com/recaptcha/enterprise/bframe?k=site-key",
                            "url_matches": ["2"],
                            "widgets": [],
                            "enterprise": True,
                            "standard_ready": True,
                            "enterprise_ready": True,
                        }
                    }
                }
            return {"result": {"value": True}}

    session = SimpleNamespace(
        session_id="top",
        cdp_client=SimpleNamespace(send=SimpleNamespace(Runtime=Runtime())),
    )

    class Session:
        async def get_or_create_cdp_session(self, focus=True):
            return session

    driver = CdpChallengeDriver(
        Session(),
        sitekey="site-key",
        challenge_url="https://www.google.com/recaptcha/enterprise/bframe?k=site-key",
    )

    assert await driver.reset_widget() is True
    assert len(expressions) == 2
    assert '"id":"2"' in expressions[1]
    assert '"api":"enterprise"' in expressions[1]


@pytest.mark.asyncio
async def test_driver_reset_widget_returns_false_without_a_safe_target():
    expressions = []

    class Runtime:
        async def evaluate(self, **kwargs):
            expressions.append(kwargs["params"]["expression"])
            return {
                "result": {
                    "value": {
                        "challenge_url": "",
                        "url_matches": [],
                        "widgets": [
                            {"id": "0", "sitekey": "one", "source": "dom", "order": 0},
                            {"id": "1", "sitekey": "two", "source": "dom", "order": 1},
                        ],
                        "enterprise": False,
                        "standard_ready": True,
                        "enterprise_ready": False,
                    }
                }
            }

    session = SimpleNamespace(
        session_id="top",
        cdp_client=SimpleNamespace(send=SimpleNamespace(Runtime=Runtime())),
    )

    class Session:
        async def get_or_create_cdp_session(self, focus=True):
            return session

    driver = CdpChallengeDriver(Session(), sitekey="three")

    assert await driver.reset_widget() is False
    assert len(expressions) == 1


@pytest.mark.asyncio
async def test_driver_reset_widget_single_widget_without_id_uses_no_argument_reset():
    expressions = []

    class Runtime:
        def __init__(self):
            self.calls = 0

        async def evaluate(self, **kwargs):
            expressions.append(kwargs["params"]["expression"])
            self.calls += 1
            if self.calls == 1:
                return {
                    "result": {
                        "value": {
                            "challenge_url": "",
                            "url_matches": [],
                            "widgets": [{"id": None, "sitekey": "site-key", "source": "dom", "order": 0}],
                            "enterprise": False,
                            "standard_ready": True,
                            "enterprise_ready": False,
                        }
                    }
                }
            return {"result": {"value": True}}

    session = SimpleNamespace(
        session_id="top",
        cdp_client=SimpleNamespace(send=SimpleNamespace(Runtime=Runtime())),
    )

    class Session:
        async def get_or_create_cdp_session(self, focus=True):
            return session

    driver = CdpChallengeDriver(Session(), sitekey="site-key")

    assert await driver.reset_widget() is True
    assert len(expressions) == 2
    assert '"id":null' in expressions[1]


def test_reset_target_generated_matrix_never_crosses_sitekeys():
    from itertools import product

    def safe(snapshot, sitekey, selector):
        target = selector(snapshot, sitekey)
        if target is None:
            return True
        widgets = snapshot.get("widgets") or []
        url_matches = [str(value) for value in snapshot.get("url_matches") or []]
        if str(target["id"]) in url_matches:
            return True
        if target["id"] is None:
            return len(widgets) == 1
        selected = next(
            (widget for widget in widgets if str(widget.get("id")) == str(target["id"])),
            None,
        )
        if selected is None:
            return False
        if sitekey and str(selected.get("sitekey") or "") not in ("", str(sitekey)):
            return False
        return len(widgets) == 1 or not sitekey or str(selected.get("sitekey")) == str(sitekey)

    def broken(snapshot, sitekey):
        widgets = snapshot.get("widgets") or []
        return {"id": "0", "api": "standard"} if widgets else None

    cases = []
    for count in range(4):
        choices = list(product(("A", "B", None), (None, "0", "1")))
        for widgets in product(choices, repeat=count):
            snapshot = {
                "challenge_url": "",
                "url_matches": [],
                "widgets": [
                    {"id": widget_id, "sitekey": key, "source": "dom", "order": index}
                    for index, (key, widget_id) in enumerate(widgets)
                ],
                "enterprise": False,
                "standard_ready": True,
                "enterprise_ready": False,
            }
            cases.append(snapshot)
            cases.append({**snapshot, "url_matches": ["0"]})
    for snapshot in cases:
        for sitekey in ("A", "B", "C", None):
            assert safe(snapshot, sitekey, _select_reset_target), (snapshot, sitekey)
    assert any(not safe(snapshot, "A", broken) for snapshot in cases)


@pytest.mark.asyncio
async def test_cdp_driver_selects_the_bframe_target_without_focus():
    calls = []
    response = {"result": {"value": "ok"}}

    class Evaluate:
        def __init__(self):
            self.params = None

        async def __call__(self, **kwargs):
            self.params = kwargs
            return response

    evaluate = Evaluate()

    class CreateWorld:
        async def __call__(self, **kwargs):
            return {"executionContextId": 7}

    session = SimpleNamespace(
        session_id="session-1",
        cdp_client=SimpleNamespace(
            send=SimpleNamespace(
                Runtime=SimpleNamespace(evaluate=evaluate),
                Page=SimpleNamespace(createIsolatedWorld=CreateWorld()),
            )
        ),
    )

    class Session:
        async def get_all_frames(self):
            return (
                {
                    "frame-1": {
                        "id": "frame-1",
                        "url": "https://www.google.com/recaptcha/api2/bframe?k=site",
                        "frameTargetId": "target-bframe",
                    }
                },
                {},
            )

        async def get_or_create_cdp_session(self, target_id, focus=True):
            calls.append((target_id, focus))
            return session

    driver = CdpChallengeDriver(Session())
    value = await driver.evaluate("1 + 1")

    assert value == "ok"
    assert calls == [("target-bframe", False)]
    assert evaluate.params["session_id"] == "session-1"
    assert evaluate.params["params"]["returnByValue"] is True
    assert evaluate.params["params"]["contextId"] == 7


@pytest.mark.asyncio
async def test_driver_binds_to_google_origin_and_sitekey():
    calls = []

    class Evaluate:
        async def __call__(self, **kwargs):
            return {"result": {"value": "ok"}}

    class CreateWorld:
        async def __call__(self, **kwargs):
            return {"executionContextId": 7}

    session = SimpleNamespace(
        session_id="session-1",
        cdp_client=SimpleNamespace(
            send=SimpleNamespace(
                Runtime=SimpleNamespace(evaluate=Evaluate()),
                Page=SimpleNamespace(createIsolatedWorld=CreateWorld()),
            )
        ),
    )

    class Session:
        async def get_all_frames(self):
            return (
                {
                    "foreign": {
                        "id": "foreign",
                        "url": "https://evil.example/recaptcha/api2/bframe?k=site",
                        "frameTargetId": "foreign-target",
                    },
                    "right": {
                        "id": "right",
                        "url": "https://www.google.com/recaptcha/api2/bframe?k=site",
                        "frameTargetId": "right-target",
                    },
                },
                {},
            )

        async def get_or_create_cdp_session(self, target_id, focus=True):
            calls.append((target_id, focus))
            return session

    driver = CdpChallengeDriver(Session(), sitekey="site")

    assert await driver.evaluate("1 + 1") == "ok"
    assert calls == [("right-target", False)]


@pytest.mark.parametrize(
    ("raw", "expected"),
    [("en", "en"), ("pt-BR", "pt"), ("fr_FR", "fr"), ("zh-Hans-CN", "zh"), ("123", "en"), ("", "en")],
)
def test_normalize_language(raw, expected):
    assert normalize_language(raw) == expected


@pytest.mark.asyncio
async def test_driver_reads_the_challenge_language():
    class Evaluate:
        async def __call__(self, **kwargs):
            return {"result": {"value": "ok"}}

    class CreateWorld:
        async def __call__(self, **kwargs):
            return {"executionContextId": 7}

    session = SimpleNamespace(
        session_id="session-1",
        cdp_client=SimpleNamespace(
            send=SimpleNamespace(
                Runtime=SimpleNamespace(evaluate=Evaluate()),
                Page=SimpleNamespace(createIsolatedWorld=CreateWorld()),
            )
        ),
    )

    class Session:
        async def get_all_frames(self):
            return (
                {
                    "frame": {
                        "id": "frame",
                        "url": "https://www.google.com/recaptcha/api2/bframe?k=site&hl=pt-BR",
                        "frameTargetId": "target",
                    }
                },
                {},
            )

        async def get_or_create_cdp_session(self, target_id, focus=True):
            return session

    driver = CdpChallengeDriver(Session(), sitekey="site")

    assert await driver.evaluate("1 + 1") == "ok"
    assert driver.resolve_audio_language() == "pt"


def test_audio_language_env_override(monkeypatch):
    class Session:
        pass

    driver = CdpChallengeDriver(Session())
    driver.language = "fr"
    monkeypatch.setenv("OPENBROWSER_CAPTCHA_AUDIO_LANGUAGE", "de-AT")

    assert driver.resolve_audio_language() == "de"


@pytest.mark.parametrize(
    ("url", "expected"),
    [
        (
            "https://www.google.com/recaptcha/api2/bframe?k=site&hl=de&v=1",
            "https://www.google.com/recaptcha/api2/bframe?k=site&hl=en&v=1",
        ),
        (
            "https://www.google.com/recaptcha/enterprise/bframe?k=site",
            "https://www.google.com/recaptcha/enterprise/bframe?k=site&hl=en",
        ),
    ],
)
def test_with_query_language_preserves_other_parameters(url, expected):
    assert _with_query_language(url, "en") == expected


@pytest.mark.asyncio
async def test_driver_force_language_navigates_the_challenge_frame():
    state = {"url": "https://www.google.com/recaptcha/api2/bframe?k=site&hl=de"}
    expressions = []

    class Evaluate:
        async def __call__(self, **kwargs):
            expressions.append(kwargs["params"]["expression"])
            if "location.replace" in kwargs["params"]["expression"]:
                state["url"] = "https://www.google.com/recaptcha/api2/bframe?k=site&hl=en"
            return {"result": {"value": True}}

    class CreateWorld:
        async def __call__(self, **kwargs):
            return {"executionContextId": 7}

    session = SimpleNamespace(
        session_id="session-1",
        cdp_client=SimpleNamespace(
            send=SimpleNamespace(
                Runtime=SimpleNamespace(evaluate=Evaluate()),
                Page=SimpleNamespace(createIsolatedWorld=CreateWorld()),
            )
        ),
    )

    class Session:
        async def get_all_frames(self):
            return (
                {
                    "frame": {
                        "id": "frame",
                        "url": state["url"],
                        "frameTargetId": "target",
                    }
                },
                {},
            )

        async def get_or_create_cdp_session(self, target_id, focus=True):
            return session

    driver = CdpChallengeDriver(Session(), sitekey="site")

    result = await driver.force_language("en")

    assert result["forced"] is True
    assert result["reason"] == "navigated"
    assert result["from"] == "de"
    assert result["to"] == "en"
    assert "hl=en" in result["frame_url"]
    assert any("location.replace" in expression for expression in expressions)


@pytest.mark.asyncio
async def test_driver_force_language_survives_a_destroyed_old_context():
    state = {"url": "https://www.google.com/recaptcha/api2/bframe?k=site&hl=de"}

    class Evaluate:
        async def __call__(self, **kwargs):
            state["url"] = "https://www.google.com/recaptcha/api2/bframe?k=site&hl=en"
            raise CaptchaAudioError("captcha_audio_frame_error", "context destroyed")

    class CreateWorld:
        async def __call__(self, **kwargs):
            return {"executionContextId": 7}

    session = SimpleNamespace(
        session_id="session-1",
        cdp_client=SimpleNamespace(
            send=SimpleNamespace(
                Runtime=SimpleNamespace(evaluate=Evaluate()),
                Page=SimpleNamespace(createIsolatedWorld=CreateWorld()),
            )
        ),
    )

    class Session:
        async def get_all_frames(self):
            return (
                {
                    "frame": {
                        "id": "frame",
                        "url": state["url"],
                        "frameTargetId": "target",
                    }
                },
                {},
            )

        async def get_or_create_cdp_session(self, target_id, focus=True):
            return session

    driver = CdpChallengeDriver(Session(), sitekey="site")

    result = await driver.force_language("en")

    assert result["forced"] is True
    assert result["reason"] == "navigated"
    assert "hl=en" in result["frame_url"]


@pytest.mark.asyncio
async def test_driver_force_language_keeps_an_english_frame():
    class Session:
        async def get_all_frames(self):
            return (
                {
                    "frame": {
                        "id": "frame",
                        "url": "https://www.google.com/recaptcha/api2/bframe?k=site&hl=en",
                        "frameTargetId": "target",
                    }
                },
                {},
            )

    driver = CdpChallengeDriver(Session(), sitekey="site")

    result = await driver.force_language("en")

    assert result["forced"] is False
    assert result["reason"] == "already"
    assert result["to"] == "en"


@pytest.mark.asyncio
async def test_solve_reports_the_audio_mute_state():
    driver = FakeDriver(one_round_responses())
    transcriber = FakeTranscriber("hello world")

    result = await solve_recaptcha_audio(
        detect_sequence([NEEDS_HUMAN, NEEDS_HUMAN, SOLVED]),
        driver=driver,
        transcriber=transcriber,
        max_rounds=1,
        audio_source_timeout=1.0,
        timeout=10.0,
    )

    assert result["mute_state"] == {
        "armed": True,
        "playing": True,
        "ended": False,
        "fallback": False,
        "muted": True,
    }


@pytest.mark.asyncio
async def test_solve_forces_english_when_enabled(monkeypatch):
    monkeypatch.setenv("OPENBROWSER_CAPTCHA_AUDIO_FORCE_ENGLISH", "1")
    driver = FakeDriver(one_round_responses())
    transcriber = FakeTranscriber("hello world")

    result = await solve_recaptcha_audio(
        detect_sequence([NEEDS_HUMAN, NEEDS_HUMAN, SOLVED]),
        driver=driver,
        transcriber=transcriber,
        max_rounds=1,
        audio_source_timeout=1.0,
        timeout=10.0,
    )

    assert driver.force_calls == ["en"]
    assert transcriber.language == "en"
    assert result["language"]["forced"] is True
    assert result["language"]["to"] == "en"


@pytest.mark.asyncio
async def test_solve_does_not_force_english_by_default(monkeypatch):
    monkeypatch.delenv("OPENBROWSER_CAPTCHA_AUDIO_FORCE_ENGLISH", raising=False)
    driver = FakeDriver(one_round_responses())
    transcriber = FakeTranscriber("hello world")

    result = await solve_recaptcha_audio(
        detect_sequence([NEEDS_HUMAN, NEEDS_HUMAN, SOLVED]),
        driver=driver,
        transcriber=transcriber,
        max_rounds=1,
        audio_source_timeout=1.0,
        timeout=10.0,
    )

    assert driver.force_calls == []
    assert "language" not in result


@pytest.mark.asyncio
async def test_driver_clicks_the_anchor_to_open_the_challenge():
    state = {"opened": False}
    expressions = []
    sessions = []

    class Evaluate:
        async def __call__(self, **kwargs):
            expressions.append(kwargs["params"]["expression"])
            state["opened"] = True
            return {"result": {"value": True}}

    class CreateWorld:
        async def __call__(self, **kwargs):
            return {"executionContextId": 7}

    session = SimpleNamespace(
        session_id="session-1",
        cdp_client=SimpleNamespace(
            send=SimpleNamespace(
                Runtime=SimpleNamespace(evaluate=Evaluate()),
                Page=SimpleNamespace(createIsolatedWorld=CreateWorld()),
            )
        ),
    )

    class Session:
        async def get_all_frames(self):
            frames = {
                "anchor": {
                    "id": "anchor-frame",
                    "url": "https://www.google.com/recaptcha/api2/anchor?k=site",
                    "frameTargetId": "target-anchor",
                }
            }
            if state["opened"]:
                frames["bframe"] = {
                    "id": "bframe",
                    "url": "https://www.google.com/recaptcha/api2/bframe?k=site",
                    "frameTargetId": "target-bframe",
                }
            return frames, {}

        async def get_or_create_cdp_session(self, target_id, focus=True):
            sessions.append(target_id)
            return session

    driver = CdpChallengeDriver(Session(), sitekey="site")

    assert await driver.evaluate("1 + 1") is True
    assert sessions == ["target-anchor", "target-bframe"]
    assert any("#recaptcha-anchor" in expression for expression in expressions)


@pytest.mark.asyncio
async def test_trusted_click_walks_enterprise_frame_chain_and_sitekey():
    offsets = {
        "https://example.test/wrapper": {"x": 10, "y": 20},
        "www.google.com/recaptcha/enterprise/anchor": {"x": 30, "y": 40},
        "www.google.com/recaptcha/enterprise/bframe": {"x": 50, "y": 60},
    }
    expressions = []
    contexts = []
    mouse_events = []
    targets = []

    class Runtime:
        async def evaluate(self, **kwargs):
            expression = kwargs["params"]["expression"]
            expressions.append(expression)
            contexts.append(kwargs["params"].get("contextId"))
            if "#recaptcha-verify-button" in expression:
                return {"result": {"value": {"x": 5, "y": 6}}}
            for marker, offset in offsets.items():
                if marker in expression:
                    return {"result": {"value": offset}}
            raise AssertionError(f"unexpected expression: {expression}")

    class Page:
        async def createIsolatedWorld(self, **kwargs):
            return {"executionContextId": 20 + len(contexts)}

    class Input:
        async def dispatchMouseEvent(self, **kwargs):
            mouse_events.append(kwargs["params"])

    def session(target):
        return SimpleNamespace(
            session_id=f"session-{target}",
            cdp_client=SimpleNamespace(
                send=SimpleNamespace(
                    Runtime=Runtime(),
                    Page=Page(),
                    Input=Input(),
                )
            ),
        )

    top = session("top")
    sessions = {
        "target-top": top,
        "target-wrapper": session("wrapper"),
        "target-anchor": session("anchor"),
        "target-bframe": session("bframe"),
    }

    class Session:
        async def get_all_frames(self):
            return (
                {
                    "root": {
                        "id": "root",
                        "url": "https://example.test/",
                        "frameTargetId": "target-top",
                    },
                    "wrapper-frame": {
                        "id": "wrapper-frame",
                        "url": "https://example.test/wrapper",
                        "frameTargetId": "target-wrapper",
                        "parentFrameId": "root",
                    },
                    "anchor-frame": {
                        "id": "anchor-frame",
                        "url": "https://www.google.com/recaptcha/enterprise/anchor?k=site-a",
                        "frameTargetId": "target-anchor",
                        "parentFrameId": "wrapper-frame",
                    },
                    "bframe": {
                        "id": "bframe",
                        "url": "https://www.google.com/recaptcha/enterprise/bframe?k=site-a",
                        "frameTargetId": "target-bframe",
                        "parentFrameId": "anchor-frame",
                    },
                },
                {},
            )

        async def get_or_create_cdp_session(self, target_id=None, focus=True):
            if target_id is None:
                return top
            targets.append(target_id)
            return sessions[target_id]

    driver = CdpChallengeDriver(Session(), sitekey="site-a")
    assert await driver._trusted_click_frame("bframe", "#recaptcha-verify-button") is True

    assert targets == ["target-top", "target-wrapper", "target-anchor", "target-bframe"]
    pressed = next(event for event in mouse_events if event["type"] == "mousePressed")
    assert pressed["x"] == 95
    assert pressed["y"] == 126
    assert contexts == [None, 21, 22, 23]
    assert any("enterprise/anchor" in expression and '"sitekey": "site-a"' in expression for expression in expressions)
    assert any("enterprise/bframe" in expression and '"sitekey": "site-a"' in expression for expression in expressions)


def test_frame_marker_recognizes_enterprise_and_api2_urls():
    driver = CdpChallengeDriver(SimpleNamespace())
    assert (
        driver._frame_marker("https://www.google.com/recaptcha/enterprise/anchor?k=a") == "/recaptcha/enterprise/anchor"
    )
    assert driver._frame_marker("https://www.google.com/recaptcha/api2/bframe?k=b") == "/recaptcha/api2/bframe"


@pytest.mark.asyncio
async def test_click_play_uses_trusted_click_and_mutes_audio(monkeypatch):
    expressions = []
    selectors = []

    class Driver(CdpChallengeDriver):
        def __init__(self):
            super().__init__(object())

        async def evaluate(self, expression):
            expressions.append(expression)
            if "has_play_button" in expression:
                return {"has_play_button": True, "audio_src": ""}
            return True

        async def _trusted_click_cross_origin(self, selector):
            selectors.append(selector)
            return True

    from openbrowser.browser import captcha_audio

    monkeypatch.setattr(captcha_audio, "AUDIO_MUTE_FALLBACK_MS", 25)
    driver = Driver()

    assert await driver.click_play_if_available() is True
    assert selectors == [".rc-audiochallenge-play-button > button"]
    assert any("audio.muted = true" in expression for expression in expressions)
    assert any("addEventListener('playing'" in expression for expression in expressions)
    assert any("addEventListener('ended'" in expression for expression in expressions)
    assert any("setTimeout" in expression and "25" in expression for expression in expressions)
    assert not any("button.click()" in expression for expression in expressions)


@pytest.mark.asyncio
async def test_driver_audio_mute_state_reads_the_frame_hook():
    class Driver(CdpChallengeDriver):
        def __init__(self):
            super().__init__(object())

        async def evaluate(self, expression):
            assert "__openbrowserAudioMute" in expression
            return {
                "armed": True,
                "playing": True,
                "ended": False,
                "fallback": False,
                "muted": True,
            }

    driver = Driver()

    assert await driver.audio_mute_state() == {
        "armed": True,
        "playing": True,
        "ended": False,
        "fallback": False,
        "muted": True,
    }


@pytest.mark.asyncio
async def test_driver_audio_mute_state_returns_none_after_frame_loss():
    class Driver(CdpChallengeDriver):
        def __init__(self):
            super().__init__(object())

        async def evaluate(self, expression):
            raise CaptchaAudioError("captcha_audio_frame_error", "gone")

    driver = Driver()

    assert await driver.audio_mute_state() is None


@pytest.mark.asyncio
async def test_click_play_is_skipped_without_a_play_button():
    class Driver(CdpChallengeDriver):
        def __init__(self):
            super().__init__(object())

        async def evaluate(self, expression):
            return {"has_play_button": False}

        async def _trusted_click_cross_origin(self, selector):
            raise AssertionError("trusted click must not run without a play button")

    driver = Driver()

    assert await driver.click_play_if_available() is False


@pytest.mark.asyncio
async def test_click_play_falls_back_to_javascript_after_trusted_failure():
    expressions = []

    class Driver(CdpChallengeDriver):
        def __init__(self):
            super().__init__(object())

        async def evaluate(self, expression):
            expressions.append(expression)
            if "has_play_button" in expression:
                return {"has_play_button": True}
            return True

        async def _trusted_click_cross_origin(self, selector):
            return False

    driver = Driver()

    assert await driver.click_play_if_available() is True
    assert any("button.click()" in expression for expression in expressions)


@pytest.mark.asyncio
async def test_click_audio_calls_the_play_step_after_a_trusted_audio_click():
    selectors = []

    class Driver(CdpChallengeDriver):
        def __init__(self):
            super().__init__(object())
            self.play_calls = 0

        async def evaluate(self, expression):
            return True

        async def _trusted_click_cross_origin(self, selector):
            selectors.append(selector)
            return True

        async def click_play_if_available(self):
            self.play_calls += 1
            return True

    driver = Driver()

    assert await driver.click_audio() is True
    assert selectors == ["#recaptcha-audio-button"]
    assert driver.play_calls == 1


@pytest.mark.asyncio
async def test_submit_answer_fills_then_trusted_clicks_verify():
    expressions = []
    selectors = []

    class Driver(CdpChallengeDriver):
        def __init__(self):
            super().__init__(object())

        async def evaluate(self, expression):
            expressions.append(expression)
            return True

        async def _trusted_click_cross_origin(self, selector):
            selectors.append(selector)
            return True

    driver = Driver()

    assert await driver.submit_answer("hello") is True
    assert any('input.value = "hello"' in expression for expression in expressions)
    assert selectors == ["#recaptcha-verify-button"]
    assert not any("verify.click()" in expression for expression in expressions)


@pytest.mark.asyncio
async def test_submit_answer_types_with_trusted_cdp_input():
    expressions = []
    insert_text = AsyncMock()
    session = SimpleNamespace(
        session_id="frame-session",
        cdp_client=SimpleNamespace(
            send=SimpleNamespace(
                Input=SimpleNamespace(insertText=insert_text),
            )
        ),
    )

    class Driver(CdpChallengeDriver):
        def __init__(self):
            super().__init__(object())
            self._session = session

        async def evaluate(self, expression):
            expressions.append(expression)
            return True

        async def _trusted_click_cross_origin(self, selector):
            return True

    driver = Driver()

    assert await driver.submit_answer("hello") is True
    insert_text.assert_awaited_once_with(
        params={"text": "hello"},
        session_id="frame-session",
    )
    assert any('input.value !== "hello"' in expression for expression in expressions)
    assert not any('input.value = "hello"' in expression for expression in expressions)


@pytest.mark.asyncio
async def test_submit_answer_falls_back_when_trusted_typing_does_not_match():
    expressions = []
    insert_text = AsyncMock()
    session = SimpleNamespace(
        session_id="frame-session",
        cdp_client=SimpleNamespace(
            send=SimpleNamespace(
                Input=SimpleNamespace(insertText=insert_text),
            )
        ),
    )

    class Driver(CdpChallengeDriver):
        def __init__(self):
            super().__init__(object())
            self._session = session

        async def evaluate(self, expression):
            expressions.append(expression)
            return "input.value !==" not in expression

        async def _trusted_click_cross_origin(self, selector):
            return True

    driver = Driver()

    assert await driver.submit_answer("hello") is True
    insert_text.assert_awaited_once_with(
        params={"text": "hello"},
        session_id="frame-session",
    )
    assert any('input.value = "hello"' in expression for expression in expressions)


@pytest.mark.asyncio
async def test_submit_answer_types_each_character_with_trusted_cdp_keys(monkeypatch):
    monkeypatch.delenv(captcha_audio.CAPTCHA_TYPING_MODE_ENV, raising=False)
    dispatch_key_event = AsyncMock()
    insert_text = AsyncMock()
    session = SimpleNamespace(
        session_id="frame-session",
        cdp_client=SimpleNamespace(
            send=SimpleNamespace(
                Input=SimpleNamespace(dispatchKeyEvent=dispatch_key_event, insertText=insert_text),
            )
        ),
    )

    class Driver(CdpChallengeDriver):
        def __init__(self):
            super().__init__(object())
            self._session = session

        async def evaluate(self, expression):
            return True

        async def _trusted_click_cross_origin(self, selector):
            return True

    driver = Driver()
    uniform_calls = []

    def fake_uniform(low, high):
        uniform_calls.append((low, high))
        return low

    monkeypatch.setattr(captcha_audio.random, "uniform", fake_uniform)

    assert await driver.submit_answer("hi") is True
    insert_text.assert_not_awaited()
    assert uniform_calls == [(0.002, 0.008)]
    calls = dispatch_key_event.await_args_list
    assert len(calls) == 4
    assert calls[0].kwargs["params"] == {
        "type": "keyDown",
        "text": "h",
        "unmodifiedText": "h",
        "key": "h",
        "code": "KeyH",
        "windowsVirtualKeyCode": 72,
        "nativeVirtualKeyCode": 72,
    }
    assert calls[1].kwargs["params"] == {
        "type": "keyUp",
        "key": "h",
        "code": "KeyH",
        "windowsVirtualKeyCode": 72,
        "nativeVirtualKeyCode": 72,
    }
    assert calls[2].kwargs["params"]["text"] == "i"
    assert calls[3].kwargs["params"]["type"] == "keyUp"
    assert all(call.kwargs["session_id"] == "frame-session" for call in calls)


@pytest.mark.asyncio
async def test_trusted_key_typing_falls_back_when_dispatch_raises(monkeypatch):
    monkeypatch.delenv(captcha_audio.CAPTCHA_TYPING_MODE_ENV, raising=False)
    dispatch_key_event = AsyncMock(side_effect=RuntimeError("dispatch failed"))
    insert_text = AsyncMock()
    session = SimpleNamespace(
        session_id="frame-session",
        cdp_client=SimpleNamespace(
            send=SimpleNamespace(
                Input=SimpleNamespace(dispatchKeyEvent=dispatch_key_event, insertText=insert_text),
            )
        ),
    )

    class Driver(CdpChallengeDriver):
        def __init__(self):
            super().__init__(object())
            self._session = session

        async def evaluate(self, expression):
            return True

        async def _trusted_click_cross_origin(self, selector):
            return True

    driver = Driver()

    assert await driver.submit_answer("hi") is True
    insert_text.assert_awaited_once_with(params={"text": "hi"}, session_id="frame-session")


@pytest.mark.asyncio
async def test_trusted_key_typing_falls_back_for_unsupported_characters(monkeypatch):
    monkeypatch.delenv(captcha_audio.CAPTCHA_TYPING_MODE_ENV, raising=False)
    dispatch_key_event = AsyncMock()
    insert_text = AsyncMock()
    session = SimpleNamespace(
        session_id="frame-session",
        cdp_client=SimpleNamespace(
            send=SimpleNamespace(
                Input=SimpleNamespace(dispatchKeyEvent=dispatch_key_event, insertText=insert_text),
            )
        ),
    )

    class Driver(CdpChallengeDriver):
        def __init__(self):
            super().__init__(object())
            self._session = session

        async def evaluate(self, expression):
            return True

        async def _trusted_click_cross_origin(self, selector):
            return True

    driver = Driver()

    assert await driver.submit_answer("a-b") is True
    dispatch_key_event.assert_not_awaited()
    insert_text.assert_awaited_once_with(params={"text": "a-b"}, session_id="frame-session")


@pytest.mark.asyncio
async def test_typing_mode_insert_skips_key_events(monkeypatch):
    monkeypatch.setenv(captcha_audio.CAPTCHA_TYPING_MODE_ENV, "insert")
    dispatch_key_event = AsyncMock()
    insert_text = AsyncMock()
    session = SimpleNamespace(
        session_id="frame-session",
        cdp_client=SimpleNamespace(
            send=SimpleNamespace(
                Input=SimpleNamespace(dispatchKeyEvent=dispatch_key_event, insertText=insert_text),
            )
        ),
    )

    class Driver(CdpChallengeDriver):
        def __init__(self):
            super().__init__(object())
            self._session = session

        async def evaluate(self, expression):
            return True

        async def _trusted_click_cross_origin(self, selector):
            return True

    driver = Driver()

    assert await driver.submit_answer("hello") is True
    dispatch_key_event.assert_not_awaited()
    insert_text.assert_awaited_once_with(params={"text": "hello"}, session_id="frame-session")


def test_answer_key_event_params_maps_supported_characters():
    assert _answer_key_event_params("a") == {
        "key": "a",
        "code": "KeyA",
        "windowsVirtualKeyCode": 65,
        "nativeVirtualKeyCode": 65,
    }
    assert _answer_key_event_params("z") == {
        "key": "z",
        "code": "KeyZ",
        "windowsVirtualKeyCode": 90,
        "nativeVirtualKeyCode": 90,
    }
    assert _answer_key_event_params("7") == {
        "key": "7",
        "code": "Digit7",
        "windowsVirtualKeyCode": 55,
        "nativeVirtualKeyCode": 55,
    }
    assert _answer_key_event_params(" ") == {
        "key": " ",
        "code": "Space",
        "windowsVirtualKeyCode": 32,
        "nativeVirtualKeyCode": 32,
    }


@pytest.mark.parametrize("character", ["A", "-", "", "ab"])
def test_answer_key_event_params_rejects_unsupported_characters(character):
    assert _answer_key_event_params(character) is None


@pytest.mark.asyncio
async def test_submit_answer_falls_back_to_javascript_click():
    expressions = []

    class Driver(CdpChallengeDriver):
        def __init__(self):
            super().__init__(object())

        async def evaluate(self, expression):
            expressions.append(expression)
            return True

        async def _trusted_click_cross_origin(self, selector):
            return False

    driver = Driver()

    assert await driver.submit_answer("hello") is True
    assert any("verify.click()" in expression for expression in expressions)


@pytest.mark.asyncio
async def test_submit_answer_trusts_a_trusted_click_when_the_token_appears():
    expressions = []

    class Driver(CdpChallengeDriver):
        def __init__(self):
            super().__init__(object())
            self.tokens = ["local-token"]

        async def evaluate(self, expression):
            expressions.append(expression)
            return True

        async def _trusted_click_cross_origin(self, selector):
            return True

        async def _response_token(self):
            return self.tokens.pop(0) if self.tokens else ""

    driver = Driver()

    assert await driver.submit_answer("hello") is True
    assert not any("verify.click()" in expression for expression in expressions)


@pytest.mark.asyncio
async def test_submit_answer_falls_back_when_the_trusted_click_leaves_no_token(monkeypatch):
    expressions = []

    async def no_sleep(_seconds):
        return None

    monkeypatch.setattr(captcha_audio.asyncio, "sleep", no_sleep)

    class Driver(CdpChallengeDriver):
        def __init__(self):
            super().__init__(object())

        async def evaluate(self, expression):
            expressions.append(expression)
            return True

        async def _trusted_click_cross_origin(self, selector):
            return True

        async def _response_token(self):
            return ""

    driver = Driver()

    assert await driver.submit_answer("hello") is True
    assert any("verify.click()" in expression for expression in expressions)


@pytest.mark.asyncio
async def test_submit_answer_returns_false_without_an_input():
    selectors = []

    class Driver(CdpChallengeDriver):
        def __init__(self):
            super().__init__(object())

        async def evaluate(self, expression):
            return False

        async def _trusted_click_cross_origin(self, selector):
            selectors.append(selector)
            return True

    driver = Driver()

    assert await driver.submit_answer("hello") is False
    assert selectors == []


@pytest.mark.asyncio
async def test_solve_uses_submit_answer_when_available():
    class SubmitAwareDriver(FakeDriver):
        def __init__(self, responses):
            super().__init__(responses)
            self.submitted = []

        async def submit_answer(self, answer):
            self.submitted.append(answer)
            return True

    driver = SubmitAwareDriver([probe("https://example.test/audio.mp3"), audio_payload()])

    result = await solve_recaptcha_audio(
        detect_sequence([NEEDS_HUMAN, SOLVED]),
        driver=driver,
        transcriber=FakeTranscriber("hello"),
        sleep=no_sleep,
        clock=advancing_clock(),
        verify_timeout=5.0,
    )

    assert result["state"] == "solved"
    assert driver.submitted == ["hello"]
    assert all("input.value =" not in expression for expression in driver.expressions)


@pytest.mark.asyncio
async def test_solve_calls_play_when_the_audio_source_is_already_present():
    class PlayAwareDriver(FakeDriver):
        def __init__(self, responses):
            super().__init__(responses)
            self.play_calls = 0

        async def click_play_if_available(self):
            self.play_calls += 1
            return True

    driver = PlayAwareDriver([probe("https://example.test/audio.mp3"), audio_payload(), True])

    result = await solve_recaptcha_audio(
        detect_sequence([NEEDS_HUMAN, SOLVED]),
        driver=driver,
        transcriber=FakeTranscriber("answer"),
        sleep=no_sleep,
        clock=advancing_clock(),
        verify_timeout=5.0,
    )

    assert result["state"] == "solved"
    assert driver.play_calls == 1


@pytest.mark.asyncio
async def test_driver_retries_once_after_a_stale_frame():
    sessions = []

    class Evaluate:
        def __init__(self):
            self.calls = 0

        async def __call__(self, **kwargs):
            self.calls += 1
            if self.calls == 1:
                raise RuntimeError("Execution context was destroyed")
            return {"result": {"value": "ok"}}

    evaluate = Evaluate()

    class CreateWorld:
        async def __call__(self, **kwargs):
            return {"executionContextId": 7}

    session = SimpleNamespace(
        session_id="session-1",
        cdp_client=SimpleNamespace(
            send=SimpleNamespace(
                Runtime=SimpleNamespace(evaluate=evaluate),
                Page=SimpleNamespace(createIsolatedWorld=CreateWorld()),
            )
        ),
    )

    class Session:
        async def get_all_frames(self):
            return (
                {
                    "frame": {
                        "id": "frame",
                        "url": "https://www.google.com/recaptcha/api2/bframe?k=site",
                        "frameTargetId": "target",
                    }
                },
                {},
            )

        async def get_or_create_cdp_session(self, target_id, focus=True):
            sessions.append(target_id)
            return session

    driver = CdpChallengeDriver(Session(), sitekey="site")

    assert await driver.evaluate("1 + 1") == "ok"
    assert evaluate.calls == 2
    assert sessions == ["target", "target"]


@pytest.mark.asyncio
async def test_driver_rejects_a_mismatched_sitekey():
    class Session:
        async def get_all_frames(self):
            return (
                {
                    "frame": {
                        "id": "frame",
                        "url": "https://www.google.com/recaptcha/api2/bframe?k=one",
                        "frameTargetId": "target",
                    }
                },
                {},
            )

        async def get_or_create_cdp_session(self, target_id, focus=True):
            raise AssertionError("no session should be created")

    driver = CdpChallengeDriver(Session(), sitekey="two")

    with pytest.raises(CaptchaAudioError) as error:
        await driver.evaluate("1 + 1")
    assert error.value.code == "captcha_audio_frame_missing"


@pytest.mark.asyncio
async def test_unexpected_detect_error_returns_typed_error():
    async def detect():
        raise RuntimeError("detector failed")

    result = await solve_recaptcha_audio(detect, driver=FakeDriver([]))

    assert result["state"] == "unknown"
    assert result["provider"] == "audio"
    assert result["phase"] == "failed"
    assert result["error"]["code"] == "captcha_audio_unexpected_error"


@pytest.mark.asyncio
async def test_deadline_blocks_submission_after_slow_transcription():
    driver = FakeDriver(one_round_responses()[:4])
    now = [0.0]

    def clock():
        return now[0]

    class SlowTranscriber:
        async def transcribe(self, audio, *, language=None):
            now[0] = 100.0
            return "answer"

    result = await solve_recaptcha_audio(
        detect_sequence([NEEDS_HUMAN]),
        driver=driver,
        transcriber=SlowTranscriber(),
        timeout=5.0,
        sleep=no_sleep,
        clock=clock,
    )

    assert result["error"]["code"] == "captcha_audio_timeout"
    assert all("input.value =" not in expression for expression in driver.expressions)


@pytest.mark.asyncio
async def test_isolated_world_failure_returns_typed_error():
    class FailWorld:
        async def __call__(self, **kwargs):
            raise RuntimeError("no isolated world")

    class Evaluate:
        async def __call__(self, **kwargs):
            raise AssertionError("evaluate must not run in the default context")

    session = SimpleNamespace(
        session_id="session-1",
        cdp_client=SimpleNamespace(
            send=SimpleNamespace(
                Runtime=SimpleNamespace(evaluate=Evaluate()),
                Page=SimpleNamespace(createIsolatedWorld=FailWorld()),
            )
        ),
    )

    class Session:
        async def get_all_frames(self):
            return (
                {
                    "frame": {
                        "id": "frame",
                        "url": "https://www.google.com/recaptcha/api2/bframe?k=site",
                        "frameTargetId": "target",
                    }
                },
                {},
            )

        async def get_or_create_cdp_session(self, target_id, focus=True):
            return session

    driver = CdpChallengeDriver(Session(), sitekey="site")

    with pytest.raises(CaptchaAudioError) as error:
        await driver.evaluate("1 + 1")
    assert error.value.code == "captcha_audio_frame_error"


def test_non_loopback_allow_hosts_is_rejected():
    with pytest.raises(ValueError):
        CdpChallengeDriver(object(), allow_hosts=frozenset({"example.com"}))


@pytest.mark.asyncio
async def test_automated_query_block_returns_a_typed_error_without_fetching_audio():
    driver = FakeDriver(
        [
            probe(
                button=False,
                body=(
                    "Your computer or network may be sending automated queries. "
                    "To protect our users, we can't process your request right now."
                ),
            )
        ]
    )

    result = await solve_recaptcha_audio(
        detect_sequence([NEEDS_HUMAN]),
        driver=driver,
        sleep=no_sleep,
        clock=advancing_clock(),
        timeout=10.0,
    )

    assert result["error"]["code"] == "captcha_audio_blocked"
    assert result["phase"] == "failed"
    assert len(driver.expressions) == 1


@pytest.mark.asyncio
async def test_automated_query_block_after_opening_audio_is_terminal():
    driver = FakeDriver(
        [
            probe(button=True),
            True,
            probe(button=False, body="automated queries are blocked"),
        ]
    )

    result = await solve_recaptcha_audio(
        detect_sequence([NEEDS_HUMAN]),
        driver=driver,
        sleep=no_sleep,
        clock=advancing_clock(),
        timeout=10.0,
    )

    assert result["error"]["code"] == "captcha_audio_blocked"
    assert len(driver.expressions) == 3
    assert all("input.value =" not in expression for expression in driver.expressions)


@pytest.mark.asyncio
async def test_empty_transcript_retries_with_a_fresh_round():
    driver = ResettableDriver(one_round_responses() * 2)

    class SequencedTranscriber(FakeTranscriber):
        async def transcribe(self, audio, *, language=None):
            self.calls += 1
            self.audio = audio
            self.language = language
            return ["", "answer"][self.calls - 1]

    result = await solve_recaptcha_audio(
        detect_sequence([NEEDS_HUMAN, SOLVED]),
        driver=driver,
        transcriber=SequencedTranscriber(""),
        max_rounds=2,
        sleep=no_sleep,
        clock=advancing_clock(),
        verify_timeout=2.0,
    )

    assert result["state"] == "solved"
    assert result["rounds"] == 2
    assert driver.resets == 1


@pytest.mark.asyncio
async def test_audio_fetch_failure_retries_with_a_fresh_round():
    driver = ResettableDriver(
        [
            probe(),
            True,
            probe("https://example.test/audio.mp3"),
            json.dumps({"error": "empty"}),
            False,
            *one_round_responses(),
        ]
    )

    result = await solve_recaptcha_audio(
        detect_sequence([NEEDS_HUMAN, SOLVED]),
        driver=driver,
        transcriber=FakeTranscriber("answer"),
        max_rounds=2,
        sleep=no_sleep,
        clock=advancing_clock(),
        verify_timeout=2.0,
    )

    assert result["state"] == "solved"
    assert result["rounds"] == 2
    assert driver.resets == 1


@pytest.mark.asyncio
async def test_missing_audio_source_retries_with_reload_then_returns_unavailable():
    class MissingAudioDriver:
        def __init__(self):
            self.expressions = []
            self.resets = 0

        async def evaluate(self, expression):
            self.expressions.append(expression)
            if "recaptcha-reload-button" in expression:
                return False
            if "audio-source" in expression and "JSON.stringify" in expression:
                return probe(button=True)
            return True

        async def reset(self):
            self.resets += 1

    driver = MissingAudioDriver()

    def clock():
        clock.now += 0.2
        return clock.now

    clock.now = 0.0
    result = await solve_recaptcha_audio(
        detect_sequence([NEEDS_HUMAN]),
        driver=driver,
        transcriber=FakeTranscriber("answer"),
        max_rounds=2,
        audio_source_timeout=1.0,
        sleep=no_sleep,
        clock=clock,
        timeout=100.0,
    )

    assert result["error"]["code"] == "captcha_audio_unavailable"
    assert result["rounds"] == 2
    assert driver.resets == 1
    assert any("recaptcha-reload-button" in expression for expression in driver.expressions)
    assert all("input.value =" not in expression for expression in driver.expressions)


@pytest.mark.asyncio
async def test_reset_that_removes_the_frame_reopens_and_solves():
    class ReopeningDriver:
        def __init__(self):
            self.expressions = []
            self.reopened = False
            self.reset_widget_calls = 0
            self.reopen_calls = 0
            self.resets = 0

        async def evaluate(self, expression):
            self.expressions.append(expression)
            if "has_audio_button" in expression:
                if not self.reopened:
                    return probe(button=True)
                return probe("https://example.test/audio.mp3")
            if "arrayBuffer" in expression:
                return audio_payload()
            if "recaptcha-verify-button" in expression:
                return True
            return True

        async def reset(self):
            self.resets += 1

        async def reset_widget(self):
            self.reset_widget_calls += 1
            return True

        async def reopen_challenge(self, *, timeout=20.0):  # noqa: ASYNC109 - test double
            self.reopen_calls += 1
            self.reopened = True
            return True

        async def audio_mute_state(self):
            return {
                "armed": True,
                "playing": True,
                "ended": False,
                "fallback": False,
                "muted": True,
            }

    def fast_clock():
        now = [0.0]

        def clock():
            now[0] += 0.05
            return now[0]

        return clock

    driver = ReopeningDriver()
    transcriber = FakeTranscriber("Hello, World!")

    result = await solve_recaptcha_audio(
        detect_sequence([NEEDS_HUMAN, SOLVED]),
        driver=driver,
        transcriber=transcriber,
        max_rounds=2,
        audio_source_timeout=0.5,
        sleep=no_sleep,
        clock=fast_clock(),
        timeout=100.0,
    )

    assert result["state"] == "solved"
    assert result["rounds"] == 2
    assert driver.reset_widget_calls == 1
    assert driver.reopen_calls == 1
    assert driver.resets == 0
    assert not any("recaptcha-reload-button" in expression for expression in driver.expressions)
    assert transcriber.calls == 1


class _FakePage:
    def __init__(self, session):
        self.session = session

    async def createIsolatedWorld(self, *, params, session_id):
        context = self.session.next_context
        self.session.next_context += 1
        self.session.context_frames[context] = params["frameId"]
        return {"executionContextId": context}


class _FakeRuntime:
    def __init__(self, session):
        self.session = session

    async def evaluate(self, *, params, session_id):
        frame_id = self.session.context_frames.get(params.get("contextId"))
        return {"result": {"value": bool(self.session.usable.get(frame_id, False))}}


class _FakeSend:
    def __init__(self, session):
        self.Page = _FakePage(session)
        self.Runtime = _FakeRuntime(session)


class _FakeCdpClient:
    def __init__(self, session):
        self.send = _FakeSend(session)


class _FakeCdpSession:
    def __init__(self, owner):
        self.owner = owner
        self.session_id = "fake"
        self.cdp_client = _FakeCdpClient(owner)


class _FramesSession:
    def __init__(self, frames, usable, drop_challenge_after=None):
        self.frames = dict(frames)
        self.usable = dict(usable)
        self.context_frames = {}
        self.next_context = 1
        self.challenge_reads = 0
        self.drop_challenge_after = drop_challenge_after

    async def get_all_frames(self):
        challenge = [key for key, frame in self.frames.items() if "/bframe" in str(frame.get("url") or "")]
        if challenge:
            self.challenge_reads += 1
            if self.drop_challenge_after is not None and self.challenge_reads > self.drop_challenge_after:
                for key in challenge:
                    self.frames.pop(key, None)
                self.drop_challenge_after = None
        return dict(self.frames), {}

    async def get_or_create_cdp_session(self, target_id=None, focus=True):
        return _FakeCdpSession(self)


ANCHOR_FRAME = {
    "url": "https://www.google.com/recaptcha/api2/anchor?k=site",
    "id": "anchor",
    "frameTargetId": "T1",
}
STALE_FRAME = {
    "url": "https://www.google.com/recaptcha/api2/bframe?k=site&c=1",
    "id": "stale",
    "frameTargetId": "T1",
}


@pytest.mark.asyncio
async def test_reopen_challenge_treats_a_persistent_dead_frame_as_removed(monkeypatch):
    from openbrowser.browser import captcha_audio as captcha_audio_module

    monkeypatch.setattr(captcha_audio_module, "CHALLENGE_STALE_GRACE", 0.05)
    monkeypatch.setattr(captcha_audio_module, "CHALLENGE_OPEN_POLL", 0.01)
    session = _FramesSession({"anchor": ANCHOR_FRAME, "stale": STALE_FRAME}, {"stale": False})

    class Driver(CdpChallengeDriver):
        async def _open_challenge(self, target_id, frame_id):
            session.frames["new"] = {
                "url": "https://www.google.com/recaptcha/api2/bframe?k=site&c=2",
                "id": "new",
                "frameTargetId": "T1",
            }
            session.usable["new"] = True

    driver = Driver(session)

    assert await driver.reopen_challenge(timeout=1.0) is True
    assert session.usable["new"] is True


@pytest.mark.asyncio
async def test_reopen_challenge_keeps_the_reload_path_for_a_usable_frame(monkeypatch):
    from openbrowser.browser import captcha_audio as captcha_audio_module

    monkeypatch.setattr(captcha_audio_module, "CHALLENGE_STALE_GRACE", 0.05)
    monkeypatch.setattr(captcha_audio_module, "CHALLENGE_OPEN_POLL", 0.01)
    session = _FramesSession({"anchor": ANCHOR_FRAME, "live": STALE_FRAME}, {"stale": True})

    class Driver(CdpChallengeDriver):
        async def _open_challenge(self, target_id, frame_id):
            raise AssertionError("a usable challenge frame must keep the reload path")

    driver = Driver(session)

    assert await driver.reopen_challenge(timeout=1.0) is False


@pytest.mark.asyncio
async def test_reopen_challenge_waits_out_an_async_frame_removal(monkeypatch):
    from openbrowser.browser import captcha_audio as captcha_audio_module

    monkeypatch.setattr(captcha_audio_module, "CHALLENGE_STALE_GRACE", 0.2)
    monkeypatch.setattr(captcha_audio_module, "CHALLENGE_OPEN_POLL", 0.01)
    session = _FramesSession(
        {"anchor": ANCHOR_FRAME, "live": STALE_FRAME},
        {"stale": True},
        drop_challenge_after=1,
    )

    class Driver(CdpChallengeDriver):
        async def _open_challenge(self, target_id, frame_id):
            session.frames["new"] = {
                "url": "https://www.google.com/recaptcha/api2/bframe?k=site&c=3",
                "id": "new",
                "frameTargetId": "T1",
            }
            session.usable["new"] = True

    driver = Driver(session)

    assert await driver.reopen_challenge(timeout=2.0) is True


class _AppearingFramesSession:
    def __init__(self):
        self.reads = 0
        self.context_frames = {}
        self.next_context = 1
        self.opened = 0

    async def get_all_frames(self):
        self.reads += 1
        frames = {}
        if self.reads >= 3:
            frames["anchor"] = ANCHOR_FRAME
        if self.reads >= 7:
            frames["live"] = STALE_FRAME
        return frames, {}

    async def get_or_create_cdp_session(self, target_id=None, focus=True):
        return _FakeCdpSession(self)


@pytest.mark.asyncio
async def test_reopen_challenge_waits_for_an_automatic_reappearance(monkeypatch):
    from openbrowser.browser import captcha_audio as captcha_audio_module

    monkeypatch.setattr(captcha_audio_module, "CHALLENGE_STALE_GRACE", 0.05)
    monkeypatch.setattr(captcha_audio_module, "CHALLENGE_OPEN_POLL", 0.01)
    session = _AppearingFramesSession()
    session.usable = {"stale": True}

    class Driver(CdpChallengeDriver):
        async def _open_challenge(self, target_id, frame_id):
            session.opened += 1

    driver = Driver(session)

    assert await driver.reopen_challenge(timeout=2.0) is True
    assert session.reads >= 7


@pytest.mark.asyncio
async def test_reopen_challenge_bounds_a_missing_anchor(monkeypatch):
    from openbrowser.browser import captcha_audio as captcha_audio_module

    monkeypatch.setattr(captcha_audio_module, "CHALLENGE_STALE_GRACE", 0.05)
    monkeypatch.setattr(captcha_audio_module, "CHALLENGE_OPEN_POLL", 0.01)
    session = _FramesSession({}, {})

    class Driver(CdpChallengeDriver):
        async def _open_challenge(self, target_id, frame_id):
            raise AssertionError("no anchor is present")

    driver = Driver(session)

    assert await driver.reopen_challenge(timeout=0.2) is False


def test_faster_whisper_set_round_escalates_on_retries():
    transcriber = captcha_audio.FasterWhisperTranscriber(model_size="tiny")

    transcriber.set_round(1)
    assert transcriber.preferred_model_size is None
    transcriber.set_round(2)
    assert transcriber.preferred_model_size == "base"
    transcriber.set_round(3)
    assert transcriber.preferred_model_size == "small"
    transcriber.set_round(4)
    assert transcriber.preferred_model_size == "small"


def test_faster_whisper_set_round_respects_a_larger_configured_model():
    base = captcha_audio.FasterWhisperTranscriber(model_size="base")
    base.set_round(2)
    assert base.preferred_model_size is None
    base.set_round(3)
    assert base.preferred_model_size == "small"

    small = captcha_audio.FasterWhisperTranscriber(model_size="small")
    small.set_round(2)
    assert small.preferred_model_size is None
    small.set_round(3)
    assert small.preferred_model_size is None


def test_faster_whisper_set_round_caps_hindi_at_base():
    transcriber = captcha_audio.FasterWhisperTranscriber(model_size="tiny")
    transcriber.set_language("hi")
    transcriber.set_round(3)
    assert transcriber.preferred_model_size == "base"
    transcriber.set_round(4)
    assert transcriber.preferred_model_size == "base"
    transcriber.set_language("ko")
    transcriber.set_round(3)
    assert transcriber.preferred_model_size == "small"
    transcriber.set_language(None)
    transcriber.set_round(3)
    assert transcriber.preferred_model_size == "small"


def test_faster_whisper_set_round_hindi_respects_a_larger_configured_model():
    base = captcha_audio.FasterWhisperTranscriber(model_size="base")
    base.set_language("hi")
    base.set_round(3)
    assert base.preferred_model_size is None

    small = captcha_audio.FasterWhisperTranscriber(model_size="small")
    small.set_language("hi")
    small.set_round(3)
    assert small.preferred_model_size is None


def test_asr_metadata_reports_the_round_model():
    transcriber = captcha_audio.FasterWhisperTranscriber(model_size="tiny")
    transcriber.last_model_size = "base"

    metadata = captcha_audio._asr_metadata(transcriber)

    assert metadata == {"provider": "local", "model": "base"}


@pytest.mark.asyncio
async def test_solver_sets_the_round_on_the_transcriber():
    class RoundsTranscriber(FakeTranscriber):
        def __init__(self, text):
            super().__init__(text)
            self.rounds = []

        def set_round(self, round_number):
            self.rounds.append(round_number)

    driver = ResettableDriver([*one_round_responses(), False, *one_round_responses()])
    transcriber = RoundsTranscriber("answer")

    async def detect():
        return NEEDS_HUMAN if driver.round == 0 else SOLVED

    result = await solve_recaptcha_audio(
        detect,
        driver=driver,
        transcriber=transcriber,
        max_rounds=2,
        sleep=no_sleep,
        clock=advancing_clock(),
        verify_timeout=2.0,
    )

    assert result["state"] == "solved"
    assert transcriber.rounds[:2] == [1, 2]


@pytest.mark.asyncio
async def test_solver_sets_the_language_before_the_round_on_the_transcriber():
    class HindiDriver(ResettableDriver):
        def resolve_audio_language(self):
            return "hi"

    class LanguageRoundsTranscriber(FakeTranscriber):
        def __init__(self, text):
            super().__init__(text)
            self.events = []

        def set_language(self, language):
            self.events.append(("language", language))

        def set_round(self, round_number):
            self.events.append(("round", round_number))

    driver = HindiDriver([*one_round_responses(), False, *one_round_responses()])
    transcriber = LanguageRoundsTranscriber("answer")

    async def detect():
        return NEEDS_HUMAN if driver.round == 0 else SOLVED

    result = await solve_recaptcha_audio(
        detect,
        driver=driver,
        transcriber=transcriber,
        max_rounds=2,
        sleep=no_sleep,
        clock=advancing_clock(),
        verify_timeout=2.0,
    )

    assert result["state"] == "solved"
    assert transcriber.events[:4] == [
        ("language", "hi"),
        ("round", 1),
        ("language", "hi"),
        ("round", 2),
    ]


@pytest.mark.asyncio
async def test_terminal_fetch_failure_returns_unavailable():
    driver = FakeDriver([probe(), True, probe("https://example.test/audio.mp3"), json.dumps({"error": "empty"})])

    result = await solve_recaptcha_audio(
        detect_sequence([NEEDS_HUMAN]),
        driver=driver,
        transcriber=FakeTranscriber("answer"),
        max_rounds=1,
        sleep=no_sleep,
        clock=advancing_clock(),
        timeout=100.0,
    )

    assert result["error"]["code"] == "captcha_audio_unavailable"
    assert result["rounds"] == 1
    assert all("input.value =" not in expression for expression in driver.expressions)


@pytest.mark.asyncio
async def test_solver_uses_a_driver_trusted_audio_click_when_available():
    class TrustedAudioDriver(FakeDriver):
        def __init__(self, responses):
            super().__init__(responses)
            self.trusted_clicks = 0

        async def click_audio(self):
            self.trusted_clicks += 1
            return True

    driver = TrustedAudioDriver([probe(), probe("https://example.test/audio.mp3"), audio_payload(), True])

    result = await solve_recaptcha_audio(
        detect_sequence([NEEDS_HUMAN, SOLVED]),
        driver=driver,
        transcriber=FakeTranscriber("answer"),
        sleep=no_sleep,
        clock=advancing_clock(),
        verify_timeout=2.0,
    )

    assert result["state"] == "solved"
    assert driver.trusted_clicks == 1
    assert _CLICK_AUDIO_JS not in driver.expressions


class ObserverDriver:
    def __init__(self, value):
        self.value = value
        self.calls = []

    async def wait_for_probe(self, *, mode, previous_src, timeout_seconds):
        self.calls.append((mode, previous_src, timeout_seconds))
        return self.value


async def fail_sleep(_seconds):
    raise AssertionError("sleep must not be used when wait_for_probe is available")


@pytest.mark.asyncio
async def test_frame_ready_prefers_mutation_observer_wait():
    driver = ObserverDriver({"has_audio_button": True, "audio_src": "", "body": ""})

    result = await _wait_for_frame_ready(
        driver,
        deadline=10.0,
        poll=0.5,
        sleep=fail_sleep,
        clock=lambda: 0.0,
    )

    assert result["has_audio_button"] is True
    assert driver.calls == [("frame_ready", None, 10.0)]


@pytest.mark.asyncio
async def test_audio_wait_prefers_mutation_observer_wait():
    driver = ObserverDriver({"has_audio_button": True, "audio_src": "https://example.test/new.mp3", "body": ""})

    result = await _wait_for_audio(
        driver,
        deadline=10.0,
        poll=0.5,
        sleep=fail_sleep,
        clock=lambda: 0.0,
        previous_src="https://example.test/old.mp3",
    )

    assert result["audio_src"].endswith("new.mp3")
    assert driver.calls == [("audio", "https://example.test/old.mp3", 10.0)]


@pytest.mark.asyncio
async def test_audio_wait_rejects_stale_source_from_observer():
    driver = ObserverDriver({"has_audio_button": True, "audio_src": "https://example.test/old.mp3", "body": ""})

    with pytest.raises(CaptchaAudioError) as error:
        await _wait_for_audio(
            driver,
            deadline=10.0,
            poll=0.5,
            sleep=fail_sleep,
            clock=lambda: 0.0,
            previous_src="https://example.test/old.mp3",
        )

    assert error.value.code == "captcha_audio_timeout"


@pytest.mark.asyncio
async def test_frame_ready_observer_raises_blocked_body():
    driver = ObserverDriver({"has_audio_button": False, "audio_src": "", "body": "automated queries"})

    with pytest.raises(CaptchaAudioError) as error:
        await _wait_for_frame_ready(
            driver,
            deadline=10.0,
            poll=0.5,
            sleep=fail_sleep,
            clock=lambda: 0.0,
        )

    assert error.value.code == "captcha_audio_blocked"


@pytest.mark.asyncio
async def test_driver_wait_for_probe_embeds_observer_contract():
    class CaptureDriver(CdpChallengeDriver):
        def __init__(self):
            super().__init__(object())
            self.expression = None

        async def evaluate(self, expression):
            self.expression = expression
            return '{"audio_src": "https://example.test/new.mp3", "has_audio_button": true, "body": ""}'

    driver = CaptureDriver()

    result = await driver.wait_for_probe(
        mode="audio",
        previous_src="https://example.test/old.mp3",
        timeout_seconds=1.234,
    )

    assert result["audio_src"].endswith("new.mp3")
    assert "new MutationObserver" in driver.expression
    assert '"audio"' in driver.expression
    assert '"https://example.test/old.mp3"' in driver.expression
    assert "1234" in driver.expression


@pytest.mark.asyncio
async def test_driver_wait_for_probe_zero_timeout_is_bounded():
    class CaptureDriver(CdpChallengeDriver):
        def __init__(self):
            super().__init__(object())
            self.expression = None

        async def evaluate(self, expression):
            self.expression = expression
            return '{"audio_src": null, "has_audio_button": false, "body": ""}'

    driver = CaptureDriver()

    result = await driver.wait_for_probe(mode="audio", previous_src=None, timeout_seconds=-1.0)

    assert result["audio_src"] is None
    assert "Number(0)" in driver.expression


def test_create_audio_transcriber_defaults_to_local(monkeypatch):
    monkeypatch.delenv("OPENBROWSER_CAPTCHA_ASR_PROVIDER", raising=False)
    assert create_audio_transcriber().__class__.__name__ == "FasterWhisperTranscriber"


def test_create_audio_transcriber_selects_groq(monkeypatch):
    monkeypatch.setenv("OPENBROWSER_CAPTCHA_ASR_PROVIDER", "groq")
    transcriber = create_audio_transcriber()
    assert isinstance(transcriber, GroqWhisperTranscriber)
    assert transcriber.backend_name == "groq"


def test_create_audio_transcriber_selects_sherpa(monkeypatch):
    monkeypatch.setenv("OPENBROWSER_CAPTCHA_ASR_PROVIDER", "sherpa")
    transcriber = create_audio_transcriber()
    assert transcriber.__class__.__name__ == "SherpaOnnxTranscriber"
    assert transcriber.backend_name == "sherpa-onnx"


def test_create_audio_transcriber_rejects_unknown_provider(monkeypatch):
    monkeypatch.setenv("OPENBROWSER_CAPTCHA_ASR_PROVIDER", "unknown")

    with pytest.raises(CaptchaAudioError) as error:
        create_audio_transcriber()

    assert error.value.code == "captcha_audio_asr_provider_unsupported"


@pytest.mark.asyncio
async def test_groq_transcriber_requires_a_key_before_any_request():
    requests = []

    async def handler(request):
        requests.append(request)
        return httpx.Response(200, json={"text": "answer"})

    transcriber = GroqWhisperTranscriber(
        api_key="",
        transport=httpx.MockTransport(handler),
        prepare_audio=lambda audio: (audio, "captcha.wav", "audio/wav"),
    )

    with pytest.raises(CaptchaAudioError) as error:
        await transcriber.transcribe(b"audio", language="es")

    assert error.value.code == "captcha_audio_asr_not_configured"
    assert requests == []


@pytest.mark.asyncio
async def test_groq_transcriber_sends_only_audio_and_reports_metadata():
    requests = []

    async def handler(request):
        requests.append(request)
        return httpx.Response(200, json={"text": " hola mundo "})

    transcriber = GroqWhisperTranscriber(
        api_key="test-key",
        model="whisper-large-v3",
        transport=httpx.MockTransport(handler),
        prepare_audio=lambda audio: (b"prepared-audio", "captcha.wav", "audio/wav"),
    )

    text = await transcriber.transcribe(b"original-audio", language="es")

    assert text == " hola mundo "
    assert len(requests) == 1
    request = requests[0]
    assert request.url == "https://api.groq.com/openai/v1/audio/transcriptions"
    assert request.headers["authorization"] == "Bearer test-key"
    body = request.read()
    assert b"prepared-audio" in body
    assert b'name="model"' in body
    assert b"whisper-large-v3" in body
    assert b'name="language"' in body
    assert b"es" in body
    assert transcriber.last_attempts == 1
    assert transcriber.last_status == 200


@pytest.mark.asyncio
async def test_groq_transcriber_retries_once_on_rate_limit():
    requests = []
    delays = []

    async def handler(request):
        requests.append(request)
        if len(requests) == 1:
            return httpx.Response(429, headers={"retry-after": "2"}, text="slow down")
        return httpx.Response(200, json={"text": "answer"})

    async def sleep(seconds):
        delays.append(seconds)

    transcriber = GroqWhisperTranscriber(
        api_key="test-key",
        transport=httpx.MockTransport(handler),
        sleep=sleep,
        prepare_audio=lambda audio: (audio, "captcha.wav", "audio/wav"),
    )

    assert await transcriber.transcribe(b"audio", language="en") == "answer"
    assert len(requests) == 2
    assert delays == [2.0]
    assert transcriber.last_attempts == 2


@pytest.mark.asyncio
async def test_groq_transcriber_rate_limit_is_bounded():
    requests = []

    async def handler(request):
        requests.append(request)
        return httpx.Response(429, text="slow down")

    async def sleep(_seconds):
        return None

    transcriber = GroqWhisperTranscriber(
        api_key="test-key",
        transport=httpx.MockTransport(handler),
        sleep=sleep,
        prepare_audio=lambda audio: (audio, "captcha.wav", "audio/wav"),
    )

    with pytest.raises(CaptchaAudioError) as error:
        await transcriber.transcribe(b"audio")

    assert error.value.code == "captcha_audio_asr_rate_limited"
    assert len(requests) == 2
    assert transcriber.last_attempts == 2


@pytest.mark.asyncio
async def test_groq_transcriber_timeout_is_typed():
    async def handler(request):
        raise httpx.ReadTimeout("slow", request=request)

    transcriber = GroqWhisperTranscriber(
        api_key="test-key",
        transport=httpx.MockTransport(handler),
        prepare_audio=lambda audio: (audio, "captcha.wav", "audio/wav"),
    )

    with pytest.raises(CaptchaAudioError) as error:
        await transcriber.transcribe(b"audio")

    assert error.value.code == "captcha_audio_asr_timeout"


@pytest.mark.asyncio
async def test_groq_transcriber_http_failure_is_typed():
    async def handler(request):
        return httpx.Response(500, text="provider failed")

    transcriber = GroqWhisperTranscriber(
        api_key="test-key",
        transport=httpx.MockTransport(handler),
        prepare_audio=lambda audio: (audio, "captcha.wav", "audio/wav"),
    )

    with pytest.raises(CaptchaAudioError) as error:
        await transcriber.transcribe(b"audio")

    assert error.value.code == "captcha_audio_asr_failed"


@pytest.mark.asyncio
async def test_groq_transcriber_rejects_plaintext_non_loopback_endpoint():
    requests = []

    async def handler(request):
        requests.append(request)
        return httpx.Response(200, json={"text": "answer"})

    transcriber = GroqWhisperTranscriber(
        api_key="test-key",
        endpoint="http://example.com/transcribe",
        transport=httpx.MockTransport(handler),
        prepare_audio=lambda audio: (audio, "captcha.wav", "audio/wav"),
    )

    with pytest.raises(CaptchaAudioError) as error:
        await transcriber.transcribe(b"audio")

    assert error.value.code == "captcha_audio_asr_not_configured"
    assert requests == []


@pytest.mark.asyncio
async def test_audio_solver_reports_asr_provenance():
    driver = FakeDriver(one_round_responses())
    transcriber = FakeTranscriber("answer")
    transcriber.backend_name = "groq"
    transcriber.model = "whisper-large-v3"
    transcriber.last_attempts = 1
    transcriber.last_status = 200

    result = await solve_recaptcha_audio(
        detect_sequence([NEEDS_HUMAN, SOLVED]),
        driver=driver,
        transcriber=transcriber,
        sleep=no_sleep,
        clock=advancing_clock(),
        verify_timeout=2.0,
    )

    assert result["state"] == "solved"
    assert result["asr"] == {
        "provider": "groq",
        "model": "whisper-large-v3",
        "attempts": 1,
        "http_status": 200,
    }


@pytest.mark.asyncio
async def test_audio_solver_returns_typed_error_when_configured_remote_key_is_missing(monkeypatch):
    monkeypatch.setenv("OPENBROWSER_CAPTCHA_ASR_PROVIDER", "groq")
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    driver = FakeDriver(one_round_responses()[:4])

    result = await solve_recaptcha_audio(
        detect_sequence([NEEDS_HUMAN]),
        driver=driver,
        sleep=no_sleep,
        clock=advancing_clock(),
    )

    assert result["error"]["code"] == "captcha_audio_asr_not_configured"
    assert result["asr"]["provider"] == "groq"
    assert all("input.value =" not in expression for expression in driver.expressions)


@pytest.mark.asyncio
async def test_groq_transcriber_returns_empty_text_for_the_solver_to_retry():
    async def handler(request):
        return httpx.Response(200, json={"text": ""})

    transcriber = GroqWhisperTranscriber(
        api_key="test-key",
        transport=httpx.MockTransport(handler),
        prepare_audio=lambda audio: (audio, "captcha.wav", "audio/wav"),
    )

    assert await transcriber.transcribe(b"audio") == ""


@pytest.mark.asyncio
async def test_groq_transcriber_rejects_malformed_json():
    async def handler(request):
        return httpx.Response(200, text="not json")

    transcriber = GroqWhisperTranscriber(
        api_key="test-key",
        transport=httpx.MockTransport(handler),
        prepare_audio=lambda audio: (audio, "captcha.wav", "audio/wav"),
    )

    with pytest.raises(CaptchaAudioError) as error:
        await transcriber.transcribe(b"audio")

    assert error.value.code == "captcha_audio_asr_failed"


@pytest.mark.asyncio
async def test_groq_transcriber_rejects_missing_text():
    async def handler(request):
        return httpx.Response(200, json={"request_id": "one"})

    transcriber = GroqWhisperTranscriber(
        api_key="test-key",
        transport=httpx.MockTransport(handler),
        prepare_audio=lambda audio: (audio, "captcha.wav", "audio/wav"),
    )

    with pytest.raises(CaptchaAudioError) as error:
        await transcriber.transcribe(b"audio")

    assert error.value.code == "captcha_audio_asr_failed"


@pytest.mark.asyncio
async def test_groq_transcriber_accepts_loopback_http():
    async def handler(request):
        return httpx.Response(200, json={"text": "answer"})

    transcriber = GroqWhisperTranscriber(
        api_key="test-key",
        endpoint="http://127.0.0.1:8765/transcribe",
        transport=httpx.MockTransport(handler),
        prepare_audio=lambda audio: (audio, "captcha.wav", "audio/wav"),
    )

    assert await transcriber.transcribe(b"audio") == "answer"


@pytest.mark.asyncio
async def test_groq_transcriber_rejects_endpoint_credentials():
    requests = []

    async def handler(request):
        requests.append(request)
        return httpx.Response(200, json={"text": "answer"})

    transcriber = GroqWhisperTranscriber(
        api_key="test-key",
        endpoint="https://user:pass@example.com/transcribe",
        transport=httpx.MockTransport(handler),
        prepare_audio=lambda audio: (audio, "captcha.wav", "audio/wav"),
    )

    with pytest.raises(CaptchaAudioError) as error:
        await transcriber.transcribe(b"audio")

    assert error.value.code == "captcha_audio_asr_not_configured"
    assert requests == []


@pytest.mark.asyncio
async def test_groq_transcriber_second_attempt_failure_is_typed():
    requests = []

    async def handler(request):
        requests.append(request)
        if len(requests) == 1:
            return httpx.Response(429, headers={"retry-after": "1"}, text="slow down")
        return httpx.Response(500, text="provider failed")

    async def sleep(_seconds):
        return None

    transcriber = GroqWhisperTranscriber(
        api_key="test-key",
        transport=httpx.MockTransport(handler),
        sleep=sleep,
        prepare_audio=lambda audio: (audio, "captcha.wav", "audio/wav"),
    )

    with pytest.raises(CaptchaAudioError) as error:
        await transcriber.transcribe(b"audio")

    assert error.value.code == "captcha_audio_asr_failed"
    assert len(requests) == 2
    assert transcriber.last_attempts == 2


def test_vietnamese_digit_like_gate():
    assert captcha_audio._vietnamese_digit_like("một hài mà")
    assert captcha_audio._vietnamese_digit_like("một thái bà")
    assert captcha_audio._vietnamese_digit_like("hai mà")
    assert not captcha_audio._vietnamese_digit_like("cảm ơn")
    assert not captcha_audio._vietnamese_digit_like("con mèo")
    assert not captcha_audio._vietnamese_digit_like("một người")
    assert not captcha_audio._vietnamese_digit_like("hài")
    assert not captcha_audio._vietnamese_digit_like("một hai ba")
    assert not captcha_audio._vietnamese_digit_like("")


def _rescue_transcriber(monkeypatch, calls, primary_text, rescue_text, *, explicit=False):
    transcriber = captcha_audio.FasterWhisperTranscriber()
    transcriber.explicit_model = explicit

    def fake(model_size, source, language, *, initial_prompt=None):
        calls.append({"model": model_size, "prompt": initial_prompt})
        text = rescue_text if initial_prompt else primary_text
        return text, TranscriptConfidence(avg_logprob=-0.2, no_speech_prob=0.1, segments=1)

    monkeypatch.setattr(transcriber, "_transcribe_source", fake)
    return transcriber


def test_vietnamese_rescue_accepts_equal_length_digits(monkeypatch):
    calls = []
    transcriber = _rescue_transcriber(monkeypatch, calls, "một hài mà", "một hai ba")

    text, _ = transcriber._maybe_vietnamese_digit_rescue(
        b"source", "vi", "một hài mà", TranscriptConfidence(avg_logprob=-0.2, no_speech_prob=0.1, segments=1), "small"
    )

    assert normalize_transcript(text) == "123"
    assert calls == [{"model": "small", "prompt": captcha_audio.VIETNAMESE_DIGIT_PROMPT}]
    assert transcriber.last_rescue is not None
    assert transcriber.last_rescue["accepted"] is True
    assert transcriber.last_rescue["rescue_answer"] == "123"


def test_vietnamese_rescue_rejects_length_mismatch(monkeypatch):
    calls = []
    transcriber = _rescue_transcriber(monkeypatch, calls, "một hài mà", "1 2 3 4")

    text, _ = transcriber._maybe_vietnamese_digit_rescue(
        b"source", "vi", "một hài mà", TranscriptConfidence(avg_logprob=-0.2, no_speech_prob=0.1, segments=1), "small"
    )

    assert text == "một hài mà"
    assert transcriber.last_rescue is not None
    assert transcriber.last_rescue["accepted"] is False


def test_vietnamese_rescue_skips_a_numeric_primary(monkeypatch):
    calls = []
    transcriber = _rescue_transcriber(monkeypatch, calls, "123", "một hai ba")

    text, _ = transcriber._maybe_vietnamese_digit_rescue(
        b"source", "vi", "123", TranscriptConfidence(avg_logprob=-0.2, no_speech_prob=0.1, segments=1), "small"
    )

    assert text == "123"
    assert calls == []
    assert transcriber.last_rescue is None


def test_vietnamese_rescue_skips_a_word_answer(monkeypatch):
    calls = []
    transcriber = _rescue_transcriber(monkeypatch, calls, "cảm ơn", "một hai ba")

    text, _ = transcriber._maybe_vietnamese_digit_rescue(
        b"source", "vi", "cảm ơn", TranscriptConfidence(avg_logprob=-0.2, no_speech_prob=0.1, segments=1), "small"
    )

    assert text == "cảm ơn"
    assert calls == []
    assert transcriber.last_rescue is None


def test_vietnamese_rescue_skips_an_explicit_model(monkeypatch):
    calls = []
    transcriber = _rescue_transcriber(monkeypatch, calls, "một hài mà", "một hai ba", explicit=True)

    text, _ = transcriber._maybe_vietnamese_digit_rescue(
        b"source", "vi", "một hài mà", TranscriptConfidence(avg_logprob=-0.2, no_speech_prob=0.1, segments=1), "small"
    )

    assert text == "một hài mà"
    assert calls == []
    assert transcriber.last_rescue is None


def test_vietnamese_rescue_skips_other_languages(monkeypatch):
    calls = []
    transcriber = _rescue_transcriber(monkeypatch, calls, "một hài mà", "một hai ba")

    text, _ = transcriber._maybe_vietnamese_digit_rescue(
        b"source", "ko", "một hài mà", TranscriptConfidence(avg_logprob=-0.2, no_speech_prob=0.1, segments=1), "small"
    )

    assert text == "một hài mà"
    assert calls == []
    assert transcriber.last_rescue is None


def test_transcribe_sync_applies_the_vietnamese_rescue(monkeypatch, tmp_path):
    calls = []
    transcriber = _rescue_transcriber(monkeypatch, calls, "một hài mà", "một hai ba")
    monkeypatch.setattr(transcriber, "_prepare_source", lambda audio: (b"source", tmp_path / "missing.mp3"))

    text, _ = transcriber._transcribe_sync(b"mp3", "vi")

    assert normalize_transcript(text) == "123"
    assert [call["prompt"] for call in calls if call["prompt"]] == [captcha_audio.VIETNAMESE_DIGIT_PROMPT]
    assert transcriber.last_rescue is not None
    assert transcriber.last_rescue["accepted"] is True


def test_vietnamese_rescue_does_not_override_an_escalation(monkeypatch, tmp_path):
    calls = []
    transcriber = captcha_audio.FasterWhisperTranscriber()
    transcriber.escalation_model_size = "large-v3"

    def fake(model_size, source, language, *, initial_prompt=None):
        calls.append((model_size, initial_prompt))
        if model_size == "large-v3":
            return "một hai ba", TranscriptConfidence(avg_logprob=-0.3, no_speech_prob=0.1, segments=1)
        return "một hài mà", TranscriptConfidence(avg_logprob=-0.9, no_speech_prob=0.1, segments=1)

    monkeypatch.setattr(transcriber, "_transcribe_source", fake)
    monkeypatch.setattr(transcriber, "_prepare_source", lambda audio: (b"source", tmp_path / "missing.mp3"))

    text, _ = transcriber._transcribe_sync(b"mp3", "vi")

    assert normalize_transcript(text) == "123"
    assert ("small", captcha_audio.VIETNAMESE_DIGIT_PROMPT) not in calls
    assert transcriber.last_rescue is None
    assert transcriber.last_escalation is not None


@pytest.mark.asyncio
async def test_click_audio_falls_back_to_keyboard_when_clicks_do_not_switch():
    class Driver(CdpChallengeDriver):
        def __init__(self):
            super().__init__(object())
            self.play_calls = 0
            self.keyboard_calls = 0
            self.ready = [False, False, True]

        async def evaluate(self, expression):
            return True

        async def _trusted_click_cross_origin(self, selector):
            return True

        async def _audio_challenge_ready(self):
            return self.ready.pop(0)

        async def _press_enter_on_audio_button(self):
            self.keyboard_calls += 1
            return True

        async def click_play_if_available(self):
            self.play_calls += 1
            return True

    driver = Driver()

    assert await driver.click_audio() is True
    assert driver.keyboard_calls == 1
    assert driver.play_calls == 1


@pytest.mark.asyncio
async def test_click_audio_returns_false_when_no_path_switches():
    class Driver(CdpChallengeDriver):
        def __init__(self):
            super().__init__(object())
            self.play_calls = 0

        async def evaluate(self, expression):
            return True

        async def _trusted_click_cross_origin(self, selector):
            return True

        async def _audio_challenge_ready(self):
            return False

        async def _press_enter_on_audio_button(self):
            return False

        async def click_play_if_available(self):
            self.play_calls += 1
            return True

    driver = Driver()

    assert await driver.click_audio() is False
    assert driver.play_calls == 0


@pytest.mark.asyncio
async def test_press_enter_on_audio_button_dispatches_trusted_enter():
    dispatch = AsyncMock()
    session = SimpleNamespace(
        session_id="frame-session",
        cdp_client=SimpleNamespace(send=SimpleNamespace(Input=SimpleNamespace(dispatchKeyEvent=dispatch))),
    )
    browser_session = SimpleNamespace(get_or_create_cdp_session=AsyncMock(return_value=session))

    class Driver(CdpChallengeDriver):
        async def _matching_frame(self, markers):
            return ("target-1", "frame-1")

        async def _frame_chain(self, frame_id):
            assert frame_id == "frame-1"
            return [{"frameTargetId": "target-1", "id": "frame-1"}]

        async def _frame_context(self, target_session, frame, world_name):
            return 7

        async def _evaluate_in_session(self, target_session, context, expression):
            return True

    driver = Driver(browser_session)

    assert await driver._press_enter_on_audio_button() is True
    assert dispatch.await_count == 2
    first = dispatch.await_args_list[0].kwargs
    second = dispatch.await_args_list[1].kwargs
    assert first["params"]["type"] == "keyDown"
    assert second["params"]["type"] == "keyUp"
    assert first["params"]["key"] == "Enter"
    assert first["session_id"] == "frame-session"
