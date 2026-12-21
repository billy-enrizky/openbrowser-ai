"""Authorized reCAPTCHA v2 audio challenge solver with a pluggable transcriber.

hCaptcha does not expose a current audio challenge. For a self-discovered
hCaptcha-only detection (no supplied challenge driver), this module returns a
typed ``captcha_audio_provider_unsupported`` result so the caller can use the
interactive checkbox, the accessibility challenge, or a configured provider
without waiting for a reCAPTCHA frame. A supplied driver is the interactive
solver's handoff of a selected reCAPTCHA challenge, so it keeps the audio route.

The solver attaches to the reCAPTCHA challenge frame through cross-origin frame
discovery, opens the audio challenge, fetches the audio bytes from inside that
frame, transcribes them with a local backend by default, writes the answer, and
submits it. It retries a bounded number of rounds and returns a typed result.

Buster is the behavioral reference for the challenge sequence, including
simulated user input for the answer. No Buster source is copied. The answer is
typed as trusted per-character CDP key events with a small bounded jitter, verified
against the exact value, and falls back to a single trusted `Input.insertText`, then to
a JavaScript value setter when a trusted path is unavailable. Set
``OPENBROWSER_CAPTCHA_TYPING_MODE=insert`` to force the legacy single-insertion mode.
The local backend is faster-whisper, which is MIT licensed.
"""

from __future__ import annotations

import asyncio
import base64
import contextlib
import inspect
import json
import logging
import os
import random
import re
import tempfile
import time
import unicodedata
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path
from typing import Any, Protocol
from urllib.parse import parse_qs, urlencode, urlparse, urlunparse

LOGGER = logging.getLogger(__name__)

AUDIO_PROVIDER = "audio"
CHALLENGE_URL_MARKERS = ("/recaptcha/api2/bframe", "/recaptcha/enterprise/bframe")
ANCHOR_URL_MARKERS = ("/recaptcha/api2/anchor", "/recaptcha/enterprise/anchor")
FRAME_CLICK_MARKERS = (
    "frame=checkbox",
    "kind=checkbox",
    *CHALLENGE_URL_MARKERS,
    *ANCHOR_URL_MARKERS,
    "hcaptcha.com",
    "challenges.cloudflare.com",
)
CHALLENGE_OPEN_TIMEOUT = 5.0
CHALLENGE_REOPEN_TIMEOUT = 20.0
CHALLENGE_STALE_GRACE = 0.5
CHALLENGE_OPEN_POLL = 0.2
RECAPTCHA_FRAME_HOSTS = frozenset({"www.google.com", "recaptcha.google.com", "www.recaptcha.net", "recaptcha.net"})
DEFAULT_MAX_ROUNDS = 3
CAPTCHA_TYPING_MODE_ENV = "OPENBROWSER_CAPTCHA_TYPING_MODE"
CAPTCHA_TYPE_JITTER_SECONDS = (0.002, 0.008)
CAPTCHA_TYPE_MAX_CHARS = 32
DEFAULT_TIMEOUT = 90.0
DEFAULT_VERIFY_TIMEOUT = 10.0
DEFAULT_AUDIO_SOURCE_TIMEOUT = 20.0
DEFAULT_POLL = 0.5
DEFAULT_AUDIO_LANGUAGE = "en"
AUDIO_MUTE_FALLBACK_MS = 10_000
AUDIO_LANGUAGE_ENV = "OPENBROWSER_CAPTCHA_AUDIO_LANGUAGE"
FORCE_ENGLISH_ENV = "OPENBROWSER_CAPTCHA_AUDIO_FORCE_ENGLISH"
CONFIDENCE_GATE_ENV = "OPENBROWSER_CAPTCHA_AUDIO_CONFIDENCE_GATE"
AUDIO_SOURCE_TIMEOUT_ENV = "OPENBROWSER_CAPTCHA_AUDIO_SOURCE_TIMEOUT"
ESCALATION_MODEL_ENV = "OPENBROWSER_CAPTCHA_WHISPER_ESCALATION_MODEL"
DEFAULT_ESCALATION_MODEL = "base"
EARLY_SMALL_MODEL = "small"
EARLY_SMALL_LANGUAGES = frozenset({"ko", "vi"})
VIETNAMESE_DIGIT_PROMPT = "không một hai ba bốn năm sáu bảy tám chín"
VIETNAMESE_DIGIT_WORDS = frozenset(
    {"không", "một", "hai", "ba", "bốn", "năm", "sáu", "bảy", "tám", "chín", "tư", "lăm", "mốt"}
)
VIETNAMESE_DIGIT_HOMOPHONES = frozenset({"hài", "thái", "mà", "bà"})
RETRY_MODEL_SIZES = {2: "base", 3: "small"}
MODEL_SIZE_ORDER = ("tiny", "base", "small", "medium", "large-v1", "large-v2", "large-v3")
ENGLISH_FALLBACK_ENV = "OPENBROWSER_CAPTCHA_AUDIO_ENGLISH_FALLBACK"
MIN_AVG_LOGPROB_ENV = "OPENBROWSER_CAPTCHA_AUDIO_MIN_AVG_LOGPROB"
MAX_NO_SPEECH_ENV = "OPENBROWSER_CAPTCHA_AUDIO_MAX_NO_SPEECH"
DEFAULT_MIN_AVG_LOGPROB = -1.5
DEFAULT_MAX_NO_SPEECH = 0.6
WORD_ESCALATION_LOGPROB = -0.7
# Buster trims 1.5 s from each edge before speech recognition. reCAPTCHA audio
# clips carry a short tone at the start and end that Whisper can turn into
# spurious words, so the same trim is applied when the clip is long enough.
AUDIO_SAMPLE_RATE = 16000
AUDIO_TRIM_EDGE_SECONDS = 1.5
AUDIO_MIN_TRIMMABLE_SECONDS = 4.0
ASR_PROVIDER_ENV = "OPENBROWSER_CAPTCHA_ASR_PROVIDER"
ASR_MODEL_ENV = "OPENBROWSER_CAPTCHA_ASR_MODEL"
ASR_ENDPOINT_ENV = "OPENBROWSER_CAPTCHA_ASR_ENDPOINT"
ASR_TIMEOUT_ENV = "OPENBROWSER_CAPTCHA_ASR_TIMEOUT"
ASR_RETRY_DELAY_ENV = "OPENBROWSER_CAPTCHA_ASR_RETRY_DELAY"
GROQ_API_KEY_ENV = "GROQ_API_KEY"
DEFAULT_ASR_PROVIDER = "local"
DEFAULT_GROQ_ASR_MODEL = "whisper-large-v3"
DEFAULT_GROQ_ASR_ENDPOINT = "https://api.groq.com/openai/v1/audio/transcriptions"
DEFAULT_ASR_TIMEOUT_SECONDS = 20.0
DEFAULT_ASR_RETRY_DELAY_SECONDS = 8.0
MAX_ASR_ATTEMPTS = 2


class CaptchaAudioPhase(StrEnum):
    """Explicit phases of one audio challenge attempt."""

    START = "start"
    FRAME = "frame"
    AUDIO = "audio"
    FETCHED = "fetched"
    TRANSCRIBED = "transcribed"
    ANSWERED = "answered"
    VERIFY = "verify"
    RETRY = "retry"
    SOLVED = "solved"
    ABSENT = "absent"
    ALREADY_SOLVED = "already_solved"
    ALREADY_ABSENT = "already_absent"
    FAILED = "failed"


_FILL_ANSWER_JS = """(() => {
  const input = document.querySelector('#audio-response');
  if (!input) return false;
  input.focus();
  input.value = __ANSWER__;
  input.dispatchEvent(new Event('input', {bubbles: true}));
  input.dispatchEvent(new Event('change', {bubbles: true}));
  return true;
})()"""

_CLICK_VERIFY_JS = """(() => {
  const verify = document.querySelector('#recaptcha-verify-button');
  if (!verify) return false;
  verify.click();
  return true;
})()"""

_FOCUS_ANSWER_JS = """(() => {
  const input = document.querySelector('#audio-response');
  if (!input) return false;
  input.focus();
  if (input.value) {
    input.value = '';
    input.dispatchEvent(new Event('input', {bubbles: true}));
  }
  return document.activeElement === input;
})()"""

_VERIFY_ANSWER_JS = """(() => {
  const input = document.querySelector('#audio-response');
  if (!input || input.value !== __ANSWER__) return false;
  input.dispatchEvent(new Event('change', {bubbles: true}));
  return true;
})()"""

_PROBE_JS = """(() => {
  const audio = document.querySelector('audio#audio-source');
  const button = document.querySelector('#recaptcha-audio-button');
  const input = document.querySelector('#audio-response');
  const verify = document.querySelector('#recaptcha-verify-button');
  return JSON.stringify({
    frame_url: location.href,
    audio_src: audio && audio.src ? audio.src : null,
    has_audio_button: Boolean(button),
    has_play_button: Boolean(document.querySelector('.rc-audiochallenge-play-button > button')),
    has_response: Boolean(input),
    has_verify: Boolean(verify),
    body: (document.body && document.body.innerText ? document.body.innerText : '').slice(0, 1500)
  });
})()"""

_WAIT_PROBE_JS = """(async () => {
  const mode = __MODE__;
  const previous = __PREVIOUS_SRC__;
  const timeoutMs = Math.max(0, Number(__TIMEOUT_MS__) || 0);
  const deadline = Date.now() + timeoutMs;
  const read = () => {
    const audio = document.querySelector('audio#audio-source');
    const button = document.querySelector('#recaptcha-audio-button');
    const input = document.querySelector('#audio-response');
    const verify = document.querySelector('#recaptcha-verify-button');
    return {
      frame_url: location.href,
      audio_src: audio && audio.src ? audio.src : null,
      has_audio_button: Boolean(button),
      has_play_button: Boolean(document.querySelector('.rc-audiochallenge-play-button > button')),
      has_response: Boolean(input),
      has_verify: Boolean(verify),
      body: (document.body && document.body.innerText ? document.body.innerText : '').slice(0, 1500)
    };
  };
  const failed = (value) => {
    const text = String(value.body || '').toLowerCase();
    return text.includes('automated queries')
      || text.includes("we can't process your request right now")
      || text.includes('try again later')
      || text.includes('verification challenge expired');
  };
  const ready = (value) => {
    if (failed(value)) return true;
    if (mode === 'audio') return Boolean(value.audio_src && value.audio_src !== previous);
    return Boolean(value.has_audio_button || value.audio_src);
  };
  const first = read();
  if (ready(first) || timeoutMs <= 0) return JSON.stringify(first);
  return await new Promise((resolve) => {
    let settled = false;
    let timer = null;
    let observer = null;
    const listeners = [];
    const cleanup = () => {
      if (observer) observer.disconnect();
      if (timer !== null) clearTimeout(timer);
      for (const [target, event, handler] of listeners) target.removeEventListener(event, handler);
    };
    const finish = (value) => {
      if (settled) return;
      settled = true;
      cleanup();
      resolve(JSON.stringify(value));
    };
    const check = () => {
      if (settled) return;
      const value = read();
      if (ready(value)) finish(value);
    };
    observer = new MutationObserver(check);
    observer.observe(document.documentElement || document, {
      subtree: true,
      childList: true,
      attributes: true,
      attributeFilter: ['src', 'disabled', 'style', 'class', 'value'],
      characterData: true
    });
    const audio = document.querySelector('audio#audio-source');
    if (audio) {
      for (const event of ['loadstart', 'loadedmetadata', 'canplay', 'play']) {
        const handler = () => check();
        audio.addEventListener(event, handler);
        listeners.push([audio, event, handler]);
      }
    }
    timer = setTimeout(() => finish(read()), Math.max(0, deadline - Date.now()));
    check();
  });
})()"""

_WIDGET_SNAPSHOT_JS = """(() => {
  const challengeUrl = __CHALLENGE_URL__;
  const sitekeyOf = (value) => {
    if (!value || typeof value !== 'object') return null;
    for (const name of ['sitekey', 'siteKey', 'k']) {
      if (typeof value[name] === 'string' && value[name]) return value[name];
    }
    return null;
  };
  const widgets = [];
  const seen = new Set();
  const add = (id, sitekey, source, order) => {
    const key = [id == null ? '' : id, sitekey || '', source].join('|');
    if (seen.has(key) || widgets.length >= 64) return;
    seen.add(key);
    widgets.push({id: id == null ? null : String(id), sitekey: sitekey || null, source, order});
  };
  Array.from(document.querySelectorAll('.g-recaptcha')).forEach((element, index) => {
    add(
      element.getAttribute('data-widget-id'),
      element.getAttribute('data-sitekey') || element.getAttribute('data-site-key'),
      'dom',
      index
    );
  });
  const urlMatches = [];
  const clients = globalThis.___grecaptcha_cfg && globalThis.___grecaptcha_cfg.clients;
  if (clients && typeof clients === 'object') {
    let order = 0;
    for (const [clientId, client] of Object.entries(clients).slice(0, 32)) {
      if (!client || typeof client !== 'object') continue;
      for (const items of Object.values(client).slice(0, 32)) {
        if (!items || typeof items !== 'object') continue;
        for (const value of Object.values(items).slice(0, 32)) {
          if (value instanceof Element && challengeUrl && value.src === challengeUrl) {
            const found = String(clientId);
            if (!urlMatches.includes(found)) urlMatches.push(found);
          }
        }
      }
      for (const [widgetId, widget] of Object.entries(client).slice(0, 32)) {
        if (!widget || typeof widget !== 'object') continue;
        const sitekey = sitekeyOf(widget) || sitekeyOf(widget.widget) || sitekeyOf(widget.config);
        if (sitekey) add(widgetId, sitekey, 'config', order++);
      }
    }
  }
  const enterprise = Array.from(document.querySelectorAll('iframe[src*="recaptcha/enterprise/"]')).length > 0;
  return {
    challenge_url: challengeUrl || null,
    url_matches: urlMatches,
    widgets,
    enterprise,
    standard_ready: Boolean(globalThis.grecaptcha && typeof globalThis.grecaptcha.reset === 'function'),
    enterprise_ready: Boolean(
      globalThis.grecaptcha &&
      globalThis.grecaptcha.enterprise &&
      typeof globalThis.grecaptcha.enterprise.reset === 'function'
    ),
  };
})()"""

_RESET_WIDGET_JS = """(() => {
  const target = __TARGET__;
  const standard = globalThis.grecaptcha;
  const enterprise = standard && standard.enterprise;
  const candidates = target.api === 'enterprise' ? [enterprise, standard] : [standard, enterprise];
  for (const api of candidates) {
    if (!api || typeof api.reset !== 'function') continue;
    try {
      if (target.id === null) api.reset();
      else api.reset(Number(target.id));
      return true;
    } catch (error) {}
  }
  return false;
})()"""


def _select_reset_target(snapshot: Any, sitekey: str | None) -> dict[str, Any] | None:
    """Select one reCAPTCHA widget to reset without crossing sitekeys.

    The challenge frame URL is the exact identity Buster uses. Fall back to a
    unique sitekey match, and never call a global reset on a multi-widget page.
    """
    if not isinstance(snapshot, dict):
        return None
    enterprise = bool(snapshot.get("enterprise")) and bool(snapshot.get("enterprise_ready"))
    if enterprise:
        api = "enterprise"
    elif snapshot.get("standard_ready"):
        api = "standard"
    elif snapshot.get("enterprise_ready"):
        api = "enterprise"
    else:
        return None

    url_matches = [str(value).strip() for value in (snapshot.get("url_matches") or []) if str(value).strip().isdigit()]
    if len(url_matches) == 1:
        return {"id": url_matches[0], "api": api}
    if len(url_matches) > 1:
        return None

    widgets = [widget for widget in (snapshot.get("widgets") or []) if isinstance(widget, dict)]
    if not widgets:
        return None
    target = str(sitekey or "").strip()

    def widget_id(widget: dict[str, Any]) -> str | None:
        raw = widget.get("id")
        text = str(raw).strip() if raw is not None else ""
        return text if text.isdigit() else None

    def order(widget: dict[str, Any]) -> int:
        raw = widget.get("order")
        return raw if isinstance(raw, int) else 999999

    matches = [widget for widget in widgets if target and str(widget.get("sitekey") or "").strip() == target]
    if matches:
        with_id = [widget for widget in matches if widget_id(widget) is not None]
        if len(with_id) == 1:
            selected_id = widget_id(with_id[0])
            if sum(1 for widget in widgets if widget_id(widget) == selected_id) != 1:
                return None
            return {"id": selected_id, "api": api}
        if len(matches) == 1 and len(widgets) == 1:
            return {"id": None, "api": api}
        return None
    if len(widgets) != 1:
        return None
    selected = widgets[0]
    if target and str(selected.get("sitekey") or "").strip() not in ("", target):
        return None
    return {"id": widget_id(selected), "api": api}


_CLICK_ANCHOR_JS = """(() => {
  const box = document.querySelector('#recaptcha-anchor');
  if (!box) return false;
  box.click();
  return true;
})()"""

_CLICK_AUDIO_JS = """(() => {
  const button = document.querySelector('#recaptcha-audio-button');
  if (!button) return false;
  button.click();
  return true;
})()"""

_CLICK_RELOAD_JS = """(() => {
  const button = document.querySelector('#recaptcha-reload-button');
  if (!button || button.disabled) return false;
  button.click();
  return true;
})()"""

_CHALLENGE_USABLE_JS = """(() => {
  const audio = document.querySelector('#recaptcha-audio-button');
  const reload = document.querySelector('#recaptcha-reload-button');
  const source = document.querySelector('audio#audio-source');
  return Boolean(audio || reload || (source && source.src));
})()"""

_PLAY_BUTTON_SELECTOR = ".rc-audiochallenge-play-button > button"
_CLICK_PLAY_JS = """(() => {
  const button = document.querySelector('.rc-audiochallenge-play-button > button');
  if (!button || button.disabled) return false;
  button.click();
  return true;
})()"""

_MUTE_AUDIO_JS = """(() => {
  const audio = document.querySelector('audio#audio-source');
  if (!audio) return false;
  audio.muted = true;
  if (window.__openbrowserAudioMute) window.__openbrowserAudioMute.muted = true;
  return true;
})()"""

_ARM_AUDIO_JS = """(() => {
  const audio = document.querySelector('audio#audio-source');
  if (!audio) return false;
  const previous = window.__openbrowserAudioMute;
  if (previous && previous.audio === audio && previous.armed) return true;
  const state = {
    armed: true,
    audio: audio,
    playing: false,
    ended: false,
    fallback: false,
    muted: audio.muted,
    timer: null
  };
  const restore = (reason) => {
    if (state.timer) {
      clearTimeout(state.timer);
      state.timer = null;
    }
    audio.muted = false;
    state.muted = false;
    state.ended = reason === 'ended';
    state.fallback = reason === 'fallback';
  };
  const onPlaying = () => {
    audio.muted = true;
    state.muted = true;
    state.playing = true;
    state.ended = false;
    state.fallback = false;
    if (state.timer) clearTimeout(state.timer);
    state.timer = setTimeout(() => restore('fallback'), __TIMEOUT_MS__);
  };
  const onEnded = () => restore('ended');
  audio.addEventListener('playing', onPlaying);
  audio.addEventListener('ended', onEnded);
  state.handlers = {playing: onPlaying, ended: onEnded};
  window.__openbrowserAudioMute = state;
  return true;
})()"""

_AUDIO_MUTE_STATE_JS = """(() => {
  const state = window.__openbrowserAudioMute;
  if (!state) return null;
  return {
    armed: Boolean(state.armed),
    playing: Boolean(state.playing),
    ended: Boolean(state.ended),
    fallback: Boolean(state.fallback),
    muted: Boolean(state.audio ? state.audio.muted : state.muted)
  };
})()"""

_IFRAME_OFFSET_JS = """(() => {
  const target = %s;
  const frames = Array.from(document.querySelectorAll('iframe'));
  const frame = frames.find((item) => {
    const src = item.src || '';
    if (target.url && src === target.url) return true;
    if (target.marker && !src.includes(target.marker)) return false;
    if (target.sitekey) {
      try {
        const url = new URL(src, location.href);
        const hash = new URLSearchParams(url.hash.startsWith('#') ? url.hash.slice(1) : url.hash);
        const key = url.searchParams.get('k') || url.searchParams.get('sitekey')
          || hash.get('k') || hash.get('sitekey');
        return key === target.sitekey;
      } catch (error) {
        return false;
      }
    }
    return Boolean(target.marker);
  });
  if (!frame) return null;
  const rect = frame.getBoundingClientRect();
  return {x: rect.left + frame.clientLeft, y: rect.top + frame.clientTop};
})()"""

_SELECTOR_PRESENT_JS = """(() => Boolean(document.querySelector(%s)))()"""

_BUTTON_CENTER_JS = """(() => {
  const element = document.querySelector(%s);
  if (!element) return null;
  const rect = element.getBoundingClientRect();
  if (rect.width < 2 || rect.height < 2) return null;
  return {x: rect.left + rect.width / 2, y: rect.top + rect.height / 2};
})()"""

_FETCH_AUDIO_JS = """(async () => {
  const audio = document.querySelector('audio#audio-source');
  if (!audio || !audio.src) return JSON.stringify({error: 'audio_source_missing'});
  const response = await fetch(audio.src, {credentials: 'omit'});
  if (!response.ok) return JSON.stringify({error: 'http_' + response.status});
  const buffer = await response.arrayBuffer();
  const bytes = new Uint8Array(buffer);
  let binary = '';
  const chunk = 0x8000;
  for (let index = 0; index < bytes.length; index += chunk) {
    binary += String.fromCharCode.apply(null, bytes.subarray(index, index + chunk));
  }
  return JSON.stringify({base64: btoa(binary), bytes: bytes.length});
})()"""

_ANSWER_JS = """(() => {
  const input = document.querySelector('#audio-response');
  const verify = document.querySelector('#recaptcha-verify-button');
  if (!input || !verify) return false;
  input.focus();
  input.value = __ANSWER__;
  input.dispatchEvent(new Event('input', {bubbles: true}));
  input.dispatchEvent(new Event('change', {bubbles: true}));
  verify.click();
  return true;
})()"""


@dataclass(frozen=True)
class TranscriptConfidence:
    """Whisper confidence summary for one transcription."""

    avg_logprob: float | None
    no_speech_prob: float | None
    segments: int

    def as_dict(self) -> dict[str, Any]:
        return {
            "avg_logprob": self.avg_logprob,
            "no_speech_prob": self.no_speech_prob,
            "segments": self.segments,
        }


class CaptchaAudioError(Exception):
    """A typed audio solver failure that is safe to return to the caller."""

    def __init__(self, code: str, message: str) -> None:
        super().__init__(message)
        self.code = code
        self.message = message


class ChallengeDriver(Protocol):
    """Evaluate JavaScript in the reCAPTCHA challenge frame."""

    async def evaluate(self, expression: str) -> Any: ...


class AudioTranscriber(Protocol):
    """Turn challenge audio bytes into text."""

    async def transcribe(self, audio: bytes, *, language: str | None = None) -> str: ...


def _answer_key_event_params(character: str) -> dict[str, Any] | None:
    """Map one CAPTCHA answer character to CDP key event fields."""
    if len(character) != 1:
        return None
    if character == " ":
        return {"key": " ", "code": "Space", "windowsVirtualKeyCode": 32, "nativeVirtualKeyCode": 32}
    if "a" <= character <= "z":
        upper = character.upper()
        return {
            "key": character,
            "code": f"Key{upper}",
            "windowsVirtualKeyCode": ord(upper),
            "nativeVirtualKeyCode": ord(upper),
        }
    if "0" <= character <= "9":
        return {
            "key": character,
            "code": f"Digit{character}",
            "windowsVirtualKeyCode": ord(character),
            "nativeVirtualKeyCode": ord(character),
        }
    return None


class CdpChallengeDriver:
    """Attach to the challenge frame and evaluate in its isolated world."""

    def __init__(
        self,
        browser_session: Any,
        *,
        sitekey: str | None = None,
        challenge_url: str | None = None,
        allow_hosts: frozenset[str] | None = None,
    ) -> None:
        self.browser_session = browser_session
        self.sitekey = sitekey
        self.challenge_url = challenge_url
        if allow_hosts is None:
            self.allowed_hosts = RECAPTCHA_FRAME_HOSTS
        else:
            loopback = frozenset({"127.0.0.1", "localhost", "::1"})
            if not allow_hosts <= loopback:
                raise ValueError("allow_hosts is limited to loopback test fixtures")
            self.allowed_hosts = allow_hosts
        self._session: Any | None = None
        self._target_id: str | None = None
        self._frame_id: str | None = None
        self._context_id: int | None = None
        self.language: str | None = None

    def reset(self) -> None:
        """Drop the cached frame session so a reloaded challenge is re-resolved."""
        self._session = None
        self._target_id = None
        self._frame_id = None
        self._context_id = None
        self.language = None
        self.challenge_url = None

    def resolve_audio_language(self) -> str:
        """Return the explicit override, then the frame ``hl`` value, then English."""
        override = os.environ.get(AUDIO_LANGUAGE_ENV, "")
        if override.strip():
            return normalize_language(override)
        if self.language:
            return normalize_language(self.language)
        return DEFAULT_AUDIO_LANGUAGE

    async def force_language(self, language: str = "en") -> dict[str, Any]:
        """Reload the selected challenge frame with the requested ``hl`` value.

        The bframe is navigated in place. Callers must re-resolve the frame and
        isolated world after this returns, because the old context is gone.
        """
        target = normalize_language(language)
        if not self.challenge_url:
            try:
                await self._find_frame()
            except CaptchaAudioError as error:
                return {"forced": False, "reason": error.code, "requested": target}
        frame_url = self.challenge_url or ""
        if not frame_url:
            return {"forced": False, "reason": "missing_challenge_url", "requested": target}
        current = _query_language(frame_url)
        if current and normalize_language(current) == target:
            return {
                "forced": False,
                "reason": "already",
                "from": current,
                "to": target,
                "frame_url": frame_url,
            }
        replacement = _with_query_language(frame_url, target)
        expression = f"(() => {{ location.replace({json.dumps(replacement)}); return true; }})()"
        navigation_error: str | None = None
        try:
            await self.evaluate(expression)
        except CaptchaAudioError as error:
            # The old isolated world can be destroyed while the frame
            # navigates. The URL check below is the actual confirmation.
            navigation_error = error.code
        self._session = None
        self._context_id = None
        self._frame_id = None
        self._target_id = None
        self.language = None
        self.challenge_url = None
        deadline = time.monotonic() + CHALLENGE_OPEN_TIMEOUT
        while time.monotonic() < deadline:
            found = await self._matching_frame(CHALLENGE_URL_MARKERS)
            current_after = _query_language(self.challenge_url or "")
            if found is not None and current_after and normalize_language(current_after) == target:
                return {
                    "forced": True,
                    "reason": "navigated",
                    "from": current or None,
                    "to": target,
                    "frame_url": self.challenge_url,
                }
            await asyncio.sleep(CHALLENGE_OPEN_POLL)
        return {
            "forced": False,
            "reason": navigation_error or "timeout",
            "requested": target,
            "frame_url": frame_url,
        }

    def _frame_matches(self, url: str, markers: tuple[str, ...] = CHALLENGE_URL_MARKERS) -> bool:
        parsed = urlparse(url)
        if parsed.hostname not in self.allowed_hosts:
            return False
        if not any(marker in parsed.path for marker in markers):
            return False
        if self.sitekey:
            values = parse_qs(parsed.query)
            frame_key = (values.get("k") or values.get("sitekey") or [""])[0]
            if frame_key != self.sitekey:
                return False
        return True

    async def _matching_frame(self, markers: tuple[str, ...]) -> tuple[str, str] | None:
        frames, _ = await self.browser_session.get_all_frames()
        for frame_key, frame in frames.items():
            url = str(frame.get("url") or "")
            if not self._frame_matches(url, markers):
                continue
            target_id = frame.get("frameTargetId")
            frame_id = frame.get("id") or frame_key
            if target_id and frame_id:
                if markers == CHALLENGE_URL_MARKERS:
                    self.challenge_url = url
                    raw_language = _query_language(url)
                    if raw_language:
                        self.language = raw_language
                return str(target_id), str(frame_id)
        return None

    async def _frame_chain(self, frame_id: str) -> list[dict[str, Any]] | None:
        """Return the top-to-target parent chain for one CDP frame id."""
        frames, _ = await self.browser_session.get_all_frames()
        chain: list[dict[str, Any]] = []
        seen: set[str] = set()
        current: str | None = frame_id
        while current:
            if current in seen or len(chain) >= 8:
                return None
            seen.add(current)
            info = frames.get(current)
            if not isinstance(info, dict):
                return None
            chain.append(info)
            parent = info.get("parentFrameId")
            current = str(parent) if isinstance(parent, str) and parent else None
        return list(reversed(chain))

    def _frame_marker(self, url: str) -> str | None:
        for marker in FRAME_CLICK_MARKERS:
            if marker in url:
                return marker
        return None

    async def _frame_context(self, session: Any, frame: dict[str, Any], world_name: str) -> int | None:
        """Create an isolated world for a frame, or None for the root document."""
        if not frame.get("parentFrameId"):
            return None
        frame_id = frame.get("id")
        if not isinstance(frame_id, str) or not frame_id:
            return None
        world = await session.cdp_client.send.Page.createIsolatedWorld(
            params={
                "frameId": frame_id,
                "worldName": world_name,
                "grantUniveralAccess": True,
            },
            session_id=session.session_id,
        )
        context_id = world.get("executionContextId") if isinstance(world, dict) else None
        return context_id if isinstance(context_id, int) else None

    async def _trusted_click_frame(self, target_frame_id: str, selector: str) -> bool:
        """Click an element inside a frame by accumulating its real parent chain."""
        try:
            chain = await self._frame_chain(target_frame_id)
            if not chain:
                return False
            top_session = await self.browser_session.get_or_create_cdp_session(focus=False)
            x = 0.0
            y = 0.0
            for index, child in enumerate(chain[1:], start=1):
                parent = chain[index - 1]
                parent_target = parent.get("frameTargetId")
                if not isinstance(parent_target, str) or not parent_target:
                    return False
                parent_session = await self.browser_session.get_or_create_cdp_session(parent_target, focus=False)
                parent_context = await self._frame_context(parent_session, parent, "openbrowser-captcha-frame-parent")
                child_url = str(child.get("url") or "")
                offset = await self._evaluate_in_session(
                    parent_session,
                    parent_context,
                    _IFRAME_OFFSET_JS
                    % json.dumps(
                        {
                            "url": child_url,
                            "marker": self._frame_marker(child_url),
                            "sitekey": self.sitekey,
                        }
                    ),
                )
                if not isinstance(offset, dict):
                    return False
                x += float(offset["x"])
                y += float(offset["y"])
            target = chain[-1]
            target_id = target.get("frameTargetId")
            if not isinstance(target_id, str) or not target_id:
                return False
            target_session = await self.browser_session.get_or_create_cdp_session(target_id, focus=False)
            target_context = await self._frame_context(target_session, target, "openbrowser-captcha-frame-target")
            button = await self._evaluate_in_session(
                target_session,
                target_context,
                _BUTTON_CENTER_JS % json.dumps(selector),
            )
            if not isinstance(button, dict):
                return False
            x += float(button["x"])
            y += float(button["y"])
            await top_session.cdp_client.send.Input.dispatchMouseEvent(
                params={"type": "mouseMoved", "x": x, "y": y, "button": "none"},
                session_id=top_session.session_id,
            )
            await top_session.cdp_client.send.Input.dispatchMouseEvent(
                params={"type": "mousePressed", "x": x, "y": y, "button": "left", "buttons": 1, "clickCount": 1},
                session_id=top_session.session_id,
            )
            await top_session.cdp_client.send.Input.dispatchMouseEvent(
                params={"type": "mouseReleased", "x": x, "y": y, "button": "left", "buttons": 0, "clickCount": 1},
                session_id=top_session.session_id,
            )
            return True
        except Exception:
            LOGGER.debug(
                "trusted captcha frame click failed frame=%s selector=%s",
                target_frame_id,
                selector,
                exc_info=True,
            )
            return False

    async def click_frame_element(self, frame_id: str, selector: str) -> bool:
        """Click a selector inside a frame with trusted CDP input."""
        return await self._trusted_click_frame(frame_id, selector)

    async def click_frame_offset(
        self,
        frame_id: str,
        *,
        x_fraction: float = 0.09,
        y_fraction: float = 0.5,
    ) -> dict[str, Any] | None:
        """Click a fractional point inside a frame's owner box with trusted input.

        Turnstile renders its checkbox inside a closed shadow root, so no
        selector can reach it. The frame owner element is still addressable
        through CDP, and the checkbox sits at a stable fraction of the widget.
        """
        try:
            chain = await self._frame_chain(frame_id)
            if not chain or len(chain) < 2:
                return None
            top_session = await self.browser_session.get_or_create_cdp_session(focus=False)
            x = 0.0
            y = 0.0
            size: tuple[float, float] | None = None
            for index, child in enumerate(chain[1:], start=1):
                parent = chain[index - 1]
                parent_target = parent.get("frameTargetId")
                child_id = child.get("id")
                if (
                    not isinstance(parent_target, str)
                    or not parent_target
                    or not isinstance(child_id, str)
                    or not child_id
                ):
                    return None
                parent_session = await self.browser_session.get_or_create_cdp_session(parent_target, focus=False)
                with contextlib.suppress(Exception):
                    await parent_session.cdp_client.send.DOM.enable(session_id=parent_session.session_id)
                owner = await parent_session.cdp_client.send.DOM.getFrameOwner(
                    params={"frameId": child_id},
                    session_id=parent_session.session_id,
                )
                backend = owner.get("backendNodeId") if isinstance(owner, dict) else None
                if not isinstance(backend, int):
                    return None
                with contextlib.suppress(Exception):
                    await parent_session.cdp_client.send.DOM.scrollIntoViewIfNeeded(
                        params={"backendNodeId": backend},
                        session_id=parent_session.session_id,
                    )
                model = await parent_session.cdp_client.send.DOM.getBoxModel(
                    params={"backendNodeId": backend},
                    session_id=parent_session.session_id,
                )
                content = ((model if isinstance(model, dict) else {}).get("model") or {}).get("content")
                if not isinstance(content, list) or len(content) != 8:
                    return None
                left = float(content[0])
                top = float(content[1])
                width = float(content[2]) - left
                height = float(content[5]) - top
                if width <= 0 or height <= 0:
                    return None
                x += left
                y += top
                size = (width, height)
            if size is None:
                return None
            width, height = size
            # The checkbox sits near the left edge at a near-fixed pixel
            # offset, so clamp the fraction for compact widgets. The vertical
            # center is capped to the widget bar: a compact owner box can
            # include the test banner below it, and half of that box lands
            # outside the checkbox row.
            offset_x = min(max(width * x_fraction, 24.0), max(4.0, width - 4.0))
            offset_y = min(max(height * y_fraction, 4.0), 32.5, max(4.0, height - 4.0))
            point = {
                "x": round(x + offset_x, 2),
                "y": round(y + offset_y, 2),
                "width": round(width, 2),
                "height": round(height, 2),
                "x_offset": round(offset_x, 2),
                "y_offset": round(offset_y, 2),
                "x_fraction": x_fraction,
                "y_fraction": y_fraction,
            }
            for params in (
                {"type": "mouseMoved", "x": point["x"], "y": point["y"], "button": "none"},
                {
                    "type": "mousePressed",
                    "x": point["x"],
                    "y": point["y"],
                    "button": "left",
                    "buttons": 1,
                    "clickCount": 1,
                },
                {
                    "type": "mouseReleased",
                    "x": point["x"],
                    "y": point["y"],
                    "button": "left",
                    "buttons": 0,
                    "clickCount": 1,
                },
            ):
                await top_session.cdp_client.send.Input.dispatchMouseEvent(
                    params=params,
                    session_id=top_session.session_id,
                )
            return point
        except Exception:
            LOGGER.debug("trusted captcha frame offset click failed frame=%s", frame_id, exc_info=True)
            return None

    async def frame_contains(self, frame_id: str, selector: str) -> bool:
        """Return whether a frame's document contains a selector."""
        try:
            chain = await self._frame_chain(frame_id)
            if not chain:
                return False
            target = chain[-1]
            target_id = target.get("frameTargetId")
            if not isinstance(target_id, str) or not target_id:
                return False
            target_session = await self.browser_session.get_or_create_cdp_session(target_id, focus=False)
            target_context = await self._frame_context(target_session, target, "openbrowser-captcha-probe")
            value = await self._evaluate_in_session(
                target_session,
                target_context,
                _SELECTOR_PRESENT_JS % json.dumps(selector),
            )
            return value is True
        except Exception:
            LOGGER.debug(
                "captcha frame selector probe failed frame=%s selector=%s",
                frame_id,
                selector,
                exc_info=True,
            )
            return False

    async def _evaluate_in_session(
        self,
        session: Any,
        context_id: int | None,
        expression: str,
    ) -> Any:
        params: dict[str, Any] = {"expression": expression, "returnByValue": True}
        if context_id is not None:
            params["contextId"] = context_id
        result = await session.cdp_client.send.Runtime.evaluate(
            params=params,
            session_id=session.session_id,
        )
        return result.get("result", {}).get("value") if isinstance(result, dict) else None

    async def _trusted_click_cross_origin(self, selector: str) -> bool:
        """Click a deeply nested iframe element through top-page CDP input."""
        found = await self._matching_frame(CHALLENGE_URL_MARKERS)
        if found is None:
            return False
        return await self._trusted_click_frame(found[1], selector)

    async def _trusted_click_anchor(self) -> bool:
        """Click the anchor checkbox through top-page CDP input."""
        found = await self._matching_frame(ANCHOR_URL_MARKERS)
        if found is None:
            return False
        return await self._trusted_click_frame(found[1], "#recaptcha-anchor")

    async def click_play_if_available(self) -> bool:
        """Click the challenge play button with a trusted click, then JS fallback."""
        try:
            probe = await _probe(self)
        except CaptchaAudioError:
            return False
        if probe.get("has_play_button") is not True:
            return False
        with contextlib.suppress(CaptchaAudioError):
            await self.evaluate(_ARM_AUDIO_JS.replace("__TIMEOUT_MS__", str(max(1, AUDIO_MUTE_FALLBACK_MS))))
        with contextlib.suppress(CaptchaAudioError):
            await self.evaluate(_MUTE_AUDIO_JS)
        if await self._trusted_click_cross_origin(_PLAY_BUTTON_SELECTOR):
            return True
        try:
            return await self.evaluate(_CLICK_PLAY_JS) is True
        except CaptchaAudioError:
            return False

    async def audio_mute_state(self) -> dict[str, Any] | None:
        """Return the frame-local playback mute state, if the playback hook is armed."""
        try:
            value = await self.evaluate(_AUDIO_MUTE_STATE_JS)
        except CaptchaAudioError:
            return None
        return value if isinstance(value, dict) else None

    async def _audio_challenge_ready(self) -> bool:
        """Return True when the audio challenge has opened."""
        try:
            state = await self.evaluate(
                "(() => {"
                " const button = document.querySelector('#recaptcha-audio-button');"
                " const audio = document.querySelector('audio#audio-source');"
                " const play = document.querySelector('.rc-audiochallenge-play-button > button');"
                " return Boolean(button && button.disabled) || Boolean(audio && audio.src) || Boolean(play);"
                "})()"
            )
        except CaptchaAudioError:
            return False
        return state is True

    async def _press_enter_on_audio_button(self) -> bool:
        """Focus the audio button and activate it with a trusted Enter key event."""
        found = await self._matching_frame(CHALLENGE_URL_MARKERS)
        if found is None:
            return False
        _, frame_id = found
        try:
            chain = await self._frame_chain(frame_id)
            if not chain:
                return False
            target = chain[-1]
            target_id = target.get("frameTargetId")
            if not isinstance(target_id, str) or not target_id:
                return False
            target_session = await self.browser_session.get_or_create_cdp_session(target_id, focus=False)
            target_context = await self._frame_context(
                target_session,
                target,
                "openbrowser-captcha-frame-target",
            )
            focused = await self._evaluate_in_session(
                target_session,
                target_context,
                "(() => {"
                " const button = document.querySelector('#recaptcha-audio-button');"
                " if (!button) return false;"
                " button.focus();"
                " return document.activeElement === button;"
                "})()",
            )
            if focused is not True:
                return False
            for event_type in ("keyDown", "keyUp"):
                await target_session.cdp_client.send.Input.dispatchKeyEvent(
                    params={
                        "type": event_type,
                        "key": "Enter",
                        "code": "Enter",
                        "windowsVirtualKeyCode": 13,
                        "nativeVirtualKeyCode": 13,
                    },
                    session_id=target_session.session_id,
                )
            return True
        except Exception:
            LOGGER.debug("keyboard audio-button fallback failed", exc_info=True)
            return False

    async def click_audio(self) -> bool:
        """Open the audio challenge with trusted, JS, then keyboard activation."""
        if await self._trusted_click_cross_origin("#recaptcha-audio-button") and await self._audio_challenge_ready():
            await self.click_play_if_available()
            return True
        if await self.evaluate(_CLICK_AUDIO_JS) is True and await self._audio_challenge_ready():
            await self.click_play_if_available()
            return True
        if await self._press_enter_on_audio_button() and await self._audio_challenge_ready():
            await self.click_play_if_available()
            return True
        return False

    async def _insert_answer_text(self, answer: str) -> bool:
        """Insert the whole answer in one trusted CDP call."""
        if self._session is None:
            return False
        await self._session.cdp_client.send.Input.insertText(
            params={"text": answer},
            session_id=self._session.session_id,
        )
        return True

    async def _type_answer_with_keys(self, answer: str) -> bool:
        """Type the answer as trusted per-character key events with bounded jitter."""
        if self._session is None or not answer or len(answer) > CAPTCHA_TYPE_MAX_CHARS:
            return False
        params = [_answer_key_event_params(character) for character in answer]
        if any(entry is None for entry in params):
            return False
        key_params = [entry for entry in params if entry is not None]
        try:
            for index, (character, entry) in enumerate(zip(answer, key_params, strict=True)):
                await self._session.cdp_client.send.Input.dispatchKeyEvent(
                    params={
                        "type": "keyDown",
                        "text": character,
                        "unmodifiedText": character,
                        **entry,
                    },
                    session_id=self._session.session_id,
                )
                await self._session.cdp_client.send.Input.dispatchKeyEvent(
                    params={"type": "keyUp", **entry},
                    session_id=self._session.session_id,
                )
                if index + 1 < len(key_params):
                    await asyncio.sleep(random.uniform(*CAPTCHA_TYPE_JITTER_SECONDS))
        except Exception:
            LOGGER.debug("trusted captcha key typing failed", exc_info=True)
            return False
        return True

    async def _trusted_fill_answer(self, answer: str) -> bool:
        """Type the answer through trusted CDP input, then verify the exact value."""
        if self._session is None:
            return False
        mode = os.environ.get(CAPTCHA_TYPING_MODE_ENV, "keys").strip().lower()
        attempts = ("insert",) if mode == "insert" else ("keys", "insert")
        for attempt in attempts:
            try:
                focused = await self.evaluate(_FOCUS_ANSWER_JS)
                if focused is not True:
                    return False
                if attempt == "keys":
                    typed = await self._type_answer_with_keys(answer)
                else:
                    typed = await self._insert_answer_text(answer)
                if not typed:
                    continue
                verified = await self.evaluate(_VERIFY_ANSWER_JS.replace("__ANSWER__", json.dumps(answer)))
                if verified is True:
                    return True
            except Exception:
                LOGGER.debug("trusted captcha answer entry failed", exc_info=True)
        return False

    async def _response_token(self) -> str | None:
        """Read the top-page reCAPTCHA response, or None when it is unreadable."""
        try:
            page = await self.browser_session.get_current_page()
            value = await page.evaluate(
                "() => (document.querySelector('#g-recaptcha-response')?.value "
                "|| document.querySelector('[name=\"g-recaptcha-response\"]')?.value "
                "|| document.querySelector('#token')?.value || '')"
            )
        except Exception:
            return None
        return str(value or "")

    async def submit_answer(self, answer: str) -> bool:
        """Fill the answer with trusted CDP typing, then submit with a trusted verify click."""
        if not await self._trusted_fill_answer(answer):
            fallback = await self.evaluate(_FILL_ANSWER_JS.replace("__ANSWER__", json.dumps(answer)))
            if fallback is not True:
                return False
        if await self._trusted_click_cross_origin("#recaptcha-verify-button"):
            # Live geometry can make a dispatched click miss the button even
            # though the events were accepted. Confirm the response appeared
            # before trusting the path; an unreadable page keeps the old trust.
            for _ in range(5):
                token = await self._response_token()
                if token is None or token:
                    return True
                await asyncio.sleep(0.1)
        try:
            return await self.evaluate(_CLICK_VERIFY_JS) is True
        except CaptchaAudioError:
            return False

    async def _open_challenge(self, target_id: str, frame_id: str) -> None:
        """Click the reCAPTCHA checkbox so the challenge frame opens."""
        try:
            session = await self.browser_session.get_or_create_cdp_session(target_id, focus=False)
            world = await session.cdp_client.send.Page.createIsolatedWorld(
                params={
                    "frameId": frame_id,
                    "worldName": "openbrowser-captcha-anchor",
                    "grantUniveralAccess": True,
                },
                session_id=session.session_id,
            )
            context_id = world.get("executionContextId") if isinstance(world, dict) else None
            if not isinstance(context_id, int):
                return
            if await self._trusted_click_anchor():
                deadline = time.monotonic() + 0.5
                while time.monotonic() < deadline:
                    if await self._matching_frame(CHALLENGE_URL_MARKERS) is not None:
                        return
                    await asyncio.sleep(0.05)
            await session.cdp_client.send.Runtime.evaluate(
                params={
                    "expression": _CLICK_ANCHOR_JS,
                    "contextId": context_id,
                    "returnByValue": True,
                },
                session_id=session.session_id,
            )
        except Exception:
            LOGGER.debug("could not open the reCAPTCHA challenge frame", exc_info=True)

    async def _find_frame(self) -> tuple[str, str]:
        found = await self._matching_frame(CHALLENGE_URL_MARKERS)
        if found is not None:
            return found
        anchor = await self._matching_frame(ANCHOR_URL_MARKERS)
        if anchor is not None:
            await self._open_challenge(*anchor)
            deadline = time.monotonic() + CHALLENGE_OPEN_TIMEOUT
            while time.monotonic() < deadline:
                found = await self._matching_frame(CHALLENGE_URL_MARKERS)
                if found is not None:
                    return found
                await asyncio.sleep(CHALLENGE_OPEN_POLL)
        raise CaptchaAudioError(
            "captcha_audio_frame_missing",
            "no matching reCAPTCHA audio challenge frame is present",
        )

    async def _challenge_frames(self) -> list[tuple[str, str, str]]:
        """Return every frame whose URL matches a challenge, with its target id."""
        matches: list[tuple[str, str, str]] = []
        frames, _ = await self.browser_session.get_all_frames()
        for frame_key, frame in frames.items():
            url = str(frame.get("url") or "")
            if not self._frame_matches(url, CHALLENGE_URL_MARKERS):
                continue
            target_id = frame.get("frameTargetId")
            frame_id = frame.get("id") or frame_key
            if target_id and frame_id:
                matches.append((str(target_id), str(frame_id), url))
        return matches

    async def _frame_usable(self, target_id: str, frame_id: str) -> bool:
        """Return True when a challenge frame exposes audio or reload controls.

        A live reset can leave the old bframe in the DOM while showing no
        challenge content. URL matching alone cannot tell that dead frame from
        a live one, so retries probe the content before trusting it.
        """
        try:
            session = await self.browser_session.get_or_create_cdp_session(target_id, focus=False)
            world = await session.cdp_client.send.Page.createIsolatedWorld(
                params={
                    "frameId": frame_id,
                    "worldName": "openbrowser-captcha-usable",
                    "grantUniveralAccess": True,
                },
                session_id=session.session_id,
            )
            context_id = world.get("executionContextId") if isinstance(world, dict) else None
            if not isinstance(context_id, int):
                return False
            response = await session.cdp_client.send.Runtime.evaluate(
                params={
                    "expression": _CHALLENGE_USABLE_JS,
                    "contextId": context_id,
                    "returnByValue": True,
                },
                session_id=session.session_id,
            )
        except Exception:
            return False
        result = response.get("result") if isinstance(response, dict) else None
        return bool(result.get("value")) if isinstance(result, dict) else False

    async def reopen_challenge(
        self,
        *,
        timeout: float = CHALLENGE_REOPEN_TIMEOUT,  # noqa: ASYNC109 - bounded reopen window
    ) -> bool:
        """Reopen the anchor when a widget reset removed the challenge frame.

        Returns True only when a new usable challenge frame appears after
        reopening. A single challenge frame that stays usable returns False so
        the normal reload path keeps its existing behavior. A frame that
        persists without challenge content, or disappears during a short grace
        period, is treated as removed; the loop then waits for a replacement
        anchor and challenge, because a live reset can remove both frames and
        recreate them within about a second without any click.
        """
        self.reset()
        frames = await self._challenge_frames()
        grace_deadline = time.monotonic() + CHALLENGE_STALE_GRACE
        while frames and time.monotonic() < grace_deadline:
            await asyncio.sleep(CHALLENGE_OPEN_POLL)
            frames = await self._challenge_frames()
        if len(frames) == 1 and await self._frame_usable(frames[0][0], frames[0][1]):
            return False
        stale = {frame_id for _, frame_id, _ in frames}
        deadline = time.monotonic() + max(1.0, timeout)
        last_click_at: float | None = None
        last_clicked_anchor: str | None = None
        while time.monotonic() < deadline:
            for target_id, frame_id, _ in await self._challenge_frames():
                if frame_id in stale:
                    continue
                if await self._frame_usable(target_id, frame_id):
                    return True
            anchor = await self._matching_frame(ANCHOR_URL_MARKERS)
            now = time.monotonic()
            if anchor is not None and (
                last_click_at is None or last_clicked_anchor != anchor[1] or now - last_click_at >= 2.0
            ):
                await self._open_challenge(*anchor)
                last_click_at = now
                last_clicked_anchor = anchor[1]
            await asyncio.sleep(CHALLENGE_OPEN_POLL)
        return False

    async def _get_session(self) -> Any:
        if self._session is not None:
            return self._session
        self._target_id, self._frame_id = await self._find_frame()
        self._session = await self.browser_session.get_or_create_cdp_session(self._target_id, focus=False)
        return self._session

    async def _get_context(self) -> int:
        if self._context_id is not None:
            return self._context_id
        session = await self._get_session()
        if not self._frame_id:
            raise CaptchaAudioError("captcha_audio_frame_error", "the challenge frame id is missing")
        try:
            world = await session.cdp_client.send.Page.createIsolatedWorld(
                params={
                    "frameId": self._frame_id,
                    "worldName": "openbrowser-captcha-audio",
                    "grantUniveralAccess": True,
                },
                session_id=session.session_id,
            )
        except Exception as error:
            raise CaptchaAudioError(
                "captcha_audio_frame_error",
                f"could not create the challenge frame isolated world: {type(error).__name__}",
            ) from error
        context_id = world.get("executionContextId") if isinstance(world, dict) else None
        if not isinstance(context_id, int):
            raise CaptchaAudioError(
                "captcha_audio_frame_error",
                "the challenge frame isolated world has no execution context",
            )
        self._context_id = context_id
        return context_id

    async def evaluate(self, expression: str) -> Any:
        """Evaluate in the challenge frame, retrying once on a stale frame."""
        for attempt in (1, 2):
            try:
                return await self._evaluate_once(expression)
            except CaptchaAudioError as error:
                if error.code != "captcha_audio_frame_error" or attempt == 2:
                    raise
                LOGGER.info("re-resolving the reCAPTCHA challenge frame after a stale evaluation")
                self.reset()
                await asyncio.sleep(0.2)

    async def wait_for_probe(
        self,
        *,
        mode: str,
        previous_src: str | None,
        timeout_seconds: float,
    ) -> dict[str, Any]:
        """Wait for a probe condition with a MutationObserver inside the frame."""
        expression = (
            _WAIT_PROBE_JS.replace("__MODE__", json.dumps(mode))
            .replace("__PREVIOUS_SRC__", json.dumps(previous_src or ""))
            .replace("__TIMEOUT_MS__", str(max(0, int(timeout_seconds * 1000))))
        )
        value = await self.evaluate(expression)
        if isinstance(value, dict):
            return value
        if isinstance(value, str):
            try:
                parsed = json.loads(value)
            except ValueError:
                return {}
            return parsed if isinstance(parsed, dict) else {}
        return {}

    async def reset_widget(self) -> bool:
        """Reset the exact reCAPTCHA widget before a retry.

        The challenge frame URL binds the reset to one client. The fallback
        requires a unique sitekey or a single widget and never resets every
        widget on a multi-widget page.
        """
        snapshot_expression = _WIDGET_SNAPSHOT_JS.replace("__CHALLENGE_URL__", json.dumps(self.challenge_url or ""))
        try:
            session = await self.browser_session.get_or_create_cdp_session(focus=False)
            snapshot_result = await session.cdp_client.send.Runtime.evaluate(
                params={"expression": snapshot_expression, "returnByValue": True, "awaitPromise": True},
                session_id=session.session_id,
            )
            snapshot = snapshot_result.get("result", {}).get("value") if isinstance(snapshot_result, dict) else None
            target = _select_reset_target(snapshot, self.sitekey)
            if target is None:
                return False
            expression = _RESET_WIDGET_JS.replace("__TARGET__", json.dumps(target, separators=(",", ":")))
            result = await session.cdp_client.send.Runtime.evaluate(
                params={"expression": expression, "returnByValue": True, "awaitPromise": True},
                session_id=session.session_id,
            )
        except Exception:
            LOGGER.debug("could not reset the reCAPTCHA widget", exc_info=True)
            return False
        value = result.get("result", {}).get("value") if isinstance(result, dict) else None
        return value is True

    async def _evaluate_once(self, expression: str) -> Any:
        session = await self._get_session()
        params: dict[str, Any] = {
            "expression": expression,
            "awaitPromise": True,
            "returnByValue": True,
        }
        params["contextId"] = await self._get_context()
        try:
            response = await session.cdp_client.send.Runtime.evaluate(
                params=params,
                session_id=session.session_id,
            )
        except CaptchaAudioError:
            raise
        except Exception as error:
            detail = str(error).strip()
            suffix = f": {detail[:200]}" if detail else ""
            raise CaptchaAudioError(
                "captcha_audio_frame_error",
                f"challenge frame evaluation failed: {type(error).__name__}{suffix}",
            ) from error
        exception = response.get("exceptionDetails") if isinstance(response, dict) else None
        if exception:
            description = "challenge frame script failed"
            if isinstance(exception, dict):
                raw = exception.get("exception") or {}
                if isinstance(raw, dict) and raw.get("description"):
                    description = str(raw["description"])
            raise CaptchaAudioError("captcha_audio_frame_error", description[:300])
        result = response.get("result") if isinstance(response, dict) else None
        return result.get("value") if isinstance(result, dict) else None


_MODEL_CACHE: dict[tuple[str, str, str], Any] = {}


def _model_rank(size: str) -> int:
    try:
        return MODEL_SIZE_ORDER.index(size)
    except ValueError:
        return -1


def _word_tokens(text: str) -> list[str]:
    normalized = unicodedata.normalize("NFKC", str(text or "")).casefold()
    return re.findall(r"[^\W\d_]+", normalized, flags=re.UNICODE)


def _vietnamese_digit_like(text: str) -> bool:
    """Return True for a short mixed exact-word and homophone digit transcript."""
    tokens = _word_tokens(text)
    if len(tokens) < 2:
        return False
    if not all(token in VIETNAMESE_DIGIT_WORDS or token in VIETNAMESE_DIGIT_HOMOPHONES for token in tokens):
        return False
    has_exact = any(token in VIETNAMESE_DIGIT_WORDS for token in tokens)
    has_homophone = any(token in VIETNAMESE_DIGIT_HOMOPHONES for token in tokens)
    return has_exact and has_homophone


class FasterWhisperTranscriber:
    """Lazy local Whisper backend with one bounded non-English escalation."""

    backend_name = "local"

    def __init__(
        self,
        model_size: str | None = None,
        device: str | None = None,
        compute_type: str | None = None,
        escalation_model_size: str | None = None,
    ) -> None:
        explicit_model = model_size is not None or bool(os.environ.get("OPENBROWSER_CAPTCHA_WHISPER_MODEL", "").strip())
        self.explicit_model = explicit_model
        self.model_size = model_size or os.environ.get("OPENBROWSER_CAPTCHA_WHISPER_MODEL", "tiny")
        self.device = device or os.environ.get("OPENBROWSER_CAPTCHA_WHISPER_DEVICE", "cpu")
        self.compute_type = compute_type or os.environ.get("OPENBROWSER_CAPTCHA_WHISPER_COMPUTE_TYPE", "int8")
        if escalation_model_size is not None:
            self.escalation_model_size = escalation_model_size.strip()
        elif ESCALATION_MODEL_ENV in os.environ:
            self.escalation_model_size = os.environ[ESCALATION_MODEL_ENV].strip()
        elif explicit_model:
            self.escalation_model_size = ""
        else:
            self.escalation_model_size = DEFAULT_ESCALATION_MODEL
        self.last_confidence: TranscriptConfidence | None = None
        self.last_escalation: dict[str, Any] | None = None
        self.last_rescue: dict[str, Any] | None = None
        self.last_primary_text: str | None = None
        self.preferred_model_size: str | None = None
        self.last_model_size: str | None = None
        self.language: str | None = None

    def set_language(self, language: str | None) -> None:
        """Record the language for round model selection and default transcription."""
        self.language = normalize_language(language) if language else None

    def _effective_primary(self, language: str | None) -> str:
        """Return the primary model, with early small routing for ko and vi."""
        primary = self.model_size
        if self.preferred_model_size:
            primary = max((primary, self.preferred_model_size), key=_model_rank)
        if not self.explicit_model and normalize_language(language) in EARLY_SMALL_LANGUAGES:
            primary = max((primary, EARLY_SMALL_MODEL), key=_model_rank)
        return primary

    def _effective_escalation(self, primary: str) -> str:
        """Return the escalation model only when it is strictly larger than the primary."""
        escalation = "" if self.escalation_model_size == primary else self.escalation_model_size
        if escalation and _model_rank(escalation) <= _model_rank(primary):
            return ""
        return escalation

    def set_round(self, round_number: int) -> None:
        """Escalate the primary model on retries while keeping round one fast."""
        target = RETRY_MODEL_SIZES.get(round_number, "small" if round_number > 3 else None)
        if target is None:
            self.preferred_model_size = None
            return
        if target == "small" and self.language == "hi":
            target = "base"
        ranks = {name: index for index, name in enumerate(MODEL_SIZE_ORDER)}
        configured = ranks.get(self.model_size, 0)
        self.preferred_model_size = target if ranks.get(target, 0) > configured else None

    def _model(self, model_size: str | None = None) -> Any:
        size = model_size or self.model_size
        key = (size, self.device, self.compute_type)
        if key not in _MODEL_CACHE:
            from faster_whisper import WhisperModel  # pyright: ignore[reportMissingImports]

            _MODEL_CACHE[key] = WhisperModel(
                size,
                device=self.device,
                compute_type=self.compute_type,
            )
        return _MODEL_CACHE[key]

    def _prepare_source(self, audio: bytes) -> tuple[Any, Path]:
        with tempfile.NamedTemporaryFile(suffix=".mp3", delete=False) as handle:
            path = handle.name
            handle.write(audio)
        try:
            from faster_whisper import decode_audio  # pyright: ignore[reportMissingImports]

            samples = decode_audio(path, sampling_rate=AUDIO_SAMPLE_RATE)
            edge = int(AUDIO_TRIM_EDGE_SECONDS * AUDIO_SAMPLE_RATE)
            minimum = int(AUDIO_MIN_TRIMMABLE_SECONDS * AUDIO_SAMPLE_RATE)
            source: Any = samples[edge : len(samples) - edge] if len(samples) > minimum else samples
        except ImportError:
            Path(path).unlink(missing_ok=True)
            raise
        except Exception as error:
            LOGGER.debug("audio decode fell back to the file path: %s", type(error).__name__)
            source = path
        return source, Path(path)

    def _transcribe_source(
        self,
        model_size: str,
        source: Any,
        language: str | None,
        *,
        initial_prompt: str | None = None,
    ) -> tuple[str, TranscriptConfidence]:
        segments, _ = self._model(model_size).transcribe(
            source,
            language=language or "en",
            vad_filter=True,
            beam_size=1,
            initial_prompt=initial_prompt,
        )
        collected = list(segments)
        text = " ".join(segment.text for segment in collected)
        logprobs = [segment.avg_logprob for segment in collected if getattr(segment, "avg_logprob", None) is not None]
        no_speech = [
            segment.no_speech_prob for segment in collected if getattr(segment, "no_speech_prob", None) is not None
        ]
        confidence = TranscriptConfidence(
            avg_logprob=min(logprobs) if logprobs else None,
            no_speech_prob=max(no_speech) if no_speech else None,
            segments=len(collected),
        )
        return text, confidence

    def _maybe_vietnamese_digit_rescue(
        self,
        source: Any,
        language: str | None,
        text: str,
        confidence: TranscriptConfidence,
        primary: str,
    ) -> tuple[str, TranscriptConfidence]:
        """Retry a digit-like Vietnamese word transcript with a digit prompt."""
        if self.explicit_model or normalize_language(language) != "vi":
            return text, confidence
        if any(char.isdigit() for char in normalize_transcript(text)):
            return text, confidence
        if not _vietnamese_digit_like(text):
            return text, confidence
        expected_digits = len(_word_tokens(text))
        if not 2 <= expected_digits <= 8:
            return text, confidence
        rescue_text, rescue_confidence = self._transcribe_source(
            primary,
            source,
            "vi",
            initial_prompt=VIETNAMESE_DIGIT_PROMPT,
        )
        rescue_answer = normalize_transcript(rescue_text)
        accepted = rescue_answer.isdigit() and len(rescue_answer) == expected_digits
        self.last_rescue = {
            "model": primary,
            "prompt": VIETNAMESE_DIGIT_PROMPT,
            "primary_answer": normalize_transcript(text),
            "rescue_answer": rescue_answer,
            "accepted": accepted,
        }
        if accepted:
            return rescue_text, rescue_confidence
        return text, confidence

    def _transcribe_sync(self, audio: bytes, language: str | None) -> tuple[str, TranscriptConfidence]:
        self.last_escalation = None
        self.last_primary_text = None
        self.last_rescue = None
        source, path = self._prepare_source(audio)
        primary = self._effective_primary(language)
        self.last_model_size = primary
        try:
            text, confidence = self._transcribe_source(primary, source, language)
            self.last_primary_text = text
            chosen_text, chosen_confidence = text, confidence
            escalation_model = self._effective_escalation(primary)
            numeric_reason = escalation_decision(
                model_size=primary,
                escalation_model_size=escalation_model,
                language=language,
                text=text,
            )
            empty_reason = empty_primary_decision(
                model_size=primary,
                escalation_model_size=escalation_model,
                text=text,
            )
            word_reason = (
                False
                if numeric_reason or empty_reason
                else word_escalation_decision(
                    model_size=primary,
                    escalation_model_size=escalation_model,
                    language=language,
                    text=text,
                    confidence=confidence,
                )
            )
            escalated_used = False
            if numeric_reason or word_reason or empty_reason:
                escalated_text, escalated_confidence = self._transcribe_source(
                    escalation_model,
                    source,
                    language,
                )
                if numeric_reason:
                    use_escalated = escalated_transcript_is_better(text, escalated_text)
                    reason = "partial_numeric"
                elif empty_reason:
                    use_escalated = bool(normalize_transcript(escalated_text))
                    reason = "empty_primary"
                else:
                    use_escalated = escalated_word_is_better(confidence, escalated_text, escalated_confidence)
                    reason = "low_confidence_word"
                self.last_escalation = {
                    "from": primary,
                    "to": self.escalation_model_size,
                    "reason": reason,
                    "primary_answer": normalize_transcript(text),
                    "escalated_answer": normalize_transcript(escalated_text),
                    "primary_digits": _numeric_content_score(text),
                    "escalated_digits": _numeric_content_score(escalated_text),
                    "primary_logprob": _confidence_logprob(confidence),
                    "escalated_logprob": _confidence_logprob(escalated_confidence),
                    "chosen": "escalated" if use_escalated else "primary",
                }
                if use_escalated:
                    chosen_text, chosen_confidence = escalated_text, escalated_confidence
                    escalated_used = True
            if not escalated_used:
                chosen_text, chosen_confidence = self._maybe_vietnamese_digit_rescue(
                    source,
                    language,
                    chosen_text,
                    chosen_confidence,
                    primary,
                )
            return chosen_text, chosen_confidence
        finally:
            path.unlink(missing_ok=True)

    async def transcribe(self, audio: bytes, *, language: str | None = None) -> str:
        resolved_language = _resolve_language(self.language, language)
        try:
            text, confidence = await asyncio.to_thread(self._transcribe_sync, audio, resolved_language)
            self.last_confidence = confidence
            return text
        except ImportError as error:
            raise CaptchaAudioError(
                "captcha_audio_backend_missing",
                "install the captcha audio extra: pip install 'openbrowser-ai[captcha-audio]'",
            ) from error
        except CaptchaAudioError:
            raise
        except Exception as error:
            raise CaptchaAudioError(
                "captcha_audio_backend_error",
                f"speech recognition failed: {type(error).__name__}",
            ) from error


def _prepare_remote_audio(audio: bytes) -> tuple[bytes, str, str]:
    """Return trimmed 16 kHz mono WAV, or the original bytes when decoding is unavailable."""
    path: Path | None = None
    try:
        import io
        import wave

        import numpy as np
        from faster_whisper import decode_audio  # pyright: ignore[reportMissingImports]

        with tempfile.NamedTemporaryFile(suffix=".mp3", delete=False) as handle:
            path = Path(handle.name)
            handle.write(audio)
        samples = decode_audio(str(path), sampling_rate=AUDIO_SAMPLE_RATE)
        edge = int(AUDIO_TRIM_EDGE_SECONDS * AUDIO_SAMPLE_RATE)
        minimum = int(AUDIO_MIN_TRIMMABLE_SECONDS * AUDIO_SAMPLE_RATE)
        trimmed = samples[edge : len(samples) - edge] if len(samples) > minimum else samples
        pcm = (np.clip(trimmed, -1.0, 1.0) * 32767).astype("<i2").tobytes()
        buffer = io.BytesIO()
        with wave.open(buffer, "wb") as wav:
            wav.setnchannels(1)
            wav.setsampwidth(2)
            wav.setframerate(AUDIO_SAMPLE_RATE)
            wav.writeframes(pcm)
        return buffer.getvalue(), "captcha.wav", "audio/wav"
    except Exception as error:
        LOGGER.debug("remote ASR audio trim fell back to the original bytes: %s", type(error).__name__)
        return audio, "captcha.mp3", "audio/mpeg"
    finally:
        if path is not None:
            path.unlink(missing_ok=True)


def _remote_asr_endpoint_is_safe(endpoint: str) -> bool:
    parsed = urlparse(endpoint)
    if parsed.username or parsed.password:
        return False
    if parsed.scheme == "https" and parsed.hostname:
        return True
    return parsed.scheme == "http" and parsed.hostname in {"127.0.0.1", "localhost", "::1"}


def _asr_retry_delay(response: Any, default: float) -> float:
    raw = str(response.headers.get("retry-after", "")).strip()
    try:
        return max(1.0, min(float(raw), 30.0))
    except ValueError:
        return max(1.0, min(default, 30.0))


def _bounded_asr_float(value: float | None, env_name: str, default: float, minimum: float, maximum: float) -> float:
    raw = value if value is not None else os.environ.get(env_name, "")
    try:
        parsed = float(raw) if str(raw).strip() else default
    except (TypeError, ValueError):
        parsed = default
    return max(minimum, min(parsed, maximum))


class GroqWhisperTranscriber:
    """Explicit opt-in remote Whisper backend for CAPTCHA audio transcription."""

    backend_name = "groq"

    def __init__(
        self,
        api_key: str | None = None,
        model: str | None = None,
        endpoint: str | None = None,
        timeout: float | None = None,
        retry_delay: float | None = None,
        *,
        transport: Any = None,
        sleep: Callable[[float], Awaitable[Any]] = asyncio.sleep,
        prepare_audio: Callable[[bytes], tuple[bytes, str, str]] = _prepare_remote_audio,
    ) -> None:
        self.api_key = (api_key if api_key is not None else os.environ.get(GROQ_API_KEY_ENV, "")).strip()
        self.model = (model or os.environ.get(ASR_MODEL_ENV, "") or DEFAULT_GROQ_ASR_MODEL).strip()
        self.endpoint = (endpoint or os.environ.get(ASR_ENDPOINT_ENV, "") or DEFAULT_GROQ_ASR_ENDPOINT).strip()
        self.timeout = _bounded_asr_float(timeout, ASR_TIMEOUT_ENV, DEFAULT_ASR_TIMEOUT_SECONDS, 1.0, 60.0)
        self.retry_delay = _bounded_asr_float(
            retry_delay, ASR_RETRY_DELAY_ENV, DEFAULT_ASR_RETRY_DELAY_SECONDS, 1.0, 30.0
        )
        self._transport = transport
        self._sleep = sleep
        self._prepare_audio = prepare_audio
        self.last_confidence: TranscriptConfidence | None = None
        self.last_attempts = 0
        self.last_status: int | None = None

    def __repr__(self) -> str:
        return f"GroqWhisperTranscriber(model={self.model!r})"

    async def transcribe(self, audio: bytes, *, language: str | None = None) -> str:
        if not self.api_key:
            raise CaptchaAudioError(
                "captcha_audio_asr_not_configured",
                f"set {GROQ_API_KEY_ENV} or set {ASR_PROVIDER_ENV}=local",
            )
        if not _remote_asr_endpoint_is_safe(self.endpoint):
            raise CaptchaAudioError(
                "captcha_audio_asr_not_configured",
                "the remote ASR endpoint must use HTTPS, or loopback HTTP for a local test server",
            )
        import httpx

        payload, filename, content_type = self._prepare_audio(audio)
        language_code = normalize_language(language)
        self.last_confidence = None
        self.last_attempts = 0
        self.last_status = None
        attempts = 0
        try:
            async with httpx.AsyncClient(
                timeout=self.timeout,
                transport=self._transport,
                follow_redirects=False,
            ) as client:
                while attempts < MAX_ASR_ATTEMPTS:
                    attempts += 1
                    try:
                        response = await client.post(
                            self.endpoint,
                            headers={"Authorization": f"Bearer {self.api_key}"},
                            files={"file": (filename, payload, content_type)},
                            data={
                                "model": self.model,
                                "response_format": "json",
                                "temperature": "0",
                                "language": language_code,
                            },
                        )
                    except httpx.TimeoutException as error:
                        self.last_attempts = attempts
                        raise CaptchaAudioError(
                            "captcha_audio_asr_timeout",
                            f"remote ASR timed out after {self.timeout:.1f} seconds",
                        ) from error
                    except httpx.HTTPError as error:
                        self.last_attempts = attempts
                        raise CaptchaAudioError(
                            "captcha_audio_asr_failed",
                            f"remote ASR request failed: {type(error).__name__}",
                        ) from error
                    self.last_status = response.status_code
                    if response.status_code == 429:
                        self.last_attempts = attempts
                        if attempts >= MAX_ASR_ATTEMPTS:
                            raise CaptchaAudioError(
                                "captcha_audio_asr_rate_limited",
                                "remote ASR rate limited the request after one bounded retry",
                            )
                        await self._sleep(_asr_retry_delay(response, self.retry_delay))
                        continue
                    if not 200 <= response.status_code < 300:
                        self.last_attempts = attempts
                        raise CaptchaAudioError(
                            "captcha_audio_asr_failed",
                            f"remote ASR returned HTTP {response.status_code}",
                        )
                    try:
                        body = response.json()
                    except ValueError as error:
                        self.last_attempts = attempts
                        raise CaptchaAudioError(
                            "captcha_audio_asr_failed",
                            "remote ASR returned a non-JSON response",
                        ) from error
                    text = body.get("text") if isinstance(body, dict) else None
                    if not isinstance(text, str):
                        self.last_attempts = attempts
                        raise CaptchaAudioError(
                            "captcha_audio_asr_failed",
                            "remote ASR returned no text transcript",
                        )
                    self.last_attempts = attempts
                    return text
        except CaptchaAudioError:
            raise
        except Exception as error:
            self.last_attempts = attempts
            raise CaptchaAudioError(
                "captcha_audio_asr_failed",
                f"remote ASR failed: {type(error).__name__}",
            ) from error
        raise CaptchaAudioError("captcha_audio_asr_failed", "remote ASR did not return a transcript")


AUDIO_PROVIDER_ALIASES = frozenset({"audio", "recaptcha-audio", "recaptcha_audio", "buster"})


def is_audio_provider(provider: str | None = None) -> bool:
    """Return True when the requested provider selects the local audio solver."""
    raw = provider if provider is not None else os.environ.get("OPENBROWSER_CAPTCHA_PROVIDER", "")
    return str(raw).strip().lower() in AUDIO_PROVIDER_ALIASES


def audio_unsupported_provider(details: Any) -> str | None:
    """Return the provider that cannot use the local audio path, if any.

    A page can contain more than one widget. reCAPTCHA remains the supported
    audio path, so its presence keeps the solver on its existing route. An
    hCaptcha-only detection returns ``hcaptcha`` and a typed error instead of
    spending the frame timeout looking for a reCAPTCHA bframe.
    """
    if not isinstance(details, list):
        return None
    providers = {str(detail.get("provider") or "").strip().lower() for detail in details if isinstance(detail, dict)}
    if "recaptcha" in providers:
        return None
    if "hcaptcha" in providers:
        return "hcaptcha"
    return None


def create_audio_transcriber(provider: str | None = None) -> AudioTranscriber:
    """Create the configured audio transcriber. The default stays local and sends no challenge audio remotely."""
    raw = str(provider if provider is not None else os.environ.get(ASR_PROVIDER_ENV, DEFAULT_ASR_PROVIDER))
    selected = raw.strip().lower()
    if not selected or selected in {"local", "whisper", "faster-whisper", "faster_whisper"}:
        return FasterWhisperTranscriber()
    if selected in {"sherpa", "sherpa-onnx", "sherpa_onnx", "onnx"}:
        from openbrowser.browser.captcha_audio_sherpa import SherpaOnnxTranscriber

        return SherpaOnnxTranscriber()
    if selected in {"groq", "remote"}:
        return GroqWhisperTranscriber()
    raise CaptchaAudioError(
        "captcha_audio_asr_provider_unsupported",
        f"unsupported audio ASR provider: {selected[:40]}",
    )


def normalize_language(value: str | None) -> str:
    """Normalize a reCAPTCHA ``hl`` value or override to a Whisper language code."""
    raw = str(value or "").strip().lower().replace("_", "-")
    primary = raw.split("-")[0]
    return primary if re.fullmatch(r"[a-z]{2,3}", primary) else DEFAULT_AUDIO_LANGUAGE


def _resolve_language(recorded: str | None, requested: str | None) -> str:
    """Resolve a transcription language, with an explicit argument over stored state."""
    return normalize_language(requested if requested is not None else recorded)


def _query_language(url: str) -> str:
    """Return the raw ``hl`` query value from a reCAPTCHA frame URL."""
    values = parse_qs(urlparse(url).query, keep_blank_values=True)
    return str((values.get("hl") or [""])[0])


def _with_query_language(url: str, language: str) -> str:
    """Return ``url`` with ``hl`` set to ``language`` and every other query kept."""
    parsed = urlparse(url)
    values = parse_qs(parsed.query, keep_blank_values=True)
    values["hl"] = [language]
    return urlunparse(parsed._replace(query=urlencode(values, doseq=True)))


def force_english_enabled() -> bool:
    """Return True when the opt-in challenge language override is enabled."""
    return os.environ.get(FORCE_ENGLISH_ENV, "").strip().lower() in {"1", "true", "yes", "on"}


def _env_float(name: str, default: float) -> float:
    raw = os.environ.get(name, "").strip()
    if not raw:
        return default
    try:
        return float(raw)
    except ValueError:
        return default


def confidence_gate_enabled() -> bool:
    """Return True when the opt-in low-confidence retry gate is enabled."""
    return os.environ.get(CONFIDENCE_GATE_ENV, "").strip().lower() in {"1", "true", "yes", "on"}


def english_fallback_enabled() -> bool:
    """Return True when an empty or low-confidence transcript may retry in English."""
    raw = os.environ.get(ENGLISH_FALLBACK_ENV, "true").strip().lower()
    return raw not in {"0", "false", "no", "off"}


def needs_english_retry(transcript: str, confidence: TranscriptConfidence | None) -> bool:
    """Return True when the first transcript is empty or low confidence."""
    if not transcript:
        return True
    return confidence_gate_enabled() and isinstance(confidence, TranscriptConfidence) and confidence_is_low(confidence)


def english_retry_is_better(
    original: str,
    original_confidence: TranscriptConfidence | None,
    english: str,
    english_confidence: TranscriptConfidence | None,
) -> bool:
    """Keep the English retry only when it is non-empty and not also low confidence."""
    if not english:
        return False
    if not original:
        return True
    if not isinstance(english_confidence, TranscriptConfidence):
        return True
    return not confidence_is_low(english_confidence)


def confidence_is_low(confidence: TranscriptConfidence) -> bool:
    """Return True when a transcript falls below the configured thresholds."""
    min_logprob = _env_float(MIN_AVG_LOGPROB_ENV, DEFAULT_MIN_AVG_LOGPROB)
    max_no_speech = _env_float(MAX_NO_SPEECH_ENV, DEFAULT_MAX_NO_SPEECH)
    if confidence.avg_logprob is not None and confidence.avg_logprob < min_logprob:
        return True
    return bool(confidence.no_speech_prob is not None and confidence.no_speech_prob > max_no_speech)


_DIGIT_WORDS_BY_LANGUAGE = {
    "en": (
        ("zero", "oh"),
        ("one",),
        ("two",),
        ("three",),
        ("four",),
        ("five",),
        ("six",),
        ("seven",),
        ("eight",),
        ("nine",),
    ),
    "es": (
        ("cero",),
        ("uno", "una"),
        ("dos",),
        ("tres",),
        ("cuatro",),
        ("cinco",),
        ("seis",),
        ("siete",),
        ("ocho",),
        ("nueve",),
    ),
    "fr": (
        ("zéro", "zero"),
        ("un", "une"),
        ("deux",),
        ("trois",),
        ("quatre",),
        ("cinq",),
        ("six",),
        ("sept",),
        ("huit",),
        ("neuf",),
    ),
    "de": (
        ("null",),
        ("eins", "eine"),
        ("zwei",),
        ("drei",),
        ("vier",),
        ("fünf", "funf"),
        ("sechs",),
        ("sieben",),
        ("acht",),
        ("neun",),
    ),
    "it": (
        ("zero",),
        ("uno", "una"),
        ("due",),
        ("tre",),
        ("quattro",),
        ("cinque",),
        ("sei",),
        ("sette",),
        ("otto",),
        ("nove",),
    ),
    "pt": (
        ("zero",),
        ("um", "uma"),
        ("dois", "duas"),
        ("três", "tres"),
        ("quatro",),
        ("cinco",),
        ("seis",),
        ("sete",),
        ("oito",),
        ("nove",),
    ),
    "ru": (
        ("ноль", "нуль"),
        ("один", "одна"),
        ("два", "две"),
        ("три",),
        ("четыре",),
        ("пять",),
        ("шесть",),
        ("семь",),
        ("восемь",),
        ("девять",),
    ),
    "uk": (
        ("нуль", "ноль"),
        ("один", "одна"),
        ("два", "дві"),
        ("три",),
        ("чотири",),
        ("пять",),
        ("шість",),
        ("сім",),
        ("вісім",),
        ("девять",),
    ),
    "zh": (("零", "〇"), ("一",), ("二", "两"), ("三",), ("四",), ("五",), ("六",), ("七",), ("八",), ("九",)),  # noqa: RUF001
    "ja": (
        ("ゼロ", "零", "〇"),  # noqa: RUF001
        ("いち", "一"),
        ("に", "二"),
        ("さん", "三"),
        ("よん", "し", "四"),
        ("ご", "五"),
        ("ろく", "六"),
        ("なな", "しち", "七"),
        ("はち", "八"),
        ("きゅう", "く", "九"),
    ),
    "ko": (
        ("영", "공"),
        ("일", "하나"),
        ("이", "둘"),
        ("삼", "셋"),
        ("사", "넷"),
        ("오", "다섯"),
        ("육", "여섯"),
        ("칠", "일곱"),
        ("팔", "여덟"),
        ("구", "아홉"),
    ),
    "tr": (
        ("sıfır", "sifir"),  # noqa: RUF001
        ("bir",),
        ("iki",),
        ("üç", "uc"),
        ("dört", "dort"),
        ("beş", "bes"),
        ("altı", "alti"),  # noqa: RUF001
        ("yedi",),
        ("sekiz",),
        ("dokuz",),
    ),
    "vi": (
        ("không", "khong"),
        ("một", "mot"),
        ("hai",),
        ("ba",),
        ("bốn", "bon"),
        ("năm", "nam"),
        ("sáu", "sau"),
        ("bảy", "bay"),
        ("tám", "tam"),
        ("chín", "chin"),
    ),
    "hi": (("शून्य",), ("एक",), ("दो",), ("तीन",), ("चार",), ("पाँच", "पांच"), ("छह",), ("सात",), ("आठ",), ("नौ",)),
    "nl": (("nul",), ("een",), ("twee",), ("drie",), ("vier",), ("vijf",), ("zes",), ("zeven",), ("acht",), ("negen",)),
    "pl": (
        ("zero",),
        ("jeden",),
        ("dwa",),
        ("trzy",),
        ("cztery",),
        ("pięć", "piec"),
        ("sześć", "szesc"),
        ("siedem",),
        ("osiem",),
        ("dziewięć", "dziewiec"),
    ),
    "ar": (
        ("صفر",),
        ("واحد",),
        ("اثنان", "اثنين"),
        ("ثلاثة",),
        ("أربعة",),
        ("خمسة",),
        ("ستة",),
        ("سبعة",),
        ("ثمانية",),
        ("تسعة",),
    ),
}

_DIGIT_WORDS = {
    word: str(digit)
    for words_by_digit in _DIGIT_WORDS_BY_LANGUAGE.values()
    for digit, words in enumerate(words_by_digit)
    for word in words
}
_DIGIT_WORDS_BY_FIRST: dict[str, tuple[str, ...]] = {}
for word in _DIGIT_WORDS:
    _DIGIT_WORDS_BY_FIRST[word[0]] = (*_DIGIT_WORDS_BY_FIRST.get(word[0], ()), word)
_DIGIT_WORDS_BY_FIRST = {
    first: tuple(sorted(words, key=len, reverse=True)) for first, words in _DIGIT_WORDS_BY_FIRST.items()
}
_NUMERIC_FILLERS = frozenset({"and", "y", "e", "et", "und", "и", "і", "й", "ve", "và", "va", "en", "i", "और", "و"})  # noqa: RUF001


def _keep_transcript_char(char: str) -> bool:
    if char.isspace():
        return True
    return unicodedata.category(char)[0] in {"L", "N", "M"}


def _token_digits(token: str) -> str | None:
    digits: list[str] = []
    index = 0
    while index < len(token):
        char = token[index]
        if char.isdigit():
            try:
                digits.append(str(unicodedata.digit(char)))
            except ValueError:
                return None
            index += 1
            continue
        matched = next(
            (word for word in _DIGIT_WORDS_BY_FIRST.get(char, ()) if token.startswith(word, index)),
            None,
        )
        if matched is None:
            return None
        digits.append(_DIGIT_WORDS[matched])
        index += len(matched)
    return "".join(digits)


def normalize_transcript(text: str) -> str:
    """Normalize a transcript and compact numeric answers in any supported script.

    Case, punctuation, and whitespace are normalized without dropping letters
    from non-Latin scripts. A transcript made only of digit words, digits, and
    numeric fillers becomes one ASCII digit string when it contains at least two
    digits. Otherwise the normalized text is preserved, so word answers and
    single digit words keep their original form.
    """
    lowered = unicodedata.normalize("NFKC", str(text)).casefold()
    # Turkish capital İ casefolds to i plus a combining dot. The lowercase
    # answer uses a plain i, so drop that casefold artifact without touching
    # meaningful accents or the Turkish dotless i.
    lowered = lowered.replace("i\u0307", "i")
    kept = "".join(char for char in lowered if _keep_transcript_char(char))
    normalized = re.sub(r"\s+", " ", kept).strip()
    tokens = normalized.split()
    if not tokens:
        return ""
    digit_groups: list[str] = []
    for token in tokens:
        if token in _NUMERIC_FILLERS:
            continue
        group = _token_digits(token)
        if group is None:
            return normalized
        digit_groups.append(group)
    if sum(len(group) for group in digit_groups) >= 2:
        return "".join(digit_groups)
    return normalized


def _numeric_content_score(text: str) -> int:
    """Count recognized digits and digit words, including partial numeric tokens."""
    total = 0
    for token in normalize_transcript(text).split():
        group = _token_digits(token)
        if group is not None:
            total += len(group)
        else:
            total += sum(1 for char in token if char.isdigit())
    return total


def escalation_decision(
    *,
    model_size: str,
    escalation_model_size: str,
    language: str | None,
    text: str,
) -> bool:
    """Return True when a non-English partial numeric transcript should retry once."""
    if not escalation_model_size or escalation_model_size == model_size:
        return False
    if normalize_language(language) == "en":
        return False
    answer = normalize_transcript(text)
    if not answer or answer.isdigit():
        return False
    return _numeric_content_score(text) > 0


def empty_primary_decision(
    *,
    model_size: str,
    escalation_model_size: str,
    text: str,
) -> bool:
    """Return True when an empty primary transcript should retry once.

    An empty answer is never valid, so trying the escalation model cannot make
    the result worse. A distinct escalation model is required.
    """
    if not escalation_model_size or escalation_model_size == model_size:
        return False
    return not normalize_transcript(text)


def escalated_transcript_is_better(primary: str, escalated: str) -> bool:
    """Choose the escalated transcript only when it contains more digits."""
    return _numeric_content_score(escalated) > _numeric_content_score(primary)


def _confidence_logprob(confidence: TranscriptConfidence | None) -> float | None:
    if not isinstance(confidence, TranscriptConfidence):
        return None
    return confidence.avg_logprob


def word_escalation_decision(
    *,
    model_size: str,
    escalation_model_size: str,
    language: str | None,
    text: str,
    confidence: TranscriptConfidence | None,
) -> bool:
    """Return True for a low-confidence non-English word transcript."""
    if not escalation_model_size or escalation_model_size == model_size:
        return False
    if normalize_language(language) == "en":
        return False
    answer = normalize_transcript(text)
    if not answer or answer.isdigit():
        return False
    if _numeric_content_score(text) > 0:
        return False
    logprob = _confidence_logprob(confidence)
    return logprob is not None and logprob < WORD_ESCALATION_LOGPROB


def escalated_word_is_better(
    primary_confidence: TranscriptConfidence | None,
    escalated_text: str,
    escalated_confidence: TranscriptConfidence | None,
) -> bool:
    """Choose an escalated word transcript only when its confidence is higher."""
    if not normalize_transcript(escalated_text):
        return False
    primary_logprob = _confidence_logprob(primary_confidence)
    escalated_logprob = _confidence_logprob(escalated_confidence)
    if primary_logprob is None or escalated_logprob is None:
        return False
    return escalated_logprob > primary_logprob


def _answer_expression(answer: str) -> str:
    return _ANSWER_JS.replace("__ANSWER__", json.dumps(answer))


def _result_phase(state: str | None) -> str:
    if state == "solved":
        return CaptchaAudioPhase.SOLVED.value
    if state == "absent":
        return CaptchaAudioPhase.ABSENT.value
    if state == "already_solved":
        return CaptchaAudioPhase.ALREADY_SOLVED.value
    if state == "already_absent":
        return CaptchaAudioPhase.ALREADY_ABSENT.value
    return CaptchaAudioPhase.FAILED.value


def _asr_metadata(transcriber: AudioTranscriber | None) -> dict[str, Any] | None:
    """Return non-secret backend provenance for the result payload."""
    if transcriber is None:
        return None
    backend = getattr(transcriber, "backend_name", None)
    if not isinstance(backend, str) or not backend:
        backend = type(transcriber).__name__
    metadata: dict[str, Any] = {"provider": backend}
    model = getattr(transcriber, "model", None)
    if not isinstance(model, str) or not model:
        model = getattr(transcriber, "last_model_size", None)
    if not isinstance(model, str) or not model:
        model = getattr(transcriber, "model_size", None)
    if isinstance(model, str) and model:
        metadata["model"] = model
    attempts = getattr(transcriber, "last_attempts", None)
    if isinstance(attempts, int) and attempts > 0:
        metadata["attempts"] = attempts
    status = getattr(transcriber, "last_status", None)
    if isinstance(status, int):
        metadata["http_status"] = status
    rescue = getattr(transcriber, "last_rescue", None)
    if isinstance(rescue, dict) and rescue:
        metadata["rescue"] = rescue
    return metadata


def _with_provider(
    detected: dict[str, Any],
    *,
    rounds: int,
    state: str | None = None,
    confidence: TranscriptConfidence | None = None,
    language: dict[str, Any] | None = None,
    mute_state: dict[str, Any] | None = None,
    asr: dict[str, Any] | None = None,
) -> dict[str, Any]:
    result = dict(detected)
    result["provider"] = AUDIO_PROVIDER
    result["rounds"] = rounds
    result["phase"] = _result_phase(state or str(detected.get("state") or ""))
    if confidence is not None:
        result["confidence"] = confidence.as_dict()
    if language is not None:
        result["language"] = language
    if mute_state is not None:
        result["mute_state"] = mute_state
    if asr is not None:
        result["asr"] = asr
    return result


def _error_result(
    detected: dict[str, Any],
    code: str,
    message: str,
    *,
    rounds: int = 0,
    confidence: TranscriptConfidence | None = None,
    language: dict[str, Any] | None = None,
    mute_state: dict[str, Any] | None = None,
    asr: dict[str, Any] | None = None,
) -> dict[str, Any]:
    result = _with_provider(
        detected,
        rounds=rounds,
        state="failed",
        confidence=confidence,
        language=language,
        mute_state=mute_state,
        asr=asr,
    )
    result["error"] = {"code": code, "message": message}
    return result


async def _probe(driver: ChallengeDriver) -> dict[str, Any]:
    value = await driver.evaluate(_PROBE_JS)
    if isinstance(value, dict):
        return value
    if isinstance(value, str):
        try:
            parsed = json.loads(value)
        except ValueError:
            return {}
        return parsed if isinstance(parsed, dict) else {}
    return {}


_BLOCKED_MARKERS = (
    "automated queries",
    "we can't process your request right now",
)
_EXPIRED_MARKERS = (
    "try again later",
    "verification challenge expired",
)


def _challenge_failure(body: str) -> CaptchaAudioError | None:
    """Return the typed failure a challenge body already names, if any."""
    lowered = body.lower()
    if any(marker in lowered for marker in _BLOCKED_MARKERS):
        return CaptchaAudioError(
            "captcha_audio_blocked",
            "reCAPTCHA blocked this browser or network with an automated-query warning",
        )
    if any(marker in lowered for marker in _EXPIRED_MARKERS):
        return CaptchaAudioError(
            "captcha_audio_challenge_expired",
            "the reCAPTCHA audio challenge expired",
        )
    return None


async def _wait_with_driver(
    driver: ChallengeDriver,
    *,
    mode: str,
    previous_src: str | None,
    deadline: float,
    clock: Callable[[], float],
) -> dict[str, Any] | None:
    wait_for_probe = getattr(driver, "wait_for_probe", None)
    if not callable(wait_for_probe):
        return None
    remaining = max(0.0, deadline - clock())
    value = wait_for_probe(mode=mode, previous_src=previous_src, timeout_seconds=remaining)
    if inspect.isawaitable(value):
        value = await value
    return value if isinstance(value, dict) and value else None


async def _wait_for_frame_ready(
    driver: ChallengeDriver,
    *,
    deadline: float,
    poll: float,
    sleep: Callable[[float], Awaitable[Any]],
    clock: Callable[[], float],
) -> dict[str, Any]:
    observed = await _wait_with_driver(
        driver,
        mode="frame_ready",
        previous_src=None,
        deadline=deadline,
        clock=clock,
    )
    if observed is not None:
        failure = _challenge_failure(str(observed.get("body") or ""))
        if failure is not None:
            raise failure
        return observed
    probe = await _probe(driver)
    while not (probe.get("has_audio_button") or probe.get("audio_src")) and clock() < deadline:
        failure = _challenge_failure(str(probe.get("body") or ""))
        if failure is not None:
            raise failure
        await sleep(poll)
        probe = await _probe(driver)
    failure = _challenge_failure(str(probe.get("body") or ""))
    if failure is not None:
        raise failure
    return probe


async def _wait_for_audio(
    driver: ChallengeDriver,
    *,
    deadline: float,
    poll: float,
    sleep: Callable[[float], Awaitable[Any]],
    clock: Callable[[], float],
    previous_src: str | None = None,
    timeout_code: str = "captcha_audio_timeout",
    timeout_message: str = "timed out waiting for the reCAPTCHA audio source",
) -> dict[str, Any]:
    observed = await _wait_with_driver(
        driver,
        mode="audio",
        previous_src=previous_src,
        deadline=deadline,
        clock=clock,
    )
    if observed is not None:
        audio_src = str(observed.get("audio_src") or "")
        failure = _challenge_failure(str(observed.get("body") or ""))
        if failure is not None:
            raise failure
        if audio_src and audio_src != previous_src:
            return observed
        raise CaptchaAudioError(timeout_code, timeout_message)
    while clock() < deadline:
        probe = await _probe(driver)
        audio_src = str(probe.get("audio_src") or "")
        if audio_src and audio_src != previous_src:
            return probe
        failure = _challenge_failure(str(probe.get("body") or ""))
        if failure is not None:
            raise failure
        await sleep(poll)
    raise CaptchaAudioError(timeout_code, timeout_message)


async def _wait_for_result(
    detect: Callable[[], Awaitable[dict[str, Any]]],
    *,
    deadline: float,
    poll: float,
    sleep: Callable[[float], Awaitable[Any]],
    clock: Callable[[], float],
) -> dict[str, Any]:
    state = await detect()
    while state.get("state") not in {"solved", "absent"} and clock() < deadline:
        await sleep(poll)
        state = await detect()
    return state


def _decode_audio_payload(payload: Any) -> bytes:
    if not isinstance(payload, str):
        raise CaptchaAudioError("captcha_audio_fetch_failed", "the challenge frame returned no audio payload")
    try:
        parsed = json.loads(payload)
    except ValueError as error:
        raise CaptchaAudioError("captcha_audio_fetch_failed", "the audio payload was not valid JSON") from error
    if not isinstance(parsed, dict):
        raise CaptchaAudioError("captcha_audio_fetch_failed", "the audio payload had an unexpected shape")
    if parsed.get("error"):
        raise CaptchaAudioError(
            "captcha_audio_fetch_failed",
            f"the challenge audio fetch failed: {parsed['error']}",
        )
    encoded = parsed.get("base64")
    if not isinstance(encoded, str) or not encoded:
        raise CaptchaAudioError("captcha_audio_fetch_failed", "the challenge audio was empty")
    try:
        return base64.b64decode(encoded)
    except Exception as error:
        raise CaptchaAudioError("captcha_audio_fetch_failed", "the challenge audio was not valid base64") from error


def _audio_source_timeout() -> float:
    """Return the bounded wait for a fresh audio source in one round."""
    raw = os.environ.get(AUDIO_SOURCE_TIMEOUT_ENV, "")
    try:
        value = float(raw) if raw else DEFAULT_AUDIO_SOURCE_TIMEOUT
    except ValueError:
        value = DEFAULT_AUDIO_SOURCE_TIMEOUT
    return max(1.0, min(value, 120.0))


async def _maybe_reset(driver: ChallengeDriver) -> None:
    reset = getattr(driver, "reset", None)
    if reset is None:
        return
    result = reset()
    if inspect.isawaitable(result):
        await result


async def _capture_mute_state(driver: ChallengeDriver) -> dict[str, Any] | None:
    reader = getattr(driver, "audio_mute_state", None)
    if not callable(reader):
        return None
    try:
        value = reader()
        if inspect.isawaitable(value):
            value = await value
    except Exception:
        return None
    return value if isinstance(value, dict) else None


async def solve_recaptcha_audio(
    detect: Callable[[], Awaitable[dict[str, Any]]],
    *,
    browser_session: Any = None,
    driver: ChallengeDriver | None = None,
    transcriber: AudioTranscriber | None = None,
    max_rounds: int = DEFAULT_MAX_ROUNDS,
    timeout: float = DEFAULT_TIMEOUT,  # noqa: ASYNC109 - bounded deadlines own the timeout
    audio_source_timeout: float | None = None,
    verify_timeout: float = DEFAULT_VERIFY_TIMEOUT,
    poll: float = DEFAULT_POLL,
    sleep: Callable[[float], Awaitable[Any]] = asyncio.sleep,
    clock: Callable[[], float] = time.monotonic,
) -> dict[str, Any]:
    """Solve a detected reCAPTCHA v2 audio challenge with bounded rounds.

    The caller supplies the detection callable and either a challenge driver or
    a browser session. The transcriber defaults to the configured backend. The
    default remains local faster-whisper; set OPENBROWSER_CAPTCHA_ASR_PROVIDER=groq
    and GROQ_API_KEY for the explicit remote backend. The deadline covers
    detection, frame readiness, fetch, transcription, answer, and verification.
    Every failure is returned as a typed result.
    """
    deadline = clock() + max(1.0, timeout)
    if audio_source_timeout is None:
        audio_source_timeout = _audio_source_timeout()
    audio_source_budget = min(max(1.0, float(audio_source_timeout)), max(1.0, timeout))
    rounds = 0
    last_state: dict[str, Any] = {"state": "unknown", "details": []}
    last_confidence: TranscriptConfidence | None = None
    last_asr: dict[str, Any] | None = None
    forced_language: dict[str, Any] | None = None
    mute_state: dict[str, Any] | None = None
    try:
        detected = await detect()
        last_state = detected
        if detected.get("state") != "needs_human":
            state = str(detected.get("state") or "")
            phase_state = "already_solved" if state == "solved" else "already_absent" if state == "absent" else state
            return _with_provider(
                detected,
                rounds=0,
                state=phase_state,
                language=forced_language,
                mute_state=mute_state,
                asr=last_asr,
            )

        details = detected.get("details")
        # A supplied driver is the interactive solver's handoff of a selected
        # reCAPTCHA challenge. A fresh page-wide scan can omit that frame, so
        # the hCaptcha veto applies only when this solver discovers the
        # challenge itself.
        unsupported = audio_unsupported_provider(details) if driver is None else None
        if unsupported is not None:
            return _error_result(
                detected,
                "captcha_audio_provider_unsupported",
                (
                    f"{unsupported} does not expose a current audio challenge; "
                    "use provider=interactive, the accessibility challenge, or a configured provider"
                ),
                language=forced_language,
                mute_state=mute_state,
                asr=last_asr,
            )

        sitekey = None
        if isinstance(details, list):
            for detail in details:
                if (
                    isinstance(detail, dict)
                    and detail.get("provider") == "recaptcha"
                    and isinstance(detail.get("sitekey"), str)
                    and detail["sitekey"].strip()
                ):
                    sitekey = detail["sitekey"].strip()
                    break

        if driver is None:
            if browser_session is None:
                return _error_result(
                    detected,
                    "captcha_audio_not_configured",
                    "a browser session is required for the audio solver",
                    language=forced_language,
                    mute_state=mute_state,
                    asr=last_asr,
                )
            driver = CdpChallengeDriver(browser_session, sitekey=sitekey)
        if transcriber is None:
            transcriber = create_audio_transcriber()
        last_asr = _asr_metadata(transcriber)
        if last_asr is not None:
            LOGGER.info("captcha audio ASR backend=%s model=%s", last_asr.get("provider"), last_asr.get("model"))
        if force_english_enabled():
            force = getattr(driver, "force_language", None)
            if callable(force):
                forced = force("en")
                if inspect.isawaitable(forced):
                    forced = await forced
                if isinstance(forced, dict):
                    forced_language = forced
                    if forced_language.get("forced"):
                        LOGGER.info("captcha audio challenge language forced to en")

        previous_audio_src: str | None = None
        for rounds in range(1, max(1, max_rounds) + 1):
            if rounds > 1:
                reset_widget = getattr(driver, "reset_widget", None)
                if callable(reset_widget):
                    reset = reset_widget()
                    if inspect.isawaitable(reset):
                        reset = await reset
                    if reset is True:
                        LOGGER.info("captcha audio widget reset through grecaptcha.reset")
                reopened = False
                reopen = getattr(driver, "reopen_challenge", None)
                if callable(reopen):
                    reopen_timeout = max(1.0, min(CHALLENGE_REOPEN_TIMEOUT, deadline - clock()))
                    reopened = reopen(timeout=reopen_timeout)
                    if inspect.isawaitable(reopened):
                        reopened = await reopened
                    if reopened:
                        LOGGER.info("captcha audio challenge reopened after reset")
                if not reopened:
                    await _maybe_reset(driver)
                    try:
                        reloaded = await driver.evaluate(_CLICK_RELOAD_JS)
                    except CaptchaAudioError as error:
                        if error.code not in {"captcha_audio_frame_error", "captcha_audio_frame_missing"}:
                            raise
                        reloaded = False
                    if reloaded:
                        await sleep(poll)
            if clock() >= deadline:
                raise CaptchaAudioError("captcha_audio_timeout", "the audio challenge deadline expired")
            round_deadline = min(deadline, clock() + audio_source_budget)
            probe = await _wait_for_frame_ready(driver, deadline=round_deadline, poll=poll, sleep=sleep, clock=clock)
            audio_src = str(probe.get("audio_src") or "")
            stale = rounds > 1 and previous_audio_src is not None and audio_src == previous_audio_src
            if not audio_src or stale:
                if probe.get("has_audio_button"):
                    click_audio = getattr(driver, "click_audio", None)
                    if callable(click_audio):
                        clicked = click_audio()
                        if inspect.isawaitable(clicked):
                            await clicked
                    else:
                        await driver.evaluate(_CLICK_AUDIO_JS)
                    try:
                        probe = await _wait_for_audio(
                            driver,
                            deadline=round_deadline,
                            poll=poll,
                            sleep=sleep,
                            clock=clock,
                            previous_src=previous_audio_src if stale else None,
                            timeout_code="captcha_audio_source_missing",
                            timeout_message="the audio challenge did not expose an audio source",
                        )
                    except CaptchaAudioError as error:
                        if error.code != "captcha_audio_source_missing":
                            raise
                        if rounds < max(1, max_rounds) and clock() < deadline:
                            LOGGER.info("captcha audio source missing, retrying round=%s", rounds)
                            continue
                        if clock() >= deadline:
                            raise CaptchaAudioError(
                                "captcha_audio_timeout", "the audio challenge deadline expired"
                            ) from error
                        raise CaptchaAudioError(
                            "captcha_audio_unavailable",
                            "the audio challenge did not expose an audio source after the round bound",
                        ) from error
                    audio_src = str(probe.get("audio_src") or "")
                elif not audio_src:
                    if rounds < max(1, max_rounds) and clock() < deadline:
                        LOGGER.info("captcha audio frame not ready, retrying round=%s", rounds)
                        continue
                    if clock() >= deadline:
                        raise CaptchaAudioError("captcha_audio_timeout", "the audio challenge deadline expired")
                    raise CaptchaAudioError(
                        "captcha_audio_frame_not_ready",
                        "the reCAPTCHA challenge frame has no audio challenge button",
                    )
            else:
                click_play = getattr(driver, "click_play_if_available", None)
                if callable(click_play):
                    played = click_play()
                    if inspect.isawaitable(played):
                        await played
            previous_audio_src = audio_src or previous_audio_src
            if clock() >= deadline:
                raise CaptchaAudioError("captcha_audio_timeout", "the audio challenge deadline expired")
            payload = await driver.evaluate(_FETCH_AUDIO_JS)
            try:
                audio = _decode_audio_payload(payload)
            except CaptchaAudioError as error:
                if error.code == "captcha_audio_fetch_failed":
                    if rounds < max(1, max_rounds):
                        LOGGER.info("captcha audio fetch failed, retrying round=%s", rounds)
                        continue
                    raise CaptchaAudioError(
                        "captcha_audio_unavailable",
                        "the audio challenge did not return a usable audio payload after the round bound",
                    ) from error
                raise
            if clock() >= deadline:
                raise CaptchaAudioError("captcha_audio_timeout", "the audio challenge deadline expired")
            forced_to = str((forced_language or {}).get("to") or "")
            if forced_to:
                language = normalize_language(forced_to)
            else:
                resolver = getattr(driver, "resolve_audio_language", None)
                language = (
                    normalize_language(str(resolver()))
                    if callable(resolver)
                    else normalize_language(os.environ.get(AUDIO_LANGUAGE_ENV))
                )
            set_language = getattr(transcriber, "set_language", None)
            if callable(set_language):
                set_language(language)
            set_round = getattr(transcriber, "set_round", None)
            if callable(set_round):
                set_round(rounds)
            transcript = normalize_transcript(await transcriber.transcribe(audio, language=language))
            last_confidence = getattr(transcriber, "last_confidence", None)
            last_asr = _asr_metadata(transcriber)
            if english_fallback_enabled() and language != "en" and needs_english_retry(transcript, last_confidence):
                english = normalize_transcript(await transcriber.transcribe(audio, language="en"))
                english_confidence = getattr(transcriber, "last_confidence", None)
                last_asr = _asr_metadata(transcriber)
                if english_retry_is_better(transcript, last_confidence, english, english_confidence):
                    LOGGER.info("captcha audio English fallback replaced the transcript")
                    transcript = english
                    last_confidence = english_confidence
            if not transcript:
                if rounds < max(1, max_rounds):
                    LOGGER.info("captcha audio empty transcript, retrying round=%s", rounds)
                    continue
                raise CaptchaAudioError(
                    "captcha_audio_transcription_empty",
                    "speech recognition returned an empty transcript",
                )
            if (
                confidence_gate_enabled()
                and isinstance(last_confidence, TranscriptConfidence)
                and confidence_is_low(last_confidence)
            ):
                if rounds < max(1, max_rounds):
                    LOGGER.info("captcha audio low confidence retry round=%s", rounds)
                    continue
                raise CaptchaAudioError(
                    "captcha_audio_low_confidence",
                    "speech recognition confidence stayed below the gate",
                )
            if clock() >= deadline:
                raise CaptchaAudioError("captcha_audio_timeout", "the audio challenge deadline expired")
            submit_answer = getattr(driver, "submit_answer", None)
            if callable(submit_answer):
                submitted = submit_answer(transcript)
                if inspect.isawaitable(submitted):
                    submitted = await submitted
            else:
                submitted = await driver.evaluate(_answer_expression(transcript))
            if submitted is not True:
                raise CaptchaAudioError(
                    "captcha_audio_answer_failed",
                    "the challenge response field or verify button is missing",
                )
            last_state = await _wait_for_result(
                detect,
                deadline=min(deadline, clock() + max(1.0, verify_timeout)),
                poll=poll,
                sleep=sleep,
                clock=clock,
            )
            if last_state.get("state") in {"solved", "absent"}:
                mute_state = await _capture_mute_state(driver)
                return _with_provider(
                    last_state,
                    rounds=rounds,
                    confidence=last_confidence,
                    language=forced_language,
                    mute_state=mute_state,
                    asr=last_asr,
                )
        raise CaptchaAudioError(
            "captcha_audio_rounds_exhausted",
            f"the audio challenge was not solved after {max(1, max_rounds)} rounds",
        )
    except CaptchaAudioError as error:
        LOGGER.info("captcha audio solve failed code=%s", error.code)
        mute_state = await _capture_mute_state(driver) if driver is not None else None
        return _error_result(
            last_state,
            error.code,
            error.message,
            rounds=rounds,
            confidence=last_confidence,
            language=forced_language,
            mute_state=mute_state,
            asr=last_asr,
        )
    except Exception as error:
        LOGGER.info("captcha audio solve failed unexpected=%s", type(error).__name__)
        mute_state = await _capture_mute_state(driver) if driver is not None else None
        return _error_result(
            last_state,
            "captcha_audio_unexpected_error",
            f"{type(error).__name__}: {error}",
            rounds=rounds,
            confidence=last_confidence,
            language=forced_language,
            mute_state=mute_state,
            asr=last_asr,
        )
