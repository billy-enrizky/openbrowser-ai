"""CAPTCHA detection state mapping and namespace exposure."""

from unittest.mock import MagicMock

from openbrowser.browser.captcha import captcha_state, normalize_captcha_result
from openbrowser.code_use.namespace import create_namespace


def test_state_mapping():
    assert captcha_state(False, False) == "absent"
    assert captcha_state(True, False) == "needs_human"
    assert captcha_state(True, True) == "solved"
    assert captcha_state(False, True) == "solved"


def test_normalize_shapes():
    assert normalize_captcha_result({"present": True, "solved": False, "providers": ["turnstile"]}) == {
        "state": "needs_human",
        "present": True,
        "solved": False,
        "providers": ["turnstile"],
    }
    assert normalize_captcha_result({"present": False, "solved": False})["state"] == "absent"
    assert normalize_captcha_result(None) == {"state": "absent", "present": False, "solved": False, "providers": []}
    assert normalize_captcha_result({"present": "yes", "solved": 1, "providers": "bad"}) == {
        "state": "solved",
        "present": True,
        "solved": True,
        "providers": [],
    }


def test_namespace_exposes_detect_captcha():
    namespace = create_namespace(MagicMock())
    assert callable(namespace["detect_captcha"])
