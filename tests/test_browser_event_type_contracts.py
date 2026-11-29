"""Browser events retain their public parameterized Bubus base classes."""

from __future__ import annotations

import pytest
from bubus import BaseEvent

from openbrowser.browser import events
from openbrowser.browser.views import BrowserStateSummary


@pytest.mark.parametrize(
    ("event_class", "result_type"),
    [
        (events.NavigateToUrlEvent, None),
        (events.SwitchTabEvent, str),
        (events.CloseTabEvent, None),
        (events.ScreenshotEvent, str),
        (events.BrowserStateRequestEvent, BrowserStateSummary),
        (events.GoBackEvent, str),
        (events.GoForwardEvent, str),
        (events.RefreshEvent, str),
        (events.WaitEvent, None),
        (events.SendKeysEvent, None),
        (events.ScrollToTextEvent, None),
        (events.BrowserLaunchEvent, events.BrowserLaunchResult),
    ],
)
def test_event_retains_its_typed_base(event_class, result_type):
    assert issubclass(event_class, BaseEvent[result_type])


def test_screenshot_instance_retains_its_typed_base():
    assert isinstance(events.ScreenshotEvent(), BaseEvent[str])


def test_navigation_instance_retains_its_typed_base():
    assert isinstance(events.NavigateToUrlEvent(url="about:blank"), BaseEvent[None])


def test_public_base_event_alias_is_unchanged():
    assert events.BaseEvent is BaseEvent
