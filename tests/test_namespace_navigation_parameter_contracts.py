"""The lazy navigation path must accept and reject the same values as its action model."""

from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest
from pydantic import ValidationError

from openbrowser.browser.session import BrowserSession
from openbrowser.code_use.namespace import create_namespace
from openbrowser.tools.views import NavigateAction

URL = "http://127.0.0.1:1/not-requested"


@pytest.mark.parametrize(
    "value",
    [
        False,
        True,
        0,
        1,
        -1,
        2,
        0.0,
        1.0,
        2.0,
        float("nan"),
        float("inf"),
        None,
        "false",
        "f",
        "n",
        "no",
        "off",
        "FALSE",
        "0",
        "true",
        "t",
        "y",
        "yes",
        "on",
        "TRUE",
        "1",
        "",
        "none",
        "new",
        " false ",
        " true ",
        b"false",
        b"true",
        b"0",
        b"1",
        [],
        {},
    ],
)
@pytest.mark.asyncio
async def test_new_tab_matches_navigate_action(value):
    browser = MagicMock(spec=BrowserSession)
    browser.browser_profile = SimpleNamespace(downloads_path=None)
    browser.navigate_to = AsyncMock()
    namespace = create_namespace(browser_session=browser, tools=None)

    try:
        expected = NavigateAction(url=URL, new_tab=value)
    except ValidationError:
        with pytest.raises(ValueError, match="Invalid parameters for navigate"):
            await namespace["navigate"](URL, new_tab=value)
        browser.navigate_to.assert_not_awaited()
    else:
        await namespace["navigate"](URL, new_tab=value)
        browser.navigate_to.assert_awaited_once_with(URL, new_tab=expected.new_tab)
        assert browser.navigate_to.await_args.kwargs["new_tab"] is expected.new_tab
    finally:
        await namespace["_close_http_client"]()
