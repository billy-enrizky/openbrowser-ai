"""The merged ready-and-scroll result parser keeps scroll data and drops junk."""

from __future__ import annotations

import pytest

from openbrowser.dom.service import iframe_scroll_positions_from_value


def test_merged_shape_round_trips_scroll_data():
    value = {
        "readyState": "complete",
        "scrolls": {"0": {"scrollTop": 100, "scrollLeft": 0}, "1": {"scrollTop": 5, "scrollLeft": 7}},
    }
    assert iframe_scroll_positions_from_value(value) == {
        "0": {"scrollTop": 100, "scrollLeft": 0},
        "1": {"scrollTop": 5, "scrollLeft": 7},
    }


def test_numeric_frame_keys_become_strings():
    value = {"readyState": "complete", "scrolls": {0: {"scrollTop": 1, "scrollLeft": 2}}}
    assert iframe_scroll_positions_from_value(value) == {"0": {"scrollTop": 1, "scrollLeft": 2}}


def test_old_flat_shape_is_not_treated_as_scrolls():
    flat = {"0": {"scrollTop": 100, "scrollLeft": 0}}
    assert iframe_scroll_positions_from_value(flat) == {}


@pytest.mark.parametrize(
    "value",
    [
        None,
        "complete",
        [],
        {},
        {"readyState": "complete"},
        {"scrolls": None},
        {"scrolls": []},
        {"scrolls": {"0": "x"}},
        {"scrolls": {"0": {"scrollTop": 1}, "1": None}},
    ],
)
def test_invalid_shapes_are_empty_and_never_raise(value):
    result = iframe_scroll_positions_from_value(value)
    assert isinstance(result, dict)
    assert all(isinstance(entry, dict) for entry in result.values())
