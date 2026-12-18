"""The agent EventBus name must stay a valid identifier for every task id."""

import pytest
from bubus import EventBus

from openbrowser.agent.service import _agent_eventbus_suffix


def test_uuid_suffix_with_a_hyphen_is_sanitized():
    suffix = _agent_eventbus_suffix("task-001")

    assert suffix == "_001"
    bus = EventBus(name=f"Agent_{suffix}")
    assert bus.name == "Agent__001"


def test_raw_hyphen_suffix_is_rejected():
    with pytest.raises(AssertionError):
        EventBus(name="Agent_-001")


def test_leading_digit_gets_a_letter_prefix():
    assert _agent_eventbus_suffix("abc1234") == "a1234"
    assert _agent_eventbus_suffix("6f1c2a9e-0000-0000-0000-000000000001") == "a0001"
