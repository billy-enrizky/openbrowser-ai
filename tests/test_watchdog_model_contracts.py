"""Validated watchdog construction, state isolation, and model lifecycle contracts."""

from __future__ import annotations

from typing import ClassVar
from unittest.mock import MagicMock

import pytest
from bubus import EventBus
from pydantic import Field, PrivateAttr, ValidationError

from openbrowser.browser.session import BrowserSession
from openbrowser.browser.watchdog_base import BaseWatchdog


class ContractWatchdog(BaseWatchdog):
    retry_count: int = Field(default=2, ge=1)
    items: list[int] = Field(default=[])
    _private_items: list[int] = PrivateAttr(default=[])


def dependencies():
    return {"event_bus": EventBus(), "browser_session": MagicMock(spec=BrowserSession)}


@pytest.mark.parametrize("name", ["event_bus", "browser_session"])
@pytest.mark.parametrize("invalid", [None, "not-a-dependency", 1])
def test_constructor_validates_dependency_types(name, invalid):
    values = dependencies()
    values[name] = invalid

    with pytest.raises(ValidationError):
        ContractWatchdog(**values)


def test_field_constraints_are_validated():
    with pytest.raises(ValidationError):
        ContractWatchdog(**dependencies(), retry_count=0)


def test_field_values_keep_model_coercion():
    watchdog = ContractWatchdog(**dependencies(), retry_count="3")

    assert watchdog.retry_count == 3
    assert type(watchdog.retry_count) is int


def test_undeclared_public_assignment_is_rejected():
    watchdog = ContractWatchdog(**dependencies())

    with pytest.raises(ValueError):
        watchdog.misspelled_state = True


def test_mutable_field_defaults_are_isolated():
    first = ContractWatchdog(**dependencies())
    second = ContractWatchdog(**dependencies())
    first.items.append(7)

    assert second.items == []


def test_mutable_private_defaults_are_isolated():
    first = ContractWatchdog(**dependencies())
    second = ContractWatchdog(**dependencies())
    first._private_items.append(7)

    assert second._private_items == []


def test_subclass_override_replaces_inherited_default():
    class OverriddenWatchdog(ContractWatchdog):
        retry_count: int = 7

    watchdog = OverriddenWatchdog(**dependencies())

    assert watchdog.retry_count == 7


def test_class_variables_cannot_be_supplied_as_fields():
    class WithClassVariable(BaseWatchdog):
        concurrency: ClassVar[int] = 2

    with pytest.raises(ValidationError):
        WithClassVariable(**dependencies(), concurrency=3)


def test_model_construct_runs_post_init():
    class WithPostInit(BaseWatchdog):
        _initialized: bool = PrivateAttr(default=False)

        def model_post_init(self, context):
            self._initialized = True

    watchdog = WithPostInit.model_construct(**dependencies())

    assert watchdog._initialized is True


def test_model_construct_ignores_forbidden_extra_fields():
    watchdog = ContractWatchdog.model_construct(**dependencies(), unknown=1)

    assert not hasattr(watchdog, "unknown")


def test_model_dump_keeps_public_field_serialization():
    watchdog = ContractWatchdog(**dependencies(), retry_count=4, items=[1, 2])

    assert watchdog.model_dump(exclude={"event_bus", "browser_session"}) == {"retry_count": 4, "items": [1, 2]}
