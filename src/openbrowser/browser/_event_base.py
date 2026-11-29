"""Deferred-build generic base for OpenBrowser's bubus event models.

Pydantic eagerly constructs schemas for intermediate ``BaseEvent[T]`` generic
specializations unless the generic base itself enables ``defer_build=True``.
Inheriting from ``_DeferredBaseEvent[T]`` keeps ``issubclass(cls, BaseEvent)``
and ``bubus.models._extract_basemodel_generic_arg(cls)`` intact while avoiding
dozens of eager schema builds during module import.
"""

from __future__ import annotations

from typing import Any

from bubus import BaseEvent
from bubus.models import T_EventResultType
from pydantic import ConfigDict


class _DeferredBaseEvent(BaseEvent[T_EventResultType], defer_build=True):
    """Deferred-build generic BaseEvent base whose specializations map to BaseEvent."""

    model_config = ConfigDict(defer_build=True)

    @classmethod
    def __class_getitem__(cls, params: Any) -> Any:
        specialized = super().__class_getitem__(params)
        if cls is _DeferredBaseEvent:
            metadata = getattr(specialized, "__pydantic_generic_metadata__", None)
            if isinstance(metadata, dict) and metadata.get("origin") is _DeferredBaseEvent:
                updated = dict(metadata)
                updated["origin"] = BaseEvent
                specialized.__pydantic_generic_metadata__ = updated  # type: ignore[attr-defined]
        return specialized
