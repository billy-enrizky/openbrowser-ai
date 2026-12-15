from collections.abc import Mapping
from typing import Generic, Literal, TypeVar

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from openbrowser.tools.action_readiness import (
	ActionReadinessCode,
	ActionReadinessError,
	normalize_optional_index,
	validate_index_value,
)


class IndexedAction(BaseModel):
	"""Base for actions that require a 1-based element index from browser state.

	Inheriting validates the index value at the model boundary. A custom
	handler that also needs state readiness must call
	``require_element_index(index, selector_map=...)`` from its service path.
	Actions may use an ``index`` field for a different, possibly 0-based
	purpose without inheriting this class.
	"""

	@model_validator(mode='before')
	@classmethod
	def _validate_index_readiness(cls, data):
		if not isinstance(data, Mapping) or isinstance(data, cls):
			return data
		normalized = dict(data)
		field = cls.model_fields.get('index')
		if 'index' not in normalized:
			if field is not None and field.is_required():
				raise ActionReadinessError(
					ActionReadinessCode.MISSING,
					'index is required, but it was omitted.',
					action=cls.__name__,
				)
			return normalized
		normalized['index'] = validate_index_value(normalized['index'], action=cls.__name__)
		return normalized


class OptionalIndexedAction(BaseModel):
	"""Base for actions with an optional index; 0 keeps the action's sentinel."""

	@field_validator('index', mode='before', check_fields=False)
	@classmethod
	def _validate_optional_index(cls, value):
		return normalize_optional_index(value, action=cls.__name__, sentinel=0)


# Action Input Models
class ExtractAction(BaseModel):
	query: str
	extract_links: bool = Field(
		default=False, description='Set True to true if the query requires links, else false to safe tokens'
	)
	start_from_char: int = Field(
		default=0, description='Use this for long markdowns to start from a specific character (not index in browser_state)'
	)


class BrowserWebSearchAction(BaseModel):
	query: str
	engine: str = Field(
		default='duckduckgo', description='duckduckgo, google, bing (use duckduckgo by default because less captchas)'
	)


# Backward compatibility alias
SearchAction = BrowserWebSearchAction


class NavigateAction(BaseModel):
	url: str
	new_tab: bool = Field(default=False)
	wait_until: str | None = Field(
		default=None,
		description="Navigation readiness: load or domcontentloaded.",
	)
	timeout_ms: int | None = Field(
		default=None,
		ge=1,
		description="Optional navigation deadline in milliseconds.",
	)


# Backward compatibility alias
GoToUrlAction = NavigateAction


class ClickElementAction(IndexedAction):
	index: int = Field(ge=1, description='from browser_state. All interactive elements work except <select> or file inputs.')
	# expect_download: bool = Field(default=False, description='set True if expecting a download, False otherwise')  # moved to downloads_watchdog.py
	# click_count: int = 1  # TODO


class InputTextAction(IndexedAction):
	index: int = Field(ge=1, description='1-based index from browser_state')
	text: str
	clear: bool = Field(default=True, description='1=clear, 0=append')


class DoneAction(BaseModel):
	text: str = Field(description='Final user message in the format the user requested')
	success: bool = Field(default=True, description='True if user_request completed successfully')
	files_to_display: list[str] | None = Field(default=[])


T = TypeVar('T', bound=BaseModel)


class StructuredOutputAction(BaseModel, Generic[T]):
	success: bool = Field(default=True, description='True if user_request completed successfully')
	data: T = Field(description='The actual output data matching the requested schema')


class SwitchTabAction(BaseModel):
	tab_id: str = Field(
		min_length=4,
		description='Tab ID from browser state (4-char suffix) or a full CDP target ID',
	)


class CloseTabAction(BaseModel):
	tab_id: str = Field(
		min_length=4,
		description='Tab ID from browser state (4-char suffix) or a full CDP target ID',
	)


class ScrollAction(OptionalIndexedAction):
	down: bool = Field(description='down=True=scroll down, down=False scroll up')
	pages: float = Field(default=1.0, description='0.5=half page, 1=full page, 10=to bottom/top')
	index: int | None = Field(
		default=None,
		description='Optional 1-based element index to scroll within a specific container. 0 scrolls the whole page.',
	)


class SendKeysAction(BaseModel):
	keys: str = Field(description='keys (Escape, Enter, PageDown) or shortcuts (Control+o)')


class UploadFileAction(IndexedAction):
	index: int = Field(ge=1, description='1-based index of the file input from browser_state')
	path: str


class ExtractPageContentAction(BaseModel):
	value: str


class NoParamsAction(BaseModel):
	model_config = ConfigDict(extra='ignore')


class GetDropdownOptionsAction(IndexedAction):
	index: int = Field(ge=1, description='1-based index of the dropdown from browser_state')


class SelectDropdownOptionAction(IndexedAction):
	index: int = Field(ge=1, description='1-based index of the dropdown from browser_state')
	text: str = Field(description='exact text/value')


class ClickXYAction(BaseModel):
	"""Click using CSS viewport coordinates for no-index browser targets."""

	x: float = Field(ge=0, description='CSS viewport x pixel from screenshot')
	y: float = Field(ge=0, description='CSS viewport y pixel from screenshot')
	button: Literal['left', 'right', 'middle'] = Field(default='left', description='mouse button')
	click_count: int = Field(default=1, ge=1, le=3, description='1=single, 2=double, 3=triple')


class ScrollXYAction(BaseModel):
	"""Wheel scroll using CSS viewport coordinates for no-index browser targets."""

	x: float = Field(ge=0, description='CSS viewport x pixel anchor for wheel event')
	y: float = Field(ge=0, description='CSS viewport y pixel anchor for wheel event')
	delta_x: int = Field(default=0, description='horizontal wheel delta in CSS px, positive is right')
	delta_y: int = Field(default=0, description='vertical wheel delta in CSS px, positive is down')


class HoverXYAction(BaseModel):
	"""Move the pointer using CSS viewport coordinates for no-index browser targets."""

	x: float = Field(ge=0, description='CSS viewport x pixel from screenshot')
	y: float = Field(ge=0, description='CSS viewport y pixel from screenshot')
