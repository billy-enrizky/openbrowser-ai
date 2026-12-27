"""Page class for page-level operations."""

import asyncio
import json
from collections.abc import Awaitable
from pathlib import Path
from typing import TYPE_CHECKING, Any, TypeVar

from pydantic import BaseModel

from openbrowser.actor.screenshot_io import write_screenshot_data
from openbrowser.actor.utils import get_key_info
from openbrowser.browser.navigation import (
    DocumentSnapshot,
    NavigationError,
    NavigationTimeoutError,
    WaitUntil,
    await_document_ready,
    read_document_snapshot,
    validate_actor_wait_until,
)
from openbrowser.dom.serializer.serializer import DOMTreeSerializer
from openbrowser.dom.service import DomService
from openbrowser.js_source import classify_evaluate_source
from openbrowser.llm.messages import SystemMessage, UserMessage

T = TypeVar('T', bound=BaseModel)

if TYPE_CHECKING:
	from cdp_use.cdp.dom.commands import (
		DescribeNodeParameters,
		QuerySelectorAllParameters,
	)
	from cdp_use.cdp.emulation.commands import SetDeviceMetricsOverrideParameters
	from cdp_use.cdp.input.commands import (
		DispatchKeyEventParameters,
	)
	from cdp_use.cdp.page.commands import CaptureScreenshotParameters, NavigateParameters, NavigateToHistoryEntryParameters
	from cdp_use.cdp.runtime.commands import EvaluateParameters
	from cdp_use.cdp.target.commands import (
		AttachToTargetParameters,
		GetTargetInfoParameters,
	)
	from cdp_use.cdp.target.types import TargetInfo

	from openbrowser.browser.session import BrowserSession
	from openbrowser.llm.base import BaseChatModel

	from .element import Element
	from .mouse import Mouse


class Page:
	"""Page operations (tab or iframe)."""

	def __init__(
		self, browser_session: 'BrowserSession', target_id: str, session_id: str | None = None, llm: 'BaseChatModel | None' = None
	):
		self._browser_session = browser_session
		self._client = browser_session.cdp_client
		self._target_id = target_id
		self._session_id: str | None = session_id
		self._mouse: 'Mouse | None' = None

		self._llm = llm

	async def _ensure_session(self) -> str:
		"""Ensure we have a session ID for this target."""
		if not self._session_id:
			params: 'AttachToTargetParameters' = {'targetId': self._target_id, 'flatten': True}
			result = await self._client.send.Target.attachToTarget(params)
			self._session_id = result['sessionId']

			# Enable the domains the actor needs. The Runtime domain stays
			# disabled: evaluate and callFunctionOn work without it, and enabling
			# the domain is a known automation signal that the native attach paths
			# already avoid.
			import asyncio

			await asyncio.gather(
				self._client.send.Page.enable(session_id=self._session_id),
				self._client.send.DOM.enable(session_id=self._session_id),
				self._client.send.Network.enable(session_id=self._session_id),
			)

		return self._session_id

	@property
	async def session_id(self) -> str:
		"""Get the session ID for this target.

		@dev Pass this to an arbitrary CDP call
		"""
		return await self._ensure_session()

	@property
	async def mouse(self) -> 'Mouse':
		"""Get the mouse interface for this target."""
		if not self._mouse:
			session_id = await self._ensure_session()
			from .mouse import Mouse

			self._mouse = Mouse(self._browser_session, session_id, self._target_id)
		return self._mouse

	def _invalidate_document_cache(self, reason: str) -> None:
		"""Fence the session cache before a document-changing command."""
		invalidate = getattr(self._browser_session, 'invalidate_dom_cache', None)
		if callable(invalidate):
			invalidate(target_id=self._target_id, reason=reason)

	async def _read_document_baseline(
		self, session_id: str, *, deadline: float
	) -> DocumentSnapshot | None:
		remaining = deadline - asyncio.get_running_loop().time()
		if remaining <= 0:
			return None
		try:
			return await asyncio.wait_for(
				read_document_snapshot(self._client, session_id),
				timeout=min(2.0, remaining),
			)
		except Exception:
			return None

	def _navigation_timeout(
		self, requested_url: str | None, timeout_seconds: float
	) -> NavigationTimeoutError:
		return NavigationTimeoutError(
			f'Actor navigation on target {self._target_id} to '
			f'{requested_url or "the current entry"} did not complete within '
			f'{timeout_seconds:g}s (command or document did not answer).'
		)

	async def _run_bounded(
		self,
		awaitable: Awaitable[DocumentSnapshot | None],
		*,
		requested_url: str | None,
		timeout_seconds: float,
		deadline: float,
	) -> DocumentSnapshot | None:
		"""Bound the command and the document wait by one deadline."""
		remaining = deadline - asyncio.get_running_loop().time()
		if remaining <= 0:
			raise self._navigation_timeout(requested_url, timeout_seconds)
		try:
			async with asyncio.timeout(remaining):
				return await awaitable
		except NavigationTimeoutError:
			raise
		except TimeoutError as error:
			raise self._navigation_timeout(requested_url, timeout_seconds) from error

	async def _await_navigation(
		self,
		response: Any,
		session_id: str,
		*,
		requested_url: str | None,
		baseline: DocumentSnapshot | None,
		wait_until: WaitUntil,
		timeout_seconds: float,
	) -> DocumentSnapshot | None:
		if not isinstance(response, dict):
			raise NavigationError('Page.navigate returned a malformed response')
		if response.get('isDownload') is True:
			return None
		error_text = response.get('errorText')
		if error_text:
			raise NavigationError(str(error_text))
		raw_loader = response.get('loaderId')
		expected_loader = raw_loader if isinstance(raw_loader, str) and raw_loader else None
		return await await_document_ready(
			self._client,
			session_id,
			target_id=self._target_id,
			baseline=baseline,
			requested_url=requested_url,
			expected_loader=expected_loader,
			wait_until=wait_until,
			timeout_seconds=timeout_seconds,
		)

	async def reload(
		self, *, wait_until: WaitUntil = 'load', timeout_seconds: float = 30.0
	) -> DocumentSnapshot | None:
		"""Reload and wait for wait_until (default load) within timeout_seconds (default 30)."""
		validate_actor_wait_until(wait_until)
		loop = asyncio.get_running_loop()
		deadline = loop.time() + max(0.01, timeout_seconds)
		try:
			async with asyncio.timeout(max(0.01, timeout_seconds)):
				session_id = await self._ensure_session()
				baseline = await self._read_document_baseline(session_id, deadline=deadline)
				if baseline is None:
					raise NavigationError(
						'Cannot establish the current document before reload; '
						'Page.getFrameTree did not answer'
					)
				self._invalidate_document_cache('page_actor_navigation')

				async def run() -> DocumentSnapshot:
					await self._client.send.Page.reload(session_id=session_id)
					return await await_document_ready(
						self._client,
						session_id,
						target_id=self._target_id,
						baseline=baseline,
						requested_url=None,
						wait_until=wait_until,
						timeout_seconds=max(0.01, deadline - loop.time() - 0.01),
					)

				return await self._run_bounded(
					run(),
					requested_url=None,
					timeout_seconds=timeout_seconds,
					deadline=deadline,
				)
		except NavigationTimeoutError:
			raise
		except TimeoutError as error:
			raise self._navigation_timeout(None, timeout_seconds) from error

	async def get_element(self, backend_node_id: int) -> 'Element':
		"""Get an element by its backend node ID."""
		session_id = await self._ensure_session()

		from .element import Element as Element_

		return Element_(self._browser_session, backend_node_id, session_id, target_id=self._target_id)

	async def evaluate(self, page_function: str, *args) -> str:
		"""Execute JavaScript in the target.

		Args:
			page_function: JavaScript arrow function, async arrow function, or IIFE expression.
			*args: Arguments to pass to an arrow function. IIFEs do not accept extra arguments.

		Returns:
			String representation of the JavaScript execution result.
			Objects and arrays are JSON-stringified.
		"""
		# Clean, classify, and reject invalid sources before any browser-side action.
		page_function = self._fix_javascript_string(page_function)
		source_kind = classify_evaluate_source(page_function)

		if source_kind == 'iife':
			if args:
				raise ValueError(
					'IIFEs are already invoked and do not accept extra evaluate arguments; '
					"pass an arrow function such as '(x) => x' instead."
				)
			expression = page_function
		elif source_kind == 'arrow':
			if args:
				arg_strs = [json.dumps(arg) for arg in args]
				expression = f'({page_function})({", ".join(arg_strs)})'
			else:
				expression = f'({page_function})()'
		else:
			raise ValueError(
				'JavaScript code must be an arrow function or an IIFE, for example '
				f"'() => document.title' or '(() => document.title)()'. Got: {page_function[:60]}..."
			)

		session_id = await self._ensure_session()
		mark = getattr(self._browser_session, 'mark_dom_cache_provisional', None)
		if callable(mark):
			mark(target_id=self._target_id, reason='page_actor_evaluate')

		params: 'EvaluateParameters' = {'expression': expression, 'returnByValue': True, 'awaitPromise': True}
		result = await self._client.send.Runtime.evaluate(
			params,
			session_id=session_id,
		)

		if 'exceptionDetails' in result:
			raise RuntimeError(f'JavaScript evaluation failed: {result["exceptionDetails"]}')

		value = result.get('result', {}).get('value')

		# Always return string representation
		if value is None:
			return ''
		elif isinstance(value, str):
			return value
		else:
			# Convert objects, numbers, booleans to string
			try:
				return json.dumps(value) if isinstance(value, (dict, list)) else str(value)
			except (TypeError, ValueError):
				return str(value)

	def _fix_javascript_string(self, js_code: str) -> str:
		"""Fix common JavaScript string parsing issues when written as Python string."""

		# Just do minimal, safe cleaning
		js_code = js_code.strip()

		# Only fix the most common and safe issues:

		# 1. Remove obvious Python string wrapper quotes if they exist
		if (js_code.startswith('"') and js_code.endswith('"')) or (js_code.startswith("'") and js_code.endswith("'")):
			# Check if it's a wrapped string (not part of JS syntax)
			inner = js_code[1:-1]
			if inner.count('"') + inner.count("'") == 0 or '() =>' in inner:
				js_code = inner

		# 2. Only fix clearly escaped quotes that shouldn't be
		# But be very conservative - only if we're sure it's a Python string artifact
		if '\\"' in js_code and js_code.count('\\"') > js_code.count('"'):
			js_code = js_code.replace('\\"', '"')
		if "\\'" in js_code and js_code.count("\\'") > js_code.count("'"):
			js_code = js_code.replace("\\'", "'")

		# 3. Basic whitespace normalization only
		js_code = js_code.strip()

		# Final validation - ensure it's not empty
		if not js_code:
			raise ValueError('JavaScript code is empty after cleaning')

		return js_code

	async def screenshot(
		self,
		format: str = 'jpeg',
		quality: int | None = None,
		path: str | Path | None = None,
		full_page: bool = False,
	) -> str:
		"""Take a screenshot and return base64 encoded image.

		Args:
			format: Image format ('jpeg', 'png', 'webp')
			quality: Quality 0-100 for JPEG format
			path: Optional file path; the decoded image is written there
			full_page: Capture the entire scrollable page beyond the viewport

		Returns:
			Base64-encoded image data
		"""
		session_id = await self._ensure_session()

		params: 'CaptureScreenshotParameters' = {
			'format': format,
			'captureBeyondViewport': full_page,
		}

		if quality is not None and format.lower() == 'jpeg':
			params['quality'] = quality

		result = await self._client.send.Page.captureScreenshot(params, session_id=session_id)
		if path is not None:
			await asyncio.to_thread(write_screenshot_data, result['data'], path)

		return result['data']

	async def press(self, key: str) -> None:
		"""Press a key on the page (sends keyboard input to the focused element or page)."""
		session_id = await self._ensure_session()

		# Handle key combinations like "Control+A"
		if '+' in key:
			parts = key.split('+')
			modifiers = parts[:-1]
			main_key = parts[-1]

			# Calculate modifier bitmask
			modifier_value = 0
			modifier_map = {'Alt': 1, 'Control': 2, 'Meta': 4, 'Shift': 8}
			for mod in modifiers:
				modifier_value |= modifier_map.get(mod, 0)

			# Press modifier keys
			for mod in modifiers:
				code, vk_code = get_key_info(mod)
				params: 'DispatchKeyEventParameters' = {'type': 'keyDown', 'key': mod, 'code': code}
				if vk_code is not None:
					params['windowsVirtualKeyCode'] = vk_code
				await self._client.send.Input.dispatchKeyEvent(params, session_id=session_id)

			# Press main key with modifiers bitmask
			main_code, main_vk_code = get_key_info(main_key)
			main_down_params: 'DispatchKeyEventParameters' = {
				'type': 'keyDown',
				'key': main_key,
				'code': main_code,
				'modifiers': modifier_value,
			}
			if main_vk_code is not None:
				main_down_params['windowsVirtualKeyCode'] = main_vk_code
			await self._client.send.Input.dispatchKeyEvent(main_down_params, session_id=session_id)

			main_up_params: 'DispatchKeyEventParameters' = {
				'type': 'keyUp',
				'key': main_key,
				'code': main_code,
				'modifiers': modifier_value,
			}
			if main_vk_code is not None:
				main_up_params['windowsVirtualKeyCode'] = main_vk_code
			await self._client.send.Input.dispatchKeyEvent(main_up_params, session_id=session_id)

			# Release modifier keys
			for mod in reversed(modifiers):
				code, vk_code = get_key_info(mod)
				release_params: 'DispatchKeyEventParameters' = {'type': 'keyUp', 'key': mod, 'code': code}
				if vk_code is not None:
					release_params['windowsVirtualKeyCode'] = vk_code
				await self._client.send.Input.dispatchKeyEvent(release_params, session_id=session_id)
		else:
			# Simple key press
			code, vk_code = get_key_info(key)
			key_down_params: 'DispatchKeyEventParameters' = {'type': 'keyDown', 'key': key, 'code': code}
			if vk_code is not None:
				key_down_params['windowsVirtualKeyCode'] = vk_code
			await self._client.send.Input.dispatchKeyEvent(key_down_params, session_id=session_id)

			key_up_params: 'DispatchKeyEventParameters' = {'type': 'keyUp', 'key': key, 'code': code}
			if vk_code is not None:
				key_up_params['windowsVirtualKeyCode'] = vk_code
			await self._client.send.Input.dispatchKeyEvent(key_up_params, session_id=session_id)

	async def set_viewport_size(self, width: int | dict[str, int], height: int | None = None) -> None:
		"""Set the viewport size.

		Accepts either ``(width, height)`` or a Playwright-style
		``{"width": ..., "height": ...}`` mapping.
		"""
		if isinstance(width, dict):
			if height is not None:
				raise TypeError('set_viewport_size() accepts a viewport dict or width and height, not both')
			try:
				viewport_width = int(width['width'])
				viewport_height = int(width['height'])
			except KeyError as error:
				raise ValueError("set_viewport_size() dict requires 'width' and 'height'") from error
		else:
			if height is None:
				raise TypeError("set_viewport_size() missing required argument: 'height'")
			viewport_width = int(width)
			viewport_height = int(height)
		session_id = await self._ensure_session()

		params: 'SetDeviceMetricsOverrideParameters' = {
			'width': viewport_width,
			'height': viewport_height,
			'deviceScaleFactor': 1.0,
			'mobile': False,
		}
		await self._client.send.Emulation.setDeviceMetricsOverride(
			params,
			session_id=session_id,
		)
		self._browser_session.clear_dom_layout_metrics()

	# Target properties (from CDP getTargetInfo)
	async def get_target_info(self) -> 'TargetInfo':
		"""Get target information."""
		params: 'GetTargetInfoParameters' = {'targetId': self._target_id}
		result = await self._client.send.Target.getTargetInfo(params)
		return result['targetInfo']

	async def get_url(self) -> str:
		"""Get the current URL."""
		info = await self.get_target_info()
		return info.get('url', '')

	async def get_title(self) -> str:
		"""Get the current title."""
		info = await self.get_target_info()
		return info.get('title', '')

	async def goto(
		self, url: str, *, wait_until: WaitUntil = 'load', timeout_seconds: float = 30.0
	) -> DocumentSnapshot | None:
		"""Navigate and wait for wait_until (default load) within timeout_seconds (default 30).

		Returns None when the navigation is handled as a download.
		"""
		validate_actor_wait_until(wait_until)
		loop = asyncio.get_running_loop()
		deadline = loop.time() + max(0.01, timeout_seconds)
		try:
			async with asyncio.timeout(max(0.01, timeout_seconds)):
				session_id = await self._ensure_session()
				baseline = await self._read_document_baseline(session_id, deadline=deadline)

				params: 'NavigateParameters' = {'url': url}
				self._invalidate_document_cache('page_actor_navigation')

				async def run() -> DocumentSnapshot | None:
					response = await self._client.send.Page.navigate(
						params, session_id=session_id
					)
					return await self._await_navigation(
						response,
						session_id,
						requested_url=url,
						baseline=baseline,
						wait_until=wait_until,
						timeout_seconds=max(0.01, deadline - loop.time() - 0.01),
					)

				return await self._run_bounded(
					run(),
					requested_url=url,
					timeout_seconds=timeout_seconds,
					deadline=deadline,
				)
		except NavigationTimeoutError:
			raise
		except TimeoutError as error:
			raise self._navigation_timeout(url, timeout_seconds) from error

	async def navigate(
		self, url: str, *, wait_until: WaitUntil = 'load', timeout_seconds: float = 30.0
	) -> DocumentSnapshot | None:
		"""Alias for goto. Returns the document snapshot, or None for a download."""
		return await self.goto(url, wait_until=wait_until, timeout_seconds=timeout_seconds)

	async def go_back(
		self, *, wait_until: WaitUntil = 'load', timeout_seconds: float = 30.0
	) -> DocumentSnapshot | None:
		"""Navigate back and wait for wait_until (default load) within timeout_seconds (default 30)."""
		validate_actor_wait_until(wait_until)
		loop = asyncio.get_running_loop()
		deadline = loop.time() + max(0.01, timeout_seconds)
		requested_url: str | None = None

		try:
			async with asyncio.timeout(max(0.01, timeout_seconds)):
				session_id = await self._ensure_session()
				history = await self._client.send.Page.getNavigationHistory(
					session_id=session_id
				)
				current_index = history['currentIndex']
				entries = history['entries']

				if current_index <= 0:
					raise RuntimeError('Cannot go back - no previous entry in history')

				previous_entry_id = entries[current_index - 1]['id']
				target_url = entries[current_index - 1].get('url')
				baseline = await self._read_document_baseline(session_id, deadline=deadline)
				if baseline is None:
					raise NavigationError(
						'Cannot establish the current document before history navigation; '
						'Page.getFrameTree did not answer'
					)
				params: 'NavigateToHistoryEntryParameters' = {'entryId': previous_entry_id}
				self._invalidate_document_cache('page_actor_navigation')
				requested_url = target_url if isinstance(target_url, str) else None

				async def run() -> DocumentSnapshot:
					await self._client.send.Page.navigateToHistoryEntry(
						params, session_id=session_id
					)
					return await await_document_ready(
						self._client,
						session_id,
						target_id=self._target_id,
						baseline=baseline,
						requested_url=requested_url,
						wait_until=wait_until,
						timeout_seconds=max(0.01, deadline - loop.time() - 0.01),
						require_document_change=True,
					)

				return await self._run_bounded(
					run(),
					requested_url=requested_url,
					timeout_seconds=timeout_seconds,
					deadline=deadline,
				)

		except (NavigationError, NavigationTimeoutError):
			raise
		except TimeoutError as error:
			raise self._navigation_timeout(requested_url, timeout_seconds) from error
		except Exception as e:
			raise RuntimeError(f'Failed to navigate back: {e}')

	async def go_forward(
		self, *, wait_until: WaitUntil = 'load', timeout_seconds: float = 30.0
	) -> DocumentSnapshot | None:
		"""Navigate forward and wait for wait_until (default load) within timeout_seconds (default 30)."""
		validate_actor_wait_until(wait_until)
		loop = asyncio.get_running_loop()
		deadline = loop.time() + max(0.01, timeout_seconds)
		requested_url: str | None = None

		try:
			async with asyncio.timeout(max(0.01, timeout_seconds)):
				session_id = await self._ensure_session()
				history = await self._client.send.Page.getNavigationHistory(
					session_id=session_id
				)
				current_index = history['currentIndex']
				entries = history['entries']

				if current_index >= len(entries) - 1:
					raise RuntimeError('Cannot go forward - no next entry in history')

				next_entry_id = entries[current_index + 1]['id']
				target_url = entries[current_index + 1].get('url')
				baseline = await self._read_document_baseline(session_id, deadline=deadline)
				if baseline is None:
					raise NavigationError(
						'Cannot establish the current document before history navigation; '
						'Page.getFrameTree did not answer'
					)
				params: 'NavigateToHistoryEntryParameters' = {'entryId': next_entry_id}
				self._invalidate_document_cache('page_actor_navigation')
				requested_url = target_url if isinstance(target_url, str) else None

				async def run() -> DocumentSnapshot:
					await self._client.send.Page.navigateToHistoryEntry(
						params, session_id=session_id
					)
					return await await_document_ready(
						self._client,
						session_id,
						target_id=self._target_id,
						baseline=baseline,
						requested_url=requested_url,
						wait_until=wait_until,
						timeout_seconds=max(0.01, deadline - loop.time() - 0.01),
						require_document_change=True,
					)

				return await self._run_bounded(
					run(),
					requested_url=requested_url,
					timeout_seconds=timeout_seconds,
					deadline=deadline,
				)

		except (NavigationError, NavigationTimeoutError):
			raise
		except TimeoutError as error:
			raise self._navigation_timeout(requested_url, timeout_seconds) from error
		except Exception as e:
			raise RuntimeError(f'Failed to navigate forward: {e}')
	# Element finding methods (these would need to be implemented based on DOM queries)
	async def get_elements_by_css_selector(self, selector: str) -> list['Element']:
		"""Get elements by CSS selector."""
		session_id = await self._ensure_session()

		# Get document first
		doc_result = await self._client.send.DOM.getDocument(session_id=session_id)
		document_node_id = doc_result['root']['nodeId']

		# Query selector all
		query_params: 'QuerySelectorAllParameters' = {'nodeId': document_node_id, 'selector': selector}
		result = await self._client.send.DOM.querySelectorAll(query_params, session_id=session_id)

		elements = []
		from .element import Element as Element_

		# Convert node IDs to backend node IDs
		for node_id in result['nodeIds']:
			# Get backend node ID
			describe_params: 'DescribeNodeParameters' = {'nodeId': node_id}
			node_result = await self._client.send.DOM.describeNode(describe_params, session_id=session_id)
			backend_node_id = node_result['node']['backendNodeId']
			elements.append(Element_(self._browser_session, backend_node_id, session_id))

		return elements

	# AI METHODS

	@property
	def dom_service(self) -> 'DomService':
		"""Get the DOM service for this target."""
		return DomService(self._browser_session)

	async def get_element_by_prompt(self, prompt: str, llm: 'BaseChatModel | None' = None) -> 'Element | None':
		"""Get an element by a prompt."""
		await self._ensure_session()
		llm = llm or self._llm

		if not llm:
			raise ValueError('LLM not provided')

		dom_service = self.dom_service

		enhanced_dom_tree = await dom_service.get_dom_tree(target_id=self._target_id)

		serialized_dom_state, _ = DOMTreeSerializer(
			enhanced_dom_tree, None, paint_order_filtering=True
		).serialize_accessible_elements()

		llm_representation = serialized_dom_state.llm_representation()

		system_message = SystemMessage(
			content="""You are an AI created to find an element on a page by a prompt.

<browser_state>
Interactive Elements: All interactive elements will be provided in format as [index]<type>text</type> where
- index: Numeric identifier for interaction
- type: HTML element type (button, input, etc.)
- text: Element description

Examples:
[33]<div>User form</div>
[35]<button aria-label='Submit form'>Submit</button>

Note that:
- Only elements with numeric indexes in [] are interactive
- (stacked) indentation (with \t) is important and means that the element is a (html) child of the element above (with a lower index)
- Pure text elements without [] are not interactive.
</browser_state>

Your task is to find an element index (if any) that matches the prompt (written in <prompt> tag).

If non of the elements matches the, return None.

Before you return the element index, reason about the state and elements for a sentence or two."""
		)

		state_message = UserMessage(
			content=f"""
			<browser_state>
			{llm_representation}
			</browser_state>

			<prompt>
			{prompt}
			</prompt>
			"""
		)

		class ElementResponse(BaseModel):
			# thinking: str
			element_highlight_index: int | None

		llm_response = await llm.ainvoke(
			[
				system_message,
				state_message,
			],
			output_format=ElementResponse,
		)

		element_highlight_index = llm_response.completion.element_highlight_index

		if element_highlight_index is None or element_highlight_index not in serialized_dom_state.selector_map:
			return None

		element = serialized_dom_state.selector_map[element_highlight_index]

		from .element import Element as Element_

		return Element_(self._browser_session, element.backend_node_id, self._session_id)

	async def must_get_element_by_prompt(self, prompt: str, llm: 'BaseChatModel | None' = None) -> 'Element':
		"""Get an element by a prompt.

		@dev LLM can still return None, this just raises an error if the element is not found.
		"""
		element = await self.get_element_by_prompt(prompt, llm)
		if element is None:
			raise ValueError(f'No element found for prompt: {prompt}')

		return element

	async def extract_content(self, prompt: str, structured_output: type[T], llm: 'BaseChatModel | None' = None) -> T:
		"""Extract structured content from the current page using LLM.

		Extracts clean markdown from the page and sends it to LLM for structured data extraction.

		Args:
			prompt: Description of what content to extract
			structured_output: Pydantic BaseModel class defining the expected output structure
			llm: Language model to use for extraction

		Returns:
			The structured BaseModel instance with extracted content
		"""
		llm = llm or self._llm

		if not llm:
			raise ValueError('LLM not provided')

		# Extract clean markdown using the same method as in tools/service.py
		try:
			content, content_stats = await self._extract_clean_markdown()
		except Exception as e:
			raise RuntimeError(f'Could not extract clean markdown: {type(e).__name__}')

		# System prompt for structured extraction
		system_prompt = """
You are an expert at extracting structured data from the markdown of a webpage.

<input>
You will be given a query and the markdown of a webpage that has been filtered to remove noise and advertising content.
</input>

<instructions>
- You are tasked to extract information from the webpage that is relevant to the query.
- You should ONLY use the information available in the webpage to answer the query. Do not make up information or provide guess from your own knowledge.
- If the information relevant to the query is not available in the page, your response should mention that.
- If the query asks for all items, products, etc., make sure to directly list all of them.
- Return the extracted content in the exact structured format specified.
</instructions>

<output>
- Your output should present ALL the information relevant to the query in the specified structured format.
- Do not answer in conversational format - directly output the relevant information in the structured format.
</output>
""".strip()

		# Build prompt with just query and content
		prompt_content = f'<query>\n{prompt}\n</query>\n\n<webpage_content>\n{content}\n</webpage_content>'

		# Send to LLM with structured output
		import asyncio

		try:
			response = await asyncio.wait_for(
				llm.ainvoke(
					[SystemMessage(content=system_prompt), UserMessage(content=prompt_content)], output_format=structured_output
				),
				timeout=120.0,
			)

			# Return the structured output BaseModel instance
			return response.completion
		except Exception as e:
			raise RuntimeError(str(e))

	async def _extract_clean_markdown(self, extract_links: bool = False) -> tuple[str, dict]:
		"""Extract clean markdown from the current page using enhanced DOM tree.

		Uses the shared markdown extractor for consistency with tools/service.py.
		"""
		from openbrowser.dom.markdown_extractor import extract_clean_markdown

		dom_service = self.dom_service
		return await extract_clean_markdown(dom_service=dom_service, target_id=self._target_id, extract_links=extract_links)
