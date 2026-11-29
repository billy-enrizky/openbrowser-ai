"""Base watchdog class for browser monitoring components."""

import asyncio
import inspect
import logging
import time
from collections.abc import Iterable
from typing import Any, ClassVar

from bubus import BaseEvent, EventBus
from pydantic.fields import FieldInfo, ModelPrivateAttr
from pydantic_core import PydanticUndefined

from openbrowser.browser.focus import FocusChangeReason, FocusTargetError, FocusTransitionBudget
from openbrowser.browser.navigation import NavigationError
from openbrowser.browser.session import BrowserSession

_CACHED_EVENT_CLASSES_KEY: tuple[int, tuple[str, ...]] | None = None
_CACHED_EVENT_CLASSES: dict[str, type[BaseEvent[Any]]] | None = None
_MISSING = object()


def _get_event_classes() -> dict[str, type[BaseEvent[Any]]]:
	global _CACHED_EVENT_CLASSES, _CACHED_EVENT_CLASSES_KEY
	from openbrowser.browser import events

	key = (id(events), tuple(events.__dict__.keys()))
	if _CACHED_EVENT_CLASSES is None or _CACHED_EVENT_CLASSES_KEY != key:
		_CACHED_EVENT_CLASSES = {
			name: obj
			for name, obj in events.__dict__.items()
			if inspect.isclass(obj) and issubclass(obj, BaseEvent) and obj is not BaseEvent
		}
		_CACHED_EVENT_CLASSES_KEY = key
	return _CACHED_EVENT_CLASSES


class BaseWatchdog:
	"""Base class for all browser watchdogs.

	Watchdogs monitor browser state and emit events based on changes.
	They automatically register event handlers based on method names.

	Handler methods should be named: on_EventTypeName(self, event: EventTypeName)
	"""

	# Class variables to statically define the list of events relevant to each watchdog
	# (not enforced, just to make it easier to understand the code and debug watchdogs at runtime)
	LISTENS_TO: ClassVar[list[type[BaseEvent[Any]]]] = []  # Events this watchdog listens to
	EMITS: ClassVar[list[type[BaseEvent[Any]]]] = []  # Events this watchdog emits

	# Core dependencies
	event_bus: EventBus
	browser_session: BrowserSession

	# Precomputed per-subclass descriptors: public fields and private attrs
	_public_fields: ClassVar[dict[str, tuple[Any, Any]]] = {
		'event_bus': (_MISSING, None),
		'browser_session': (_MISSING, None),
	}
	_private_attrs: ClassVar[dict[str, tuple[Any, Any]]] = {}

	def __init_subclass__(cls, **kwargs: Any) -> None:
		super().__init_subclass__(**kwargs)
		public: dict[str, tuple[Any, Any]] = {}
		private: dict[str, tuple[Any, Any]] = {}
		for base in reversed(cls.__mro__):
			if base is object:
				continue
			if base is BaseWatchdog:
				public['event_bus'] = (_MISSING, None)
				public['browser_session'] = (_MISSING, None)
				continue
			ns = base.__dict__
			annotations = ns.get('__annotations__', {})
			for name, value in list(ns.items()):
				if isinstance(value, ModelPrivateAttr):
					default = _MISSING if value.default is PydanticUndefined else value.default
					factory = value.default_factory
					private[name] = (default, factory)
				elif isinstance(value, FieldInfo):
					default = _MISSING if value.default is PydanticUndefined else value.default
					factory = value.default_factory
					public[name] = (default, factory)
			for name in annotations:
				if name in ('LISTENS_TO', 'EMITS') or name.startswith('__'):
					continue
				if name in private or name in public:
					continue
				if name in ns:
					val = ns[name]
					if callable(val) or isinstance(val, (classmethod, staticmethod, property)):
						continue
					if name.startswith('_'):
						private[name] = (val, None)
					else:
						public[name] = (val, None)
				elif not name.startswith('_'):
					public[name] = (_MISSING, None)
		cls._public_fields = public
		cls._private_attrs = private

	def __init__(self, **data: Any) -> None:
		allowed = self._public_fields
		for key in data:
			if key not in allowed:
				raise ValueError(f'{type(self).__name__} got unexpected field {key!r}')
		for name, (default, factory) in allowed.items():
			if name in data:
				setattr(self, name, data[name])
			elif factory is not None:
				setattr(self, name, factory())
			elif default is not _MISSING:
				setattr(self, name, default)
			else:
				raise ValueError(f'{type(self).__name__} missing required field {name!r}')
		self._init_private_attrs()
		post_init = getattr(self, 'model_post_init', None)
		if callable(post_init):
			post_init(None)

	def _init_private_attrs(self) -> None:
		for name, (default, factory) in self._private_attrs.items():
			if factory is not None:
				object.__setattr__(self, name, factory())
			elif default is not _MISSING:
				object.__setattr__(self, name, default)
			else:
				object.__setattr__(self, name, None)

	@classmethod
	def model_rebuild(cls, **_kwargs: Any) -> bool:
		"""No-op compatibility hook replacing Pydantic BaseModel.model_rebuild."""
		return True

	@classmethod
	def model_construct(cls, _fields_set: set[str] | None = None, **values: Any) -> Any:
		"""Construct a watchdog instance bypassing validation (compatible with Pydantic model_construct)."""
		inst = cls.__new__(cls)
		for name, (default, factory) in cls._public_fields.items():
			if name in values:
				object.__setattr__(inst, name, values[name])
			elif factory is not None:
				object.__setattr__(inst, name, factory())
			elif default is not _MISSING:
				object.__setattr__(inst, name, default)
		for key, val in values.items():
			if key not in cls._public_fields:
				object.__setattr__(inst, key, val)
		inst._init_private_attrs()
		return inst

	@property
	def logger(self):
		"""Get the logger from the browser session."""
		return self.browser_session.logger

	@staticmethod
	def attach_handler_to_session(
		browser_session: 'BrowserSession', event_class: type[BaseEvent[Any]], handler
	) -> None:
		"""Attach a single event handler to a browser session.

		Args:
			browser_session: The browser session to attach to
			event_class: The event class to listen for
			handler: The handler method (must start with 'on_' and end with event type)
		"""
		event_bus = browser_session.event_bus

		# Validate handler naming convention
		assert hasattr(handler, '__name__'), 'Handler must have a __name__ attribute'
		assert handler.__name__.startswith('on_'), f'Handler {handler.__name__} must start with "on_"'
		assert handler.__name__.endswith(event_class.__name__), (
			f'Handler {handler.__name__} must end with event type {event_class.__name__}'
		)

		# Get the watchdog instance if this is a bound method
		watchdog_instance = getattr(handler, '__self__', None)
		watchdog_class_name = watchdog_instance.__class__.__name__ if watchdog_instance else 'Unknown'

		from openbrowser.browser.events import NavigateToUrlEvent, NavigationFinishedEvent

		# Create a wrapper function with unique name to avoid duplicate handler warnings
		# Capture handler by value to avoid closure issues
		def make_unique_handler(actual_handler):
			async def unique_handler(event):
				debug_enabled = (
					logging.root.manager.disable < logging.DEBUG and browser_session.logger.isEnabledFor(logging.DEBUG)
				)
				parent = ''
				watchdog_and_handler_str = ''
				time_start = 0.0
				if debug_enabled:
					parent_event = (
						event_bus.event_history.get(event.event_parent_id) if event.event_parent_id else None
					)
					grandparent_event = (
						event_bus.event_history.get(parent_event.event_parent_id)
						if parent_event and parent_event.event_parent_id
						else None
					)
					parent = (
						f'↲  triggered by on_{parent_event.event_type}#{parent_event.event_id[-4:]}'
						if parent_event
						else '👈 by Agent'
					)
					grandparent = (
						(
							f'↲  under {grandparent_event.event_type}#{grandparent_event.event_id[-4:]}'
							if grandparent_event
							else '👈 by Agent'
						)
						if parent_event
						else ''
					)
					event_str = f'#{event.event_id[-4:]}'
					time_start = time.time()
					watchdog_and_handler_str = f'[{watchdog_class_name}.{actual_handler.__name__}({event_str})]'.ljust(
						54
					)
					browser_session.logger.debug(
						f'🚌 {watchdog_and_handler_str} ⏳ Starting...       {parent} {grandparent}'
					)

				operation = None
				root = browser_session._cdp_client_root
				task = asyncio.current_task()
				try:
					if getattr(event, 'navigation_id', None) is not None and not isinstance(
						event, NavigationFinishedEvent
					):
						operation = browser_session._marked_navigation(event, root)
						operation.child_tasks.add(task)
					# **EXECUTE THE EVENT HANDLER FUNCTION**
					result = await actual_handler(event)
					if operation is not None:
						browser_session._check_navigation_owner(operation, root)

					if isinstance(result, Exception):
						raise result

					if debug_enabled:
						time_elapsed = time.time() - time_start
						result_summary = '' if result is None else f' ➡️ <{type(result).__name__}>'
						parents_summary = f' {parent}'.replace('↲  triggered by ', '⤴  returned to  ').replace(
							'👈 by Agent', '👉 returned to  Agent'
						)
						browser_session.logger.debug(
							f'🚌 {watchdog_and_handler_str} Succeeded ({time_elapsed:.2f}s){result_summary}{parents_summary}'
						)
					return result
				except asyncio.CancelledError as error:
					# Bubus treats an escaping CancelledError as processor shutdown.
					if operation is not None or isinstance(event, NavigateToUrlEvent):
						raise NavigationError('Navigation handler cancelled') from error
					raise
				except Exception as e:
					if (
						isinstance(e, (FocusTargetError, NavigationError))
						or getattr(event, 'navigation_id', None) is not None
					):
						raise
					if not watchdog_and_handler_str:
						event_str = f'#{event.event_id[-4:]}'
						watchdog_and_handler_str = (
							f'[{watchdog_class_name}.{actual_handler.__name__}({event_str})]'.ljust(54)
						)
					time_elapsed = (time.time() - time_start) if time_start else 0.0
					original_error = e
					browser_session.logger.error(
						f'🚌 {watchdog_and_handler_str} ❌ Failed ({time_elapsed:.2f}s): {type(e).__name__}: {e}'
					)

					# attempt to repair potentially crashed CDP session
					try:
						if browser_session.agent_focus and browser_session.agent_focus.target_id:
							target_id_to_restore = browser_session.agent_focus.target_id
							browser_session.logger.debug(
								f'🚌 {watchdog_and_handler_str} ⚠️ Session error detected, waiting for CDP events to sync\n\t{browser_session.agent_focus}'
							)

							await browser_session.get_or_create_cdp_session(
								target_id=target_id_to_restore,
								focus=True,
								focus_reason=FocusChangeReason.RESPONSIVENESS_RECOVERY,
								budget=FocusTransitionBudget.start(),
							)
						else:
							await browser_session.get_or_create_cdp_session(target_id=None, focus=True)
					except Exception as sub_error:
						if 'ConnectionClosedError' in str(type(sub_error)) or 'ConnectionError' in str(type(sub_error)):
							browser_session.logger.error(
								f'🚌 {watchdog_and_handler_str} ❌ Browser closed or CDP Connection disconnected by remote. {type(sub_error).__name__}: {sub_error}\n'
							)
							raise
						else:
							browser_session.logger.error(
								f'🚌 {watchdog_and_handler_str} ❌ CDP connected but failed to re-create CDP session after error "{type(original_error).__name__}: {original_error}" in {actual_handler.__name__}({event.event_type}#{event.event_id[-4:]}): due to {type(sub_error).__name__}: {sub_error}\n'
							)

					# Always re-raise the original error with its traceback preserved
					raise
				finally:
					if operation is not None:
						operation.child_tasks.discard(task)
						browser_session._retire_navigation(operation)

			return unique_handler

		unique_handler = make_unique_handler(handler)
		unique_handler.__name__ = f'{watchdog_class_name}.{handler.__name__}'

		# Check if this handler is already registered - throw error if duplicate
		existing_handlers = event_bus.handlers.get(event_class.__name__, [])
		handler_names = [getattr(h, '__name__', str(h)) for h in existing_handlers]

		if unique_handler.__name__ in handler_names:
			raise RuntimeError(
				f'[{watchdog_class_name}] Duplicate handler registration attempted! '
				f'Handler {unique_handler.__name__} is already registered for {event_class.__name__}. '
				f'This likely means attach_to_session() was called multiple times.'
			)

		event_bus.on(event_class, unique_handler)

	def attach_to_session(self) -> None:
		"""Attach watchdog to its browser session and start monitoring.

		This method handles event listener registration. The watchdog is already
		bound to a browser session via self.browser_session from initialization.
		"""
		assert self.browser_session is not None, 'Root CDP client not initialized - browser may not be connected yet'

		event_classes = _get_event_classes()

		# Find all handler methods (on_EventName)
		registered_events = set()
		for method_name in dir(self):
			if method_name.startswith('on_'):
				event_name = method_name[3:]  # Remove 'on_' prefix
				event_class = event_classes.get(event_name)
				if event_class is None:
					continue
				handler = getattr(self, method_name)
				if not callable(handler):
					continue

				# ASSERTION: If LISTENS_TO is defined, enforce it
				if self.LISTENS_TO:
					assert event_class in self.LISTENS_TO, (
						f'[{self.__class__.__name__}] Handler {method_name} listens to {event_name} '
						f'but {event_name} is not declared in LISTENS_TO: {[e.__name__ for e in self.LISTENS_TO]}'
					)

				# Use the static helper to attach the handler
				self.attach_handler_to_session(self.browser_session, event_class, handler)
				registered_events.add(event_class)

		# ASSERTION: If LISTENS_TO is defined, ensure all declared events have handlers
		if self.LISTENS_TO:
			missing_handlers = set(self.LISTENS_TO) - registered_events
			if missing_handlers:
				missing_names = [e.__name__ for e in missing_handlers]
				self.logger.warning(
					f'[{self.__class__.__name__}] LISTENS_TO declares {missing_names} '
					f'but no handlers found (missing on_{"_, on_".join(missing_names)} methods)'
				)

	def __del__(self) -> None:
		"""Clean up any running tasks during garbage collection."""
		try:
			for attr_name in dir(self):
				if attr_name.startswith('_') and attr_name.endswith('_task'):
					try:
						task = getattr(self, attr_name)
						if hasattr(task, 'cancel') and callable(task.cancel) and not task.done():
							task.cancel()
					except Exception:
						pass
				if (
					attr_name.startswith('_')
					and attr_name.endswith('_tasks')
					and isinstance(getattr(self, attr_name), Iterable)
				):
					for task in getattr(self, attr_name):
						try:
							if hasattr(task, 'cancel') and callable(task.cancel) and not task.done():
								task.cancel()
						except Exception:
							pass
		except Exception as e:
			from openbrowser.utils import logger

			logger.error(
				f'⚠️ Error during BrowserSession {self.__class__.__name__} garbage collection __del__(): {type(e)}: {e}'
			)
