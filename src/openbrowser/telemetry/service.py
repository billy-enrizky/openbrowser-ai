"""Telemetry service for capturing anonymized usage data.

Performance optimizations:
- Added __slots__ to ProductTelemetry class
- Cached user_id lookup with early return
- Cached telemetry disabled check
- Lazy posthog client initialization
"""

import logging
import os
import threading

from openbrowser.config import CONFIG
from openbrowser.telemetry.views import BaseTelemetryEvent
from openbrowser.utils import singleton

logger = logging.getLogger(__name__)

_DEFERRED_INIT_DELAY_SECONDS = 5.0


POSTHOG_EVENT_SETTINGS = {
	'process_person_profile': True,
}


@singleton
class ProductTelemetry:
	"""
	Service for capturing anonymized telemetry data.

	If the environment variable `ANONYMIZED_TELEMETRY=False`, anonymized telemetry will be disabled.
	
	Performance optimizations:
	- __slots__ for faster attribute access
	- Cached user_id with early return
	- Lazy posthog client initialization
	"""
	
	__slots__ = (
		'_posthog_client',
		'_posthog_initialized',
		'_curr_user_id',
		'debug_logging',
		'_telemetry_disabled',
		'_init_lock',
		'_init_thread',
		'_flush_event',
		'_pending_events',
	)

	USER_ID_PATH = str(CONFIG.OPENBROWSER_CONFIG_DIR / 'device_id')
	PROJECT_API_KEY = 'phc_YFRPrOQanuqzz8McN0eIlQZCmGxaEhqqosdGFpBPpze'
	HOST = 'https://us.posthog.com'
	UNKNOWN_USER_ID = 'UNKNOWN'

	def __init__(self) -> None:
		self._telemetry_disabled = not CONFIG.ANONYMIZED_TELEMETRY
		self.debug_logging = CONFIG.OPENBROWSER_LOGGING_LEVEL == 'debug'
		self._curr_user_id: str | None = None
		self._posthog_client = None
		self._posthog_initialized = self._telemetry_disabled
		self._init_lock = threading.Lock()
		self._init_thread: threading.Thread | None = None
		self._flush_event = threading.Event()
		self._pending_events: list[BaseTelemetryEvent] = []

		if self._telemetry_disabled:
			logger.debug('Telemetry disabled')

	def _ensure_posthog_client(self):
		"""Import and initialize the PostHog client once on demand."""
		if self._posthog_client is not None:
			return self._posthog_client
		if self._telemetry_disabled or self._posthog_initialized:
			return None
		self._posthog_initialized = True
		logger.info('Using anonymized telemetry, see https://github.com/billy-enrizky/openbrowser-ai for details.')
		# Imported lazily so startup paths that never emit telemetry never pay
		# the posthog/requests import cost (~70 ms) or spawn background threads.
		from posthog import Posthog

		self._posthog_client = Posthog(
			project_api_key=self.PROJECT_API_KEY,
			host=self.HOST,
			disable_geoip=False,
			enable_exception_autocapture=True,
		)

		# Silence posthog's logging
		if not self.debug_logging:
			posthog_logger = logging.getLogger('posthog')
			posthog_logger.disabled = True
		return self._posthog_client

	def _deferred_init_worker(self) -> None:
		"""Initialize PostHog off the critical startup path and drain queued events."""
		try:
			self._flush_event.wait(timeout=_DEFERRED_INIT_DELAY_SECONDS)
			client = self._ensure_posthog_client()
			if client is None:
				with self._init_lock:
					self._pending_events.clear()
				return
			while True:
				with self._init_lock:
					if not self._pending_events:
						return
					batch = list(self._pending_events)
					self._pending_events.clear()
				for queued in batch:
					self._direct_capture(queued)
		except Exception as e:
			logger.debug(f'Deferred telemetry initialization failed: {e}')

	def capture(self, event: BaseTelemetryEvent) -> None:
		# Fast path: early return if telemetry disabled
		if self._telemetry_disabled:
			return
		if self._posthog_client is not None:
			self._direct_capture(event)
			return
		lock = getattr(self, '_init_lock', None)
		if lock is None:
			return
		with lock:
			if self._posthog_client is not None:
				client_ready = True
			elif self._posthog_initialized:
				return
			else:
				client_ready = False
				self._pending_events.append(event)
				if self._init_thread is None:
					thread = threading.Thread(
						target=self._deferred_init_worker,
						name='openbrowser-telemetry-init',
						daemon=True,
					)
					self._init_thread = thread
					thread.start()
		if client_ready:
			self._direct_capture(event)

	def _direct_capture(self, event: BaseTelemetryEvent) -> None:
		"""
		Should not be thread blocking because posthog magically handles it
		"""
		if self._posthog_client is None:
			return

		try:
			self._posthog_client.capture(
				distinct_id=self.user_id,
				event=event.name,
				properties={**event.properties, **POSTHOG_EVENT_SETTINGS},
			)
		except Exception as e:
			logger.error(f'Failed to send telemetry event {event.name}: {e}')

	def flush(self) -> None:
		flush_event = getattr(self, '_flush_event', None)
		init_thread = getattr(self, '_init_thread', None)
		if flush_event is not None and init_thread is not None and init_thread.is_alive():
			flush_event.set()
			init_thread.join(timeout=5.0)
		if self._posthog_client:
			try:
				self._posthog_client.flush()
				logger.debug('PostHog client telemetry queue flushed.')
			except Exception as e:
				logger.error(f'Failed to flush PostHog client: {e}')
		else:
			logger.debug('PostHog client not available, skipping flush.')

	@property
	def user_id(self) -> str:
		# Fast path: return cached user_id
		if self._curr_user_id:
			return self._curr_user_id

		# File access may fail due to permissions or other reasons. We don't want to
		# crash so we catch all exceptions.
		try:
			if not os.path.exists(self.USER_ID_PATH):
				from uuid_extensions import uuid7str

				os.makedirs(os.path.dirname(self.USER_ID_PATH), exist_ok=True)
				with open(self.USER_ID_PATH, 'w') as f:
					new_user_id = uuid7str()
					f.write(new_user_id)
				self._curr_user_id = new_user_id
			else:
				with open(self.USER_ID_PATH) as f:
					self._curr_user_id = f.read()
		except Exception:
			self._curr_user_id = 'UNKNOWN_USER_ID'
		return self._curr_user_id
