"""Agent service for running OpenBrowser agents."""

import asyncio
import logging
import os
from datetime import UTC, datetime
from typing import Any, Callable
from uuid import uuid4

from app.core.config import settings
from app.services.vnc_service import VNC_AVAILABLE, VncSession, vnc_service

logger = logging.getLogger(__name__)


def _utcnow() -> datetime:
    return datetime.now(UTC).replace(tzinfo=None)

# Chromium kiosk flags applied when VNC is enabled to prevent users from
# closing the browser or accessing browser chrome (address bar, menus, etc.)
KIOSK_CHROME_ARGS = [
    "--kiosk",
    "--noerrdialogs",
    "--disable-translate",
    "--disable-infobars",
    "--disable-session-crashed-bubble",
    "--disable-features=TranslateUI",
    "--check-for-update-interval=31536000",
    "--disable-component-update",
]


def _resolve_headless(enable_vnc: bool, configured: bool | None) -> bool:
    """Resolve the browser mode without requiring an X server for headless work."""
    if configured is not None:
        return configured
    return not enable_vnc


def _private_network_policy() -> dict[str, bool]:
    """Return the hosted-agent private network policy.

    The backend is reachable by multiple authenticated users, so agent
    navigation blocks private, loopback, link-local, and metadata targets by
    default. A deployment that needs internal targets must opt in explicitly.
    """
    allowed = settings.AGENT_ALLOW_PRIVATE_NETWORKS
    return {
        "block_private_networks": not allowed,
        "block_private_network_requests": not allowed,
    }


class AgentSession:
    """Manages a single agent session."""

    def __init__(
        self,
        task_id: str,
        task: str,
        agent_type: str = "code",
        max_steps: int = 50,
        use_vision: bool = True,
        llm_model: str | None = None,
        enable_vnc: bool = True,
        use_current_browser: bool = False,
        on_step_callback: Callable[[dict[str, Any]], None] | None = None,
        on_output_callback: Callable[[str, bool], None] | None = None,
        on_screenshot_callback: Callable[[str | None, int], None] | None = None,
        on_thinking_callback: Callable[[str], None] | None = None,
        on_error_callback: Callable[[str], None] | None = None,
        on_log_callback: Callable[[str, str, str | None, int | None], None] | None = None,
        on_vnc_info_callback: Callable[[dict[str, Any]], None] | None = None,
        owner: str = "anonymous-local-user",
    ):
        self.task_id = task_id
        self.task = task
        self.owner = owner
        self.agent_type = agent_type
        self.max_steps = max_steps
        self.use_vision = use_vision
        self.llm_model = llm_model
        self.use_current_browser = use_current_browser
        # Disable VNC when using current browser (agent controls user's browser directly)
        self.enable_vnc = (not use_current_browser) and enable_vnc and settings.VNC_ENABLED and VNC_AVAILABLE
        self.headless = _resolve_headless(self.enable_vnc, settings.BROWSER_HEADLESS)

        # Callbacks for real-time updates
        self.on_step_callback = on_step_callback
        self.on_output_callback = on_output_callback
        self.on_screenshot_callback = on_screenshot_callback
        self.on_thinking_callback = on_thinking_callback
        self.on_error_callback = on_error_callback
        self.on_log_callback = on_log_callback
        self.on_vnc_info_callback = on_vnc_info_callback

        # State
        self.agent: Any = None
        self.browser_session: Any = None
        self.cdp_bridge: Any = None  # CDPBridge instance when using current browser
        self._debugger_attached = False
        self.vnc_session: VncSession | None = None
        self.is_running = False
        self.is_paused = False
        self.is_cancelled = False
        self.current_step = 0
        self.result: str | None = None
        self.success: bool | None = None
        self.error: str | None = None
        self.started_at: datetime | None = None
        self.completed_at: datetime | None = None

    @property
    def task_status(self) -> str:
        """Return the user-visible lifecycle state of this session."""
        agent_status = getattr(self.agent, 'status', None)
        agent_phase = getattr(agent_status, 'phase', None)
        agent_phase_value = getattr(agent_phase, 'value', agent_phase)
        if self.completed_at is not None:
            if self.is_cancelled:
                return 'cancelled'
            return 'completed' if self.success else 'failed'
        if agent_phase_value == 'succeeded':
            return 'completed'
        if agent_phase_value in {'failed', 'max_steps'}:
            return 'failed'
        if agent_phase_value in {'stopped', 'cancelled'}:
            return 'cancelled'
        if self.is_cancelled:
            if self.is_running:
                return 'stopping'
            return 'cancelled'
        if (self.is_paused or agent_phase_value == 'paused') and self.is_running:
            return 'paused'
        return 'running' if self.is_running else 'pending'

    def _cancelled_start_result(self, reason: str) -> dict[str, Any]:
        """Finish startup without constructing an agent."""
        if self.completed_at is None:
            self.completed_at = _utcnow()
        self.result = self.result or 'Task was cancelled'
        self.success = False
        self.error = None
        duration = (self.completed_at - self.started_at).total_seconds() if self.started_at else 0
        total_steps = len(getattr(self.agent, 'complete_history', []) or [])
        status = getattr(self.agent, 'status', None)
        attachments = list(getattr(status, 'attachments', []) or [])
        self._log("warning", "Task was cancelled before agent startup completed", "agent")
        return {
            'task_id': self.task_id,
            'result': self.result,
            'success': False,
            'cancelled': True,
            'phase': 'cancelled',
            'terminal_phase': 'cancelled',
            'terminal_reason': reason,
            'total_steps': total_steps,
            'duration_seconds': duration,
            'attachments': attachments,
        }
    
    def _log(self, level: str, message: str, source: str | None = None, step_number: int | None = None):
        """Send log message to callback if available."""
        if self.on_log_callback:
            self.on_log_callback(level, message, source, step_number)

    async def _setup_vnc(self) -> VncSession | None:
        """Set up VNC session for browser viewing."""
        if not self.enable_vnc:
            return None
        
        try:
            self._log("info", "Setting up VNC session for browser viewing...", "vnc")
            vnc_session = await vnc_service.create_session(
                task_id=self.task_id,
                width=settings.VNC_WIDTH,
                height=settings.VNC_HEIGHT,
                password=settings.VNC_PASSWORD,
            )
            
            # Send VNC info to frontend
            if self.on_vnc_info_callback:
                self.on_vnc_info_callback(vnc_session.to_dict())
            
            self._log("info", f"VNC session ready at {vnc_session.websocket_url}", "vnc")
            return vnc_session
        except Exception as e:
            self._log("warning", f"Failed to set up VNC session: {e}. Continuing without VNC.", "vnc")
            logger.warning(f"VNC setup failed for task {self.task_id}: {e}")
            return None

    async def _setup_current_browser(self, BrowserSession, BrowserProfile):
        """Set up browser session using the current browser via Chrome extension."""
        from app.services.cdp_bridge import CDPBridge
        from app.websocket.extension_handler import extension_manager

        # Find a connected extension
        extension_id = extension_manager.get_any_extension_id(self.owner)
        if not extension_id:
            raise RuntimeError(
                "Chrome extension not connected. Install the OpenBrowser extension "
                "and visit the OpenBrowser frontend to auto-connect."
            )

        self._log("info", "Connecting to current browser via Chrome extension...", "browser")

        # Create and start CDP bridge
        self.cdp_bridge = CDPBridge(extension_id)
        bridge_url = await self.cdp_bridge.start()
        self._log("info", f"CDP Bridge started at {bridge_url}", "browser")

        # Tell the extension to attach debugger to a new tab
        await extension_manager.send_command(extension_id, {
            "type": "attach_tab",
        })

        # Wait for the extension to attach (poll bridge for tab attachment)
        for _ in range(20):
            await asyncio.sleep(0.5)
            if self.cdp_bridge._attached_tab_id is not None:
                self._log("info", f"Tab attached: tabId={self.cdp_bridge._attached_tab_id}", "browser")
                break
        else:
            raise RuntimeError("Timed out waiting for Chrome extension to attach debugger to a tab")
        self._debugger_attached = True

        # Create browser session that connects to the bridge
        browser_profile = BrowserProfile(
            cdp_url=bridge_url,
            headless=False,
            keep_alive=True,
            **_private_network_policy(),
        )
        self.browser_session = BrowserSession(browser_profile=browser_profile)

        logger.info("Connecting to current browser via CDP bridge...")
        self._log("info", "Connecting to current browser via CDP bridge...", "browser")
        await self.browser_session.start()

    async def _setup_new_browser(self, BrowserSession, BrowserProfile):
        """Set up a new browser instance (standard flow)."""
        # Create browser session with profile
        # Headless is the default when VNC is unavailable or disabled. VNC
        # needs a real display and kiosk flags for interactive control.
        extra_args = KIOSK_CHROME_ARGS if self.enable_vnc else []
        browser_profile = BrowserProfile(
            headless=self.headless,
            keep_alive=False,
            args=extra_args,
            **_private_network_policy(),
        )

        # Set up environment for VNC display
        browser_env = None
        if self.vnc_session:
            browser_env = {"DISPLAY": self.vnc_session.display}
            self._log("info", f"Browser will use display {self.vnc_session.display}", "vnc")

        self.browser_session = BrowserSession(browser_profile=browser_profile)

        # IMPORTANT: Start the browser session BEFORE passing to agent
        logger.info("Starting browser session...")
        self._log("info", "Starting browser session...", "browser")

        # If VNC is enabled, set the DISPLAY environment variable before starting
        if browser_env:
            original_display = os.environ.get("DISPLAY")
            os.environ["DISPLAY"] = browser_env["DISPLAY"]
            try:
                await self.browser_session.start()
            finally:
                # Restore original DISPLAY
                if original_display:
                    os.environ["DISPLAY"] = original_display
                elif "DISPLAY" in os.environ:
                    del os.environ["DISPLAY"]
        else:
            await self.browser_session.start()

    async def start(self) -> dict[str, Any]:
        """Start the agent and run the task."""
        if self.is_running:
            raise RuntimeError("Agent is already running")
        
        self.is_running = True
        self.started_at = _utcnow()
        self._log("info", f"Starting task: {self.task[:100]}...", "agent")
        
        try:
            if self.is_cancelled:
                return self._cancelled_start_result('cancelled_before_start')

            # Set up VNC session first (if enabled)
            self.vnc_session = await self._setup_vnc()
            if self.is_cancelled:
                return self._cancelled_start_result('cancelled_during_setup')
            
            # Import openbrowser components
            from openbrowser import Agent, BrowserProfile, BrowserSession, CodeAgent

            self._log("info", "Initializing browser session...", "agent")

            if self.use_current_browser:
                # Use current browser via Chrome extension and CDP bridge
                await self._setup_current_browser(BrowserSession, BrowserProfile)
            else:
                # Standard flow: launch a new browser instance
                await self._setup_new_browser(BrowserSession, BrowserProfile)

            if self.is_cancelled:
                return self._cancelled_start_result('cancelled_during_setup')

            logger.info("Browser session started successfully")
            self._log("info", "Browser session started successfully", "browser")
            
            # Initialize LLM - use specified model or default to gemini-2.5-flash
            model_to_use = self.llm_model or settings.DEFAULT_LLM_MODEL
            logger.info(f"Using LLM model: {model_to_use}")
            self._log("info", f"Using LLM model: {model_to_use}", "llm")
            llm = self._create_llm(model_to_use)
            
            # Create appropriate agent
            if self.agent_type == "code":
                self._log("info", "Creating CodeAgent...", "agent")
                # Import CodeAgentTools to configure display_files_in_done_text
                from openbrowser.tools.service import CodeAgentTools

                # Create tools with display_files_in_done_text=False
                # This prevents raw file content from being included in the message text
                # since we send file attachments separately
                tools = CodeAgentTools(display_files_in_done_text=False)

                # Create step callback for code agent real-time streaming
                def code_step_callback(step_info: dict):
                    self._handle_code_agent_step(step_info)

                self.agent = CodeAgent(
                    task=self.task,
                    llm=llm,
                    browser_session=self.browser_session,  # Use browser_session parameter
                    max_steps=self.max_steps,
                    use_vision=self.use_vision,
                    tools=tools,
                    register_new_step_callback=code_step_callback,
                )
            else:
                self._log("info", "Creating Browser Agent...", "agent")
                # Create step callback for browser agent
                async def step_callback(browser_state, agent_output, step_number):
                    await self._handle_browser_agent_step(browser_state, agent_output, step_number)
                
                self.agent = Agent(
                    task=self.task,
                    llm=llm,
                    browser_session=self.browser_session,  # Use browser_session parameter
                    use_vision=self.use_vision,
                    register_new_step_callback=step_callback,
                    use_signal_handler=False,
                )
            
            # Run the agent
            logger.info(f"Starting {self.agent_type} agent for task: {self.task[:50]}...")
            self._log("info", f"Starting {self.agent_type} agent execution...", "agent")
            
            if self.is_cancelled and hasattr(self.agent, 'stop'):
                self.agent.stop()
            if self.agent_type == "code":
                result = await self._run_code_agent()
            else:
                result = await self._run_browser_agent()

            if self.completed_at is None:
                self.completed_at = _utcnow()
            if result.get('cancelled'):
                self._log("warning", "Task was cancelled", "agent")
            elif not result.get('success'):
                self._log(
                    "error",
                    f"Task failed: {result.get('terminal_reason') or self.error or 'agent reported failure'}",
                    "agent",
                )
            else:
                self._log("info", "Task completed successfully", "agent")
            return result
            
        except asyncio.CancelledError:
            self.is_cancelled = True
            self.completed_at = _utcnow()
            self.error = "Task was cancelled"
            self._log("warning", "Task was cancelled", "agent")
            raise
        except Exception as e:
            if self.is_cancelled:
                return self._cancelled_start_result('cancelled_during_setup')
            logger.exception(f"Agent error: {e}")
            self.completed_at = _utcnow()
            self.error = str(e)
            self._log("error", f"Agent error: {str(e)}", "agent")
            if self.on_error_callback:
                self.on_error_callback(str(e))
            raise
        finally:
            self.is_running = False
            await self._cleanup_after_run()

    async def _cleanup_after_run(self) -> None:
        """Run cleanup to completion even if the caller is cancelled."""
        cleanup_task = asyncio.create_task(self._cleanup())
        caller_cancelled = False
        while not cleanup_task.done():
            try:
                await asyncio.shield(cleanup_task)
            except asyncio.CancelledError:
                caller_cancelled = True
        if cleanup_task.cancelled():
            logger.warning('Cleanup task was cancelled independently')
        else:
            cleanup_error = cleanup_task.exception()
            if cleanup_error is not None:
                logger.warning(f"Cleanup error: {cleanup_error}")
        if caller_cancelled:
            if self.result is None:
                raise asyncio.CancelledError()
            logger.warning('Cleanup was interrupted after the task reached a terminal result')

    async def _run_code_agent(self) -> dict[str, Any]:
        """Run CodeAgent with step tracking."""
        # CodeAgent doesn't have per-step callbacks like Agent,
        # so we run it and extract results after
        await self.agent.run(max_steps=self.max_steps)
        if self.completed_at is None:
            self.completed_at = _utcnow()

        status = getattr(self.agent, 'status', None)
        phase = getattr(status, 'phase', None)
        phase_value = getattr(phase, 'value', phase)
        terminal_result = getattr(status, 'result', None) if status is not None else None
        terminal_error = getattr(status, 'error', None) if status is not None else None
        terminal_reason = getattr(status, 'terminal_reason', None) if status is not None else None
        terminal_success = getattr(status, 'success', None) if status is not None else None

        if phase_value == 'cancelled':
            self.is_cancelled = True
            self.result = terminal_result or 'Task was cancelled'
            self.success = False
        elif phase_value == 'failed':
            self.is_cancelled = False
            self.error = terminal_error or terminal_reason or 'Task failed'
            self.result = terminal_result or f'Task failed: {self.error}'
            self.success = False
        elif phase_value == 'max_steps':
            self.is_cancelled = False
            self.result = terminal_result or 'Task incomplete: maximum steps reached'
            self.success = False
        elif phase_value == 'succeeded':
            self.is_cancelled = False
            self.result = terminal_result if terminal_result is not None else 'Task completed'
            self.success = terminal_success is True
        elif status is None:
            # Legacy fallback for agents without an explicit status.
            is_done = self.agent._is_task_done()
            task_result = self.agent.namespace.get('_task_result', '')
            task_success = self.agent.namespace.get('_task_success', False)
            self.result = task_result if task_result else 'Task completed'
            self.success = bool(task_success) if is_done else False
        else:
            self.is_cancelled = bool(getattr(status, 'cancellation_requested', False))
            self.error = f'CodeAgent returned without a terminal phase: {phase_value}'
            self.result = 'Task finished without a terminal state'
            self.success = False
        if not self.result:
            self.result = 'Task completed' if self.success else 'Task finished without a result'

        terminal_phases = {'succeeded', 'failed', 'max_steps', 'cancelled'}
        terminal_phase = phase_value if phase_value in terminal_phases else None

        # Collect file attachments from CodeAgent
        attachments = self._collect_code_agent_attachments()

        # Send final output with the truthful success flag
        if self.on_output_callback:
            self.on_output_callback(self.result, bool(self.success))

        if self.completed_at is None:
            self.completed_at = _utcnow()
        duration = (self.completed_at - self.started_at).total_seconds() if self.completed_at and self.started_at else 0

        return {
            "task_id": self.task_id,
            "result": self.result,
            "success": bool(self.success),
            "cancelled": bool(self.is_cancelled),
            "phase": phase_value,
            "terminal_phase": terminal_phase,
            "terminal_reason": terminal_reason,
            "total_steps": len(self.agent.complete_history),
            "duration_seconds": duration,
            "attachments": attachments,
        }

    def _collect_code_agent_attachments(self) -> list[dict[str, Any]]:
        """Collect file attachments from CodeAgent namespace."""
        import os
        from pathlib import Path
        attachments = []
        
        self._log("info", "Collecting file attachments...", "agent")
        
        # Check for files in namespace
        if hasattr(self.agent, 'namespace'):
            namespace = self.agent.namespace
            
            # Get the FileSystem's data directory if available
            file_system_dir = None
            if hasattr(self.agent, 'file_system') and self.agent.file_system:
                file_system_dir = Path(self.agent.file_system.get_dir())
                logger.info(f"FileSystem directory: {file_system_dir}")
                self._log("info", f"FileSystem directory: {file_system_dir}", "agent")
            
            # Get current working directory
            cwd = Path.cwd()
            logger.info(f"Current working directory: {cwd}")
            self._log("info", f"Current working directory: {cwd}", "agent")
            
            # Prefer the run-owned snapshot after done(); namespace values can
            # still be mutated by user code after that await completes.
            status = getattr(self.agent, 'status', None)
            status_attachments = getattr(status, 'attachments', None)
            if status is not None and isinstance(status_attachments, list):
                attachment_paths = list(status_attachments)
                self._log("info", f"Using CodeAgent attachment snapshot: {attachment_paths}", "agent")
            elif '_task_attachments' in namespace and isinstance(namespace['_task_attachments'], list):
                attachment_paths = list(namespace['_task_attachments'])
                self._log("info", f"Found _task_attachments: {attachment_paths}", "agent")
            else:
                attachment_paths = []
                self._log("info", "No completion attachment snapshot found", "agent")

            if attachment_paths:
                for file_path in attachment_paths:
                    if isinstance(file_path, str):
                        # Try multiple locations for the file
                        paths_to_try = [
                            Path(file_path),  # As-is (might be absolute)
                        ]
                        
                        # If it's a relative path, try various directories
                        if not os.path.isabs(file_path):
                            basename = os.path.basename(file_path)
                            # Try current working directory
                            paths_to_try.append(cwd / file_path)
                            paths_to_try.append(cwd / basename)
                            # Try FileSystem directory
                            if file_system_dir:
                                paths_to_try.append(file_system_dir / file_path)
                                paths_to_try.append(file_system_dir / basename)
                            # Try parent directory (in case backend is in subdirectory)
                            paths_to_try.append(cwd.parent / file_path)
                            paths_to_try.append(cwd.parent / basename)
                            # Try openbrowser_agent_data directory
                            paths_to_try.append(cwd / 'openbrowser_agent_data' / basename)
                            paths_to_try.append(cwd.parent / 'openbrowser_agent_data' / basename)
                            # Try browseruse_agent_data directory (legacy)
                            paths_to_try.append(cwd / 'browseruse_agent_data' / basename)
                            paths_to_try.append(cwd.parent / 'browseruse_agent_data' / basename)
                        
                        # Try each path until we find the file
                        found = False
                        for try_path in paths_to_try:
                            try_path = Path(try_path).resolve()
                            if try_path.exists() and try_path.is_file():
                                try:
                                    content = try_path.read_text(encoding='utf-8')
                                    
                                    file_name = try_path.name
                                    file_type = self._get_file_type(file_name)
                                    file_size = try_path.stat().st_size
                                    
                                    attachments.append({
                                        "name": file_name,
                                        "content": content,
                                        "type": file_type,
                                        "size": file_size,
                                        "url": f"file://{try_path}",
                                    })
                                    logger.info(f"Collected attachment: {file_name} ({file_size} bytes) from {try_path}")
                                    self._log("info", f"Collected attachment: {file_name} ({file_size} bytes)", "agent")
                                    found = True
                                    break
                                except Exception as e:
                                    logger.warning(f"Failed to read file {try_path}: {e}")
                                    self._log("warning", f"Failed to read file {try_path}: {e}", "agent")
                        
                        if not found:
                            logger.warning(f"Attachment file not found in any location: {file_path}")
                            self._log("warning", f"Attachment file not found: {file_path}", "agent")
                            # Log all tried paths for debugging
                            for p in paths_to_try:
                                logger.debug(f"  Tried: {p} (exists: {Path(p).exists()})")
            # Also check for common file-related variables as fallback
            file_vars = ['output_file', 'result_file', 'data_file', 'csv_file', 'json_file', 'saved_file']
            for var_name in file_vars:
                if var_name in namespace:
                    file_content = namespace[var_name]
                    if isinstance(file_content, str) and len(file_content) > 0:
                        # Only add if it looks like actual file content (not just a filename)
                        # Skip if content is just a short filename-like string
                        if len(file_content) > 50 or '\n' in file_content or ',' in file_content:
                            # Determine file type from variable name
                            file_type = 'text'
                            file_name = f'{var_name}.txt'
                            if 'csv' in var_name:
                                file_type = 'csv'
                                file_name = f'{var_name}.csv'
                            elif 'json' in var_name:
                                file_type = 'json'
                                file_name = f'{var_name}.json'
                            
                            attachments.append({
                                "name": file_name,
                                "content": file_content,
                                "type": file_type,
                                "size": len(file_content.encode('utf-8')),
                            })
                            self._log("info", f"Collected fallback attachment from variable: {var_name}", "agent")
            
            # Check for _files list (explicit file outputs)
            if '_files' in namespace and isinstance(namespace['_files'], list):
                for file_info in namespace['_files']:
                    if isinstance(file_info, dict):
                        attachments.append({
                            "name": file_info.get('name', 'file'),
                            "content": file_info.get('content'),
                            "type": file_info.get('type', 'text'),
                            "mime_type": file_info.get('mime_type'),
                            "size": file_info.get('size'),
                            "url": file_info.get('url'),
                        })
                        self._log("info", f"Collected explicit file: {file_info.get('name', 'file')}", "agent")
        
        self._log("info", f"Total attachments collected: {len(attachments)}", "agent")
        return attachments

    async def _run_browser_agent(self) -> dict[str, Any]:
        """Run Browser Agent with step tracking."""
        history = None
        run_error_message = None
        try:
            history = await self.agent.run(max_steps=self.max_steps)
        except asyncio.CancelledError:
            status = getattr(self.agent, 'status', None)
            phase = getattr(status, 'phase', None)
            phase_value = getattr(phase, 'value', phase)
            if phase_value not in {'succeeded', 'failed', 'max_steps', 'stopped', 'cancelled'}:
                raise
            history = getattr(self.agent, 'history', None)
        except Exception as run_error:
            status = getattr(self.agent, 'status', None)
            phase = getattr(status, 'phase', None)
            phase_value = getattr(phase, 'value', phase)
            if phase_value not in {'succeeded', 'failed', 'max_steps', 'stopped', 'cancelled'}:
                raise
            run_error_message = f'{type(run_error).__name__}: {run_error}'
            history = getattr(self.agent, 'history', None)

        if self.completed_at is None:
            self.completed_at = _utcnow()

        status = getattr(self.agent, 'status', None)
        phase = getattr(status, 'phase', None)
        phase_value = getattr(phase, 'value', phase)
        terminal_phases = {'succeeded', 'failed', 'max_steps', 'stopped', 'cancelled'}
        terminal_phase = phase_value if phase_value in terminal_phases else None
        terminal_result = getattr(status, 'result', None) if status is not None else None
        terminal_error = getattr(status, 'error', None) if status is not None else None
        terminal_reason = getattr(status, 'terminal_reason', None) if status is not None else None
        terminal_success = getattr(status, 'success', None) if status is not None else None
        cancelled = phase_value in {'stopped', 'cancelled'} or bool(self.is_cancelled)

        if cancelled:
            self.is_cancelled = True
            legacy_result = history.final_result() if status is None else None
            self.result = terminal_result or legacy_result or 'Task was cancelled'
            self.success = False
        elif phase_value == 'failed':
            self.is_cancelled = False
            self.error = terminal_error or run_error_message or terminal_reason or 'Task failed'
            self.result = terminal_result or f'Task failed: {self.error}'
            self.success = False
        elif phase_value == 'max_steps':
            self.is_cancelled = False
            self.result = terminal_result or 'Task incomplete: maximum steps reached'
            self.success = False
        elif phase_value == 'succeeded':
            self.is_cancelled = False
            self.result = terminal_result or history.final_result() or 'Task completed'
            self.success = terminal_success is True
        elif status is None:
            self.result = history.final_result() or 'Task completed'
            self.success = history.is_successful()
        else:
            self.is_cancelled = bool(getattr(status, 'stop_requested', False))
            self.error = f'Browser Agent returned without a terminal phase: {phase_value}'
            self.result = 'Task finished without a terminal state'
            self.success = False

        if not self.result:
            self.result = 'Task completed' if self.success else 'Task finished without a result'
        
        # Collect file attachments from Browser Agent
        attachments = self._collect_browser_agent_attachments(history)
        
        # Send final output
        if self.on_output_callback:
            self.on_output_callback(self.result, bool(self.success))
        
        duration = history.total_duration_seconds() if history else 0
        
        return {
            "task_id": self.task_id,
            "result": self.result,
            "success": bool(self.success),
            "cancelled": cancelled,
            "phase": phase_value,
            "terminal_phase": terminal_phase,
            "terminal_reason": terminal_reason,
            "total_steps": len(history.history) if history else 0,
            "duration_seconds": duration,
            "attachments": attachments,
        }

    def _collect_browser_agent_attachments(self, history) -> list[dict[str, Any]]:
        """Collect file attachments from Browser Agent history."""
        attachments = []
        
        if history and hasattr(history, 'history'):
            for item in history.history:
                # Check for attachments in action results
                if hasattr(item, 'result') and item.result:
                    for result in item.result if isinstance(item.result, list) else [item.result]:
                        if hasattr(result, 'attachments') and result.attachments:
                            for att in result.attachments:
                                if isinstance(att, str):
                                    # Legacy format: just a filename
                                    attachments.append({
                                        "name": att.split('/')[-1],
                                        "url": att,
                                        "type": self._get_file_type(att),
                                    })
                                elif isinstance(att, dict):
                                    attachments.append(att)
        
        return attachments

    def _get_file_type(self, filename: str) -> str:
        """Get file type from filename."""
        ext = filename.split('.')[-1].lower() if '.' in filename else ''
        type_map = {
            'csv': 'csv',
            'json': 'json',
            'txt': 'text',
            'md': 'text',
            'log': 'text',
            'png': 'image',
            'jpg': 'image',
            'jpeg': 'image',
            'gif': 'image',
            'webp': 'image',
            'svg': 'image',
            'pdf': 'pdf',
            'py': 'code',
            'js': 'code',
            'ts': 'code',
            'html': 'code',
            'css': 'code',
        }
        return type_map.get(ext, 'unknown')

    async def _handle_browser_agent_step(self, browser_state, agent_output, step_number):
        """Handle a step update from Browser Agent."""
        self.current_step = step_number
        
        if self.on_step_callback:
            step_data = {
                "step_number": step_number,
                "total_steps": self.max_steps,
            }
            
            if agent_output:
                current_state = agent_output.current_state
                if current_state:
                    step_data["thinking"] = current_state.thinking
                    step_data["memory"] = current_state.memory
                    step_data["next_goal"] = current_state.next_goal
                    step_data["evaluation"] = current_state.evaluation_previous_goal
                
                # Get action info
                if agent_output.action:
                    actions = []
                    for action in agent_output.action:
                        action_data = action.model_dump(exclude_unset=True)
                        if action_data:
                            action_name = next(iter(action_data.keys()))
                            actions.append(action_name)
                    step_data["action"] = ", ".join(actions)
            
            self.on_step_callback(step_data)
        
        # Send screenshot if available
        if self.on_screenshot_callback and browser_state and browser_state.screenshot:
            self.on_screenshot_callback(browser_state.screenshot, step_number)

    def _handle_code_agent_step(self, step_info: dict):
        """Handle a step update from CodeAgent.

        Decomposes step_info into individual event callbacks (step_update,
        output, screenshot, log) so the frontend receives progressive updates.
        """
        step_num = step_info.get("step_number", 0)
        total = step_info.get("total_steps", self.max_steps)
        self.current_step = step_num

        # 1. Emit step_update (shows thinking/reasoning in chat)
        if self.on_step_callback:
            step_data: dict[str, Any] = {
                "step_number": step_num,
                "total_steps": total,
            }
            if step_info.get("thinking"):
                step_data["thinking"] = step_info["thinking"]
            if step_info.get("code"):
                step_data["code"] = step_info["code"]
            self.on_step_callback(step_data)

        # 2. Emit code execution output
        if self.on_output_callback and step_info.get("output"):
            is_done = step_info.get("is_done", False)
            self.on_output_callback(step_info["output"], is_done)

        # 3. Emit screenshot
        if self.on_screenshot_callback and step_info.get("screenshot_base64"):
            self.on_screenshot_callback(step_info["screenshot_base64"], step_num)

        # 4. Emit log events for step progress with code preview
        code = step_info.get("code", "")
        code_preview = ""
        if code:
            first_line = next(
                (l.strip() for l in code.split("\n") if l.strip() and not l.strip().startswith("#")),
                "",
            )
            if first_line:
                code_preview = f": {first_line[:120]}"
        self._log("info", f"Step {step_num}/{total} executed{code_preview}", "code", step_num)
        if step_info.get("error"):
            error_preview = step_info["error"][:200]
            self._log("warning", f"Code error: {error_preview}", "code", step_num)

    def _create_llm(self, model_name: str):
        """Create an LLM instance based on model name."""
        model_lower = model_name.lower()
        
        if "gpt" in model_lower or "openai" in model_lower:
            from openbrowser import ChatOpenAI
            return ChatOpenAI(model=model_name)
        elif "claude" in model_lower or "anthropic" in model_lower:
            from openbrowser import ChatAnthropic
            return ChatAnthropic(model=model_name)
        elif "gemini" in model_lower or "google" in model_lower:
            from openbrowser import ChatGoogle
            return ChatGoogle(model=model_name)
        elif "groq" in model_lower:
            from openbrowser import ChatGroq
            return ChatGroq(model=model_name)
        else:
            # Default to ChatBrowserUse
            from openbrowser import ChatBrowserUse
            return ChatBrowserUse()

    async def pause(self) -> bool:
        """Pause the agent and report whether the request was accepted."""
        if self.agent and hasattr(self.agent, 'pause'):
            accepted = bool(self.agent.pause())
            self.is_paused = accepted
            return accepted
        return False

    async def resume(self) -> bool:
        """Resume the agent and report whether it was paused."""
        if self.agent and hasattr(self.agent, 'resume'):
            accepted = bool(self.agent.resume())
            self.is_paused = False
            return accepted
        return False

    async def cancel(self) -> bool:
        """Cancel the agent and report whether the request was accepted."""
        if self.completed_at is not None:
            return False
        if self.agent and hasattr(self.agent, 'stop'):
            accepted = self.agent.stop() is not False
            if accepted:
                self.is_cancelled = True
                self.is_paused = False
            return accepted
        self.is_cancelled = True
        return True

    async def _cleanup(self):
        """Clean up resources."""
        try:
            if self.agent and hasattr(self.agent, 'close'):
                await self.agent.close()
            if self.browser_session:
                if self.use_current_browser:
                    # Stop gracefully -- keep user's browser alive
                    await self.browser_session.stop()
                else:
                    await self.browser_session.kill()
            # Stop CDP bridge
            if self.cdp_bridge:
                await self.cdp_bridge.stop()
                self.cdp_bridge = None
            # Detach debugger via extension
            if self.use_current_browser and self._debugger_attached:
                try:
                    from app.websocket.extension_handler import extension_manager
                    extension_id = extension_manager.get_any_extension_id(self.owner)
                    if extension_id:
                        await extension_manager.send_command(extension_id, {
                            "type": "detach_debugger",
                        })
                        self._debugger_attached = False
                except Exception:
                    pass
            # Clean up VNC session
            if self.vnc_session:
                await vnc_service.destroy_session(self.task_id)
                self.vnc_session = None
        except Exception as e:
            logger.warning(f"Cleanup error: {e}")


class AgentManager:
    """Manages multiple agent sessions."""

    def __init__(self, max_concurrent: int = 10):
        self.max_concurrent = max_concurrent
        self.sessions: dict[str, AgentSession] = {}
        self._lock = asyncio.Lock()

    async def create_session(
        self,
        task: str,
        agent_type: str = "code",
        max_steps: int = 50,
        use_vision: bool = True,
        llm_model: str | None = None,
        enable_vnc: bool = True,
        use_current_browser: bool = False,
        owner: str = "anonymous-local-user",
        **callbacks,
    ) -> AgentSession:
        """Create a new agent session."""
        task_id = str(uuid4())
        return await self.create_session_with_id(
            task_id=task_id,
            task=task,
            agent_type=agent_type,
            max_steps=max_steps,
            use_vision=use_vision,
            llm_model=llm_model,
            enable_vnc=enable_vnc,
            use_current_browser=use_current_browser,
            owner=owner,
            **callbacks,
        )

    async def create_session_with_id(
        self,
        task_id: str,
        task: str,
        agent_type: str = "code",
        max_steps: int = 50,
        use_vision: bool = True,
        llm_model: str | None = None,
        enable_vnc: bool = True,
        use_current_browser: bool = False,
        on_step_callback: Callable[[dict[str, Any]], None] | None = None,
        on_output_callback: Callable[[str, bool], None] | None = None,
        on_screenshot_callback: Callable[[str | None, int], None] | None = None,
        on_thinking_callback: Callable[[str], None] | None = None,
        on_error_callback: Callable[[str], None] | None = None,
        on_log_callback: Callable[[str, str, str | None, int | None], None] | None = None,
        on_vnc_info_callback: Callable[[dict[str, Any]], None] | None = None,
        owner: str = "anonymous-local-user",
    ) -> AgentSession:
        """Create a new agent session with a specific task ID."""
        async with self._lock:
            if len(self.sessions) >= self.max_concurrent:
                raise RuntimeError(f"Maximum concurrent sessions ({self.max_concurrent}) reached")

            session = AgentSession(
                task_id=task_id,
                task=task,
                agent_type=agent_type,
                max_steps=max_steps,
                use_vision=use_vision,
                llm_model=llm_model,
                enable_vnc=enable_vnc,
                use_current_browser=use_current_browser,
                on_step_callback=on_step_callback,
                on_output_callback=on_output_callback,
                on_screenshot_callback=on_screenshot_callback,
                on_thinking_callback=on_thinking_callback,
                on_error_callback=on_error_callback,
                on_log_callback=on_log_callback,
                on_vnc_info_callback=on_vnc_info_callback,
                owner=owner,
            )
            self.sessions[task_id] = session
            return session

    async def get_session(self, task_id: str) -> AgentSession | None:
        """Get a session by task ID."""
        return self.sessions.get(task_id)

    async def remove_session(self, task_id: str):
        """Remove a session."""
        async with self._lock:
            if task_id in self.sessions:
                session = self.sessions.pop(task_id)
                if session.is_running:
                    await session.cancel()

    async def cleanup_completed(self):
        """Remove completed sessions."""
        async with self._lock:
            to_remove = [
                task_id for task_id, session in self.sessions.items()
                if not session.is_running and session.completed_at
            ]
            for task_id in to_remove:
                del self.sessions[task_id]


# Global agent manager instance
agent_manager = AgentManager()

