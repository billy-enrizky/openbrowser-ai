import asyncio
import enum
import json
import logging
import math
import os
from typing import Any, Generic, TypeVar, cast

try:
    from lmnr import Laminar  # type: ignore
except ImportError:
    Laminar = None  # type: ignore
from pydantic import BaseModel

from openbrowser.browser import BrowserSession
from openbrowser.browser.events import (
    ClickElementEvent,
    CloseTabEvent,
    GetDropdownOptionsEvent,
    GoBackEvent,
    ScrollEvent,
    ScrollToTextEvent,
    SendKeysEvent,
    SwitchTabEvent,
    TabClosedEvent,
    TypeTextEvent,
    UploadFileEvent,
)
from openbrowser.browser.focus import FocusTargetCode, FocusTargetError, FocusTransitionBudget
from openbrowser.browser.navigation_errors import navigation_failure_message
from openbrowser.browser.tabs import TabError, TabRegistry
from openbrowser.browser.views import BrowserError
from openbrowser.dom.service import EnhancedDOMTreeNode
from openbrowser.filesystem.file_system import FileSystem
from openbrowser.llm.base import BaseChatModel
from openbrowser.llm.messages import SystemMessage, UserMessage
from openbrowser.models import ActionResult
from openbrowser.observability import observe_debug
from openbrowser.tools.action_availability import (
    ActionAvailabilityCode,
    ActionAvailabilityError,
    ToolAvailabilitySnapshot,
)
from openbrowser.tools.action_readiness import (
    ActionReadinessError,
    require_element_index,
)
from openbrowser.tools.registry.service import Registry
from openbrowser.tools.registry.views import ActionModel
from openbrowser.tools.utils import get_click_description
from openbrowser.tools.views import (
    BrowserWebSearchAction,
    ClickElementAction,
    ClickXYAction,
    CloseTabAction,
    DoneAction,
    ExtractAction,
    GetDropdownOptionsAction,
    HoverXYAction,
    InputTextAction,
    NavigateAction,
    NoParamsAction,
    ScrollAction,
    ScrollXYAction,
    SelectDropdownOptionAction,
    SendKeysAction,
    StructuredOutputAction,
    SwitchTabAction,
    UploadFileAction,
)
from openbrowser.utils import time_execution_sync

logger = logging.getLogger(__name__)


def _tab_error_text(action: str, tab_id: str, error: TabError) -> str:
    """Render a tab resolution failure with every actionable detail."""
    detail = f"Failed to {action} tab {tab_id}: {error}"
    if error.candidates:
        detail = f"{detail} Candidates: {', '.join(error.candidates)}."
    if error.hint:
        detail = f"{detail} Hint: {error.hint}"
    return detail


# Import EnhancedDOMTreeNode and rebuild event models that have forward references to it
# This must be done after all imports are complete
ClickElementEvent.model_rebuild()
TypeTextEvent.model_rebuild()
ScrollEvent.model_rebuild()
UploadFileEvent.model_rebuild()

Context = TypeVar("Context")

T = TypeVar("T", bound=BaseModel)


def _detect_sensitive_key_name(text: str, sensitive_data: dict[str, str | dict[str, str]] | None) -> str | None:
    """Detect which sensitive key name corresponds to the given text value."""
    if not sensitive_data or not text:
        return None

    # Collect all sensitive values and their keys
    for domain_or_key, content in sensitive_data.items():
        if isinstance(content, dict):
            # New format: {domain: {key: value}}
            for key, value in content.items():
                if value and value == text:
                    return key
        elif content:  # Old format: {key: value}
            if content == text:
                return domain_or_key

    return None


def handle_browser_error(e: BrowserError) -> ActionResult:
    if e.long_term_memory is not None:
        if e.short_term_memory is not None:
            return ActionResult(
                extracted_content=e.short_term_memory,
                error=e.long_term_memory,
                include_extracted_content_only_once=True,
            )
        else:
            return ActionResult(error=e.long_term_memory)
    # Fallback to original error handling if long_term_memory is None
    logger.warning(
        "⚠️ A BrowserError was raised without long_term_memory - always set long_term_memory when raising BrowserError to propagate right messages to LLM."
    )
    raise e


class Tools(Generic[Context]):
    def __init__(
        self,
        exclude_actions: list[str] = [],
        output_model: type[T] | None = None,
        display_files_in_done_text: bool = True,
    ):
        self.registry = Registry[Context](exclude_actions)
        self.display_files_in_done_text = display_files_in_done_text

        """Register all default browser actions"""

        self._register_done_action(output_model)

        # Basic Navigation Actions
        @self.registry.action(
            "",
            param_model=BrowserWebSearchAction,
        )
        async def browser_web_search(params: BrowserWebSearchAction, browser_session: BrowserSession):
            import urllib.parse

            # Encode query for URL safety
            encoded_query = urllib.parse.quote_plus(params.query)

            # Build search URL based on search engine
            search_engines = {
                "duckduckgo": f"https://duckduckgo.com/?q={encoded_query}",
                "google": f"https://www.google.com/search?q={encoded_query}&udm=14",
                "bing": f"https://www.bing.com/search?q={encoded_query}",
            }

            if params.engine.lower() not in search_engines:
                return ActionResult(
                    error=f"Unsupported search engine: {params.engine}. Options: duckduckgo, google, bing"
                )

            search_url = search_engines[params.engine.lower()]

            # Simple tab logic: use current tab by default
            use_new_tab = False

            # Dispatch navigation event
            try:
                await browser_session.navigate_to(search_url, new_tab=use_new_tab)
                memory = f"Searched {params.engine.title()} for '{params.query}'"
                msg = f"🔍  {memory}"
                logger.info(msg)
                return ActionResult(extracted_content=memory, long_term_memory=memory)
            except Exception as e:
                logger.error(f"Failed to search {params.engine}: {e}")
                return ActionResult(error=f'Failed to search {params.engine} for "{params.query}": {str(e)}')

        @self.registry.action(
            "",
            param_model=NavigateAction,
        )
        async def navigate(params: NavigateAction, browser_session: BrowserSession):
            try:
                # Dispatch navigation event
                navigation_kwargs: dict[str, Any] = {}
                if params.wait_until is not None:
                    navigation_kwargs["wait_until"] = params.wait_until
                if params.timeout_ms is not None:
                    navigation_kwargs["timeout_ms"] = params.timeout_ms
                await browser_session.navigate_to(params.url, new_tab=params.new_tab, **navigation_kwargs)

                if params.new_tab:
                    memory = f"Opened new tab with URL {params.url}"
                    msg = f"🔗  Opened new tab with url {params.url}"
                else:
                    memory = f"Navigated to {params.url}"
                    msg = f"🔗 {memory}"

                logger.info(msg)
                return ActionResult(extracted_content=msg, long_term_memory=memory)
            except Exception as e:
                error_msg = str(e)
                # Always log the actual error first for debugging
                browser_session.logger.error(f"❌ Navigation failed: {error_msg}")
                proxy_settings = getattr(getattr(browser_session, "browser_profile", None), "proxy", None)
                proxy_server = getattr(proxy_settings, "server", None) if proxy_settings is not None else None

                # Check if it's specifically a RuntimeError about CDP client
                if isinstance(e, RuntimeError) and "CDP client not initialized" in error_msg:
                    browser_session.logger.error("❌ Browser connection failed - CDP client not properly initialized")
                    return ActionResult(error=f"Browser connection error: {error_msg}")
                elif "ERR_BLOCKED_BY_CLIENT" in error_msg:
                    return ActionResult(error=f"The browser blocked navigation to {params.url} ({error_msg})")
                elif "ERR_CERT_" in error_msg:
                    return ActionResult(
                        error=f"The browser rejected the TLS certificate for {params.url} ({error_msg})"
                    )
                # Check for network-related errors
                elif (
                    failure := navigation_failure_message(params.url, error_msg, proxy_server=proxy_server)
                ) is not None:
                    browser_session.logger.warning(f"⚠️ {failure} - {error_msg}")
                    return ActionResult(error=failure)
                else:
                    # Return error in ActionResult instead of re-raising
                    return ActionResult(error=f"Navigation failed: {str(e)}")

        @self.registry.action("", param_model=NoParamsAction)
        async def go_back(_: NoParamsAction, browser_session: BrowserSession):
            try:
                event = browser_session.event_bus.dispatch(GoBackEvent())
                await event
                final_url = await event.event_result(raise_if_any=True, raise_if_none=False)
                memory = (
                    f"Navigated back to {final_url}" if isinstance(final_url, str) and final_url else "Navigated back"
                )
                msg = f"🔙  {memory}"
                logger.info(msg)
                return ActionResult(extracted_content=memory)
            except Exception as e:
                logger.error(f"Failed to dispatch GoBackEvent: {type(e).__name__}: {e}")
                error_msg = f"Failed to go back: {str(e)}"
                return ActionResult(error=error_msg)

        @self.registry.action("")
        async def wait(seconds: float = 3):
            # Sleep the full requested duration. Subtracting model latency made
            # short waits end early and broke the caller's stated contract.
            # Fractional seconds are valid; cap only values above 30 seconds.
            requested_seconds = float(seconds)
            if math.isfinite(requested_seconds):
                actual_seconds = min(max(requested_seconds, 0.0), 30.0)
            else:
                actual_seconds = 30.0 if requested_seconds > 0 else 0.0
            if actual_seconds != requested_seconds:
                memory = f"Waited for {actual_seconds:g} seconds (capped from {requested_seconds:g})"
            else:
                memory = f"Waited for {actual_seconds:g} seconds"
            logger.info(f"🕒 waited for {actual_seconds:g} seconds")
            await asyncio.sleep(actual_seconds)
            return ActionResult(extracted_content=memory, long_term_memory=memory)

        # Element Interaction Actions

        @self.registry.action(
            "",
            param_model=ClickElementAction,
        )
        async def click(params: ClickElementAction, browser_session: BrowserSession):
            # Dispatch click event with node
            try:
                # Require an index that exists in the current browser state.
                selector_map = await browser_session.get_selector_map()
                try:
                    index = require_element_index(params.index, selector_map=selector_map, action="click")
                except ActionReadinessError as readiness_error:
                    logger.warning(f"⚠️ {readiness_error}")
                    return ActionResult(error=str(readiness_error))
                node = selector_map[index]

                # Get description of clicked element
                element_desc = get_click_description(node)

                # Highlight the element being clicked (truly non-blocking)
                asyncio.create_task(browser_session.highlight_interaction_element(node))

                event = browser_session.event_bus.dispatch(ClickElementEvent(node=node))
                await event
                # Wait for handler to complete and get any exception or metadata
                click_metadata = await event.event_result(raise_if_any=True, raise_if_none=False)

                # Check if result contains validation error (e.g., trying to click <select> or file input)
                if isinstance(click_metadata, dict) and "validation_error" in click_metadata:
                    error_msg = click_metadata["validation_error"]
                    # If it's a select element, try to get dropdown options as a helpful shortcut
                    if "Cannot click on <select> elements." in error_msg:
                        try:
                            return await dropdown_options(
                                params=GetDropdownOptionsAction(index=params.index), browser_session=browser_session
                            )
                        except Exception as dropdown_error:
                            logger.debug(
                                f"Failed to get dropdown options as shortcut during click on dropdown: {type(dropdown_error).__name__}: {dropdown_error}"
                            )
                    return ActionResult(error=error_msg)

                # Build memory with element info
                memory = f"Clicked {element_desc}"
                logger.info(memory)

                # Include click coordinates in metadata if available
                return ActionResult(
                    extracted_content=memory,
                    metadata=click_metadata if isinstance(click_metadata, dict) else None,
                )
            except BrowserError as e:
                return handle_browser_error(e)
            except Exception as e:
                error_msg = f"Failed to click element {params.index}: {str(e)}"
                return ActionResult(error=error_msg)

        @self.registry.action(
            "",
            param_model=InputTextAction,
        )
        async def input(
            params: InputTextAction,
            browser_session: BrowserSession,
            has_sensitive_data: bool = False,
            sensitive_data: dict[str, str | dict[str, str]] | None = None,
        ):
            # Require an index that exists in the current browser state.
            selector_map = await browser_session.get_selector_map()
            try:
                index = require_element_index(params.index, selector_map=selector_map, action="input_text")
            except ActionReadinessError as readiness_error:
                logger.warning(f"⚠️ {readiness_error}")
                return ActionResult(error=str(readiness_error))
            node = selector_map[index]

            # Highlight the element being typed into (truly non-blocking)
            asyncio.create_task(browser_session.highlight_interaction_element(node))

            # Dispatch type text event with node
            try:
                # Detect which sensitive key is being used
                sensitive_key_name = None
                if has_sensitive_data and sensitive_data:
                    sensitive_key_name = _detect_sensitive_key_name(params.text, sensitive_data)

                event = browser_session.event_bus.dispatch(
                    TypeTextEvent(
                        node=node,
                        text=params.text,
                        clear=params.clear,
                        is_sensitive=has_sensitive_data,
                        sensitive_key_name=sensitive_key_name,
                    )
                )
                await event
                input_metadata = await event.event_result(raise_if_any=True, raise_if_none=False)

                # Create message with sensitive data handling
                if has_sensitive_data:
                    if sensitive_key_name:
                        msg = f"Typed {sensitive_key_name}"
                        log_msg = f"Typed <{sensitive_key_name}>"
                    else:
                        msg = "Typed sensitive data"
                        log_msg = "Typed <sensitive>"
                else:
                    msg = f"Typed '{params.text}'"
                    log_msg = f"Typed '{params.text}'"

                logger.debug(log_msg)

                # Include input coordinates in metadata if available
                return ActionResult(
                    extracted_content=msg,
                    long_term_memory=msg,
                    metadata=input_metadata if isinstance(input_metadata, dict) else None,
                )
            except BrowserError as e:
                return handle_browser_error(e)
            except Exception as e:
                # Log the full error for debugging
                logger.error(f"Failed to dispatch TypeTextEvent: {type(e).__name__}: {e}")
                error_msg = f"Failed to type text into element {params.index}: {e}"
                return ActionResult(error=error_msg)

        @self.registry.action(
            "",
            param_model=UploadFileAction,
        )
        async def upload_file(
            params: UploadFileAction,
            browser_session: BrowserSession,
            available_file_paths: list[str],
            file_system: FileSystem | None = None,
        ):
            # Check if file is in available_file_paths (user-provided or downloaded files)
            # For remote browsers (is_local=False), we allow absolute remote paths even if not tracked locally
            if params.path not in available_file_paths:
                # Also check if it's a recently downloaded file that might not be in available_file_paths yet
                downloaded_files = browser_session.downloaded_files
                if params.path not in downloaded_files:
                    # Finally, check if it's a file in the FileSystem service
                    if file_system and file_system.get_dir():
                        # Check if the file is actually managed by the FileSystem service
                        # The path should be just the filename for FileSystem files
                        file_obj = file_system.get_file(params.path)
                        if file_obj:
                            # File is managed by FileSystem, construct the full path
                            file_system_path = str(file_system.get_dir() / params.path)
                            params = UploadFileAction(index=params.index, path=file_system_path)
                        else:
                            # If browser is remote, allow passing a remote-accessible absolute path
                            if not browser_session.is_local:
                                pass
                            elif os.path.isabs(params.path) and os.path.exists(params.path):
                                # MCP mode: file_system tracks the file but it's not in get_file();
                                # allow absolute paths that exist on disk for local browsers
                                pass
                            else:
                                msg = f'File path {params.path} is not available. To fix: The user must add this file path to the available_file_paths parameter when creating the Agent. Example: Agent(task="...", llm=llm, browser=browser, available_file_paths=["{params.path}"])'
                                logger.error(msg)
                                return ActionResult(error=msg)
                    else:
                        # file_system is None (MCP mode) or has no directory
                        if not browser_session.is_local:
                            pass
                        elif os.path.isabs(params.path) and os.path.exists(params.path):
                            # MCP mode: no file_system provided; allow absolute paths
                            # that exist on disk for local browsers
                            pass
                        else:
                            msg = f'File path {params.path} is not available. To fix: The user must add this file path to the available_file_paths parameter when creating the Agent. Example: Agent(task="...", llm=llm, browser=browser, available_file_paths=["{params.path}"])'
                            raise BrowserError(message=msg, long_term_memory=msg)

            # For local browsers, ensure the file exists on the local filesystem
            if browser_session.is_local:
                if not os.path.exists(params.path):
                    msg = f"File {params.path} does not exist"
                    return ActionResult(error=msg)

            # Get the selector map to find the node
            selector_map = await browser_session.get_selector_map()
            try:
                index = require_element_index(params.index, selector_map=selector_map, action="upload_file")
            except ActionReadinessError as readiness_error:
                return ActionResult(error=str(readiness_error))

            node = selector_map[index]

            # Helper function to find file input near the selected element
            def find_file_input_near_element(
                node: EnhancedDOMTreeNode, max_height: int = 3, max_descendant_depth: int = 3
            ) -> EnhancedDOMTreeNode | None:
                """Find the closest file input to the selected element."""

                def find_file_input_in_descendants(n: EnhancedDOMTreeNode, depth: int) -> EnhancedDOMTreeNode | None:
                    if depth < 0:
                        return None
                    if browser_session.is_file_input(n):
                        return n
                    for child in n.children_nodes or []:
                        result = find_file_input_in_descendants(child, depth - 1)
                        if result:
                            return result
                    return None

                current = node
                for _ in range(max_height + 1):
                    # Check the current node itself
                    if browser_session.is_file_input(current):
                        return current
                    # Check all descendants of the current node
                    result = find_file_input_in_descendants(current, max_descendant_depth)
                    if result:
                        return result
                    # Check all siblings and their descendants
                    if current.parent_node:
                        for sibling in current.parent_node.children_nodes or []:
                            if sibling is current:
                                continue
                            if browser_session.is_file_input(sibling):
                                return sibling
                            result = find_file_input_in_descendants(sibling, max_descendant_depth)
                            if result:
                                return result
                    current = current.parent_node
                    if not current:
                        break
                return None

            # Try to find a file input element near the selected element
            file_input_node = find_file_input_near_element(node)

            # Highlight the file input element if found (truly non-blocking)
            if file_input_node:
                asyncio.create_task(browser_session.highlight_interaction_element(file_input_node))

            # If not found near the selected element, fallback to finding the closest file input to current scroll position
            if file_input_node is None:
                logger.info(
                    f"No file upload element found near index {params.index}, searching for closest file input to scroll position"
                )

                # Get current scroll position
                cdp_session = await browser_session.get_or_create_cdp_session()
                try:
                    scroll_info = await cdp_session.cdp_client.send.Runtime.evaluate(
                        params={"expression": "window.scrollY || window.pageYOffset || 0"},
                        session_id=cdp_session.session_id,
                    )
                    current_scroll_y = scroll_info.get("result", {}).get("value", 0)
                except Exception:
                    current_scroll_y = 0

                # Find all file inputs in the selector map and pick the closest one to scroll position
                closest_file_input = None
                min_distance = float("inf")

                for idx, element in selector_map.items():
                    if browser_session.is_file_input(element):
                        # Get element's Y position
                        if element.absolute_position:
                            element_y = element.absolute_position.y
                            distance = abs(element_y - current_scroll_y)
                            if distance < min_distance:
                                min_distance = distance
                                closest_file_input = element

                if closest_file_input:
                    file_input_node = closest_file_input
                    logger.info(f"Found file input closest to scroll position (distance: {min_distance}px)")
                    # Highlight the fallback file input element (truly non-blocking)
                    asyncio.create_task(browser_session.highlight_interaction_element(file_input_node))
                else:
                    msg = "No file upload element found on the page"
                    logger.error(msg)
                    raise BrowserError(msg)
                    # TODO: figure out why this fails sometimes + add fallback hail mary, just look for any file input on page

            # Dispatch upload file event with the file input node
            try:
                event = browser_session.event_bus.dispatch(UploadFileEvent(node=file_input_node, file_path=params.path))
                await event
                await event.event_result(raise_if_any=True, raise_if_none=False)
                msg = f"Successfully uploaded file to index {params.index}"
                logger.info(f"📁 {msg}")
                return ActionResult(
                    extracted_content=msg,
                    long_term_memory=f"Uploaded file {params.path} to element {params.index}",
                )
            except Exception as e:
                logger.error(f"Failed to upload file: {e}")
                raise BrowserError(f"Failed to upload file: {e}")

        # Tab Management Actions

        @self.registry.action(
            "Switch to another open tab by tab_id. Pass the full target_id or its 4-character suffix from the browser state tabs list. An ambiguous suffix returns the matching full IDs.",
            param_model=SwitchTabAction,
        )
        async def switch(params: SwitchTabAction, browser_session: BrowserSession):
            # Simple switch tab logic
            budget = FocusTransitionBudget.start()
            try:
                target_id = await asyncio.wait_for(
                    browser_session.get_target_id_from_tab_id(params.tab_id),
                    timeout=max(0.001, budget.remaining()),
                )
                switch_event = SwitchTabEvent(
                    target_id=target_id,
                    focus_deadline_monotonic=budget.deadline,
                )
                switch_event.event_timeout = max(
                    0.001,
                    min(switch_event.event_timeout or budget.remaining(), budget.remaining()),
                )
                event = browser_session.event_bus.dispatch(switch_event)
                new_target_id = await event.event_result(
                    timeout=max(0.001, budget.remaining()),
                    raise_if_any=True,
                    raise_if_none=False,
                )

                if new_target_id:
                    memory = f"Switched to tab #{new_target_id[-4:]}"
                else:
                    memory = f"Switched to tab #{params.tab_id}"

                logger.info(f"🔄  {memory}")
                return ActionResult(extracted_content=memory, long_term_memory=memory)
            except TabError as error:
                error_msg = _tab_error_text("switch", params.tab_id, error)
                logger.warning(error_msg)
                return ActionResult(error=error_msg, success=False)
            except TimeoutError:
                error_msg = f"Switching to tab {params.tab_id} timed out. Check browser status, then retry."
                logger.warning(error_msg)
                return ActionResult(error=error_msg, success=False)
            except FocusTargetError as error:
                logger.warning(str(error))
                return ActionResult(error=str(error), success=False)
            except Exception as error:
                error_msg = f"Failed to switch to tab {params.tab_id}: {type(error).__name__}: {error}"
                logger.warning(error_msg)
                return ActionResult(error=error_msg, success=False)

        @self.registry.action(
            "Close a tab by tab_id. Pass the full target_id or its 4-character suffix from the browser state tabs "
            "list. An ambiguous suffix returns the matching full IDs. If focus repair fails, return an error.",
            param_model=CloseTabAction,
        )
        async def close(params: CloseTabAction, browser_session: BrowserSession):
            # Simple close tab logic
            budget = FocusTransitionBudget.start()
            try:
                target_id = await asyncio.wait_for(
                    browser_session.get_target_id_from_tab_id(params.tab_id),
                    timeout=max(0.001, budget.remaining()),
                )
            except TimeoutError:
                error_msg = f"Resolving tab {params.tab_id} timed out. Check browser status before retrying."
                logger.warning(error_msg)
                return ActionResult(error=error_msg, success=False)
            except TabError as error:
                if error.candidates:
                    error_msg = _tab_error_text("close", params.tab_id, error)
                    logger.warning(error_msg)
                    return ActionResult(error=error_msg, success=False)
                registry = getattr(browser_session, "_tab_registry", None)
                known_closed = registry.known_closed(params.tab_id) if isinstance(registry, TabRegistry) else None
                focus_snapshot = browser_session.focus_snapshot()
                focused_target = (
                    focus_snapshot.target_id
                    or focus_snapshot.previous_target_id
                    or (browser_session.agent_focus.target_id if browser_session.agent_focus else None)
                )
                closed_target_id = known_closed
                if (
                    closed_target_id is None
                    and focused_target is not None
                    and (focused_target == params.tab_id or focused_target.endswith(params.tab_id))
                ):
                    closed_target_id = focused_target
                if closed_target_id is not None:
                    try:
                        closed_event = TabClosedEvent(
                            target_id=closed_target_id,
                            focus_deadline_monotonic=budget.deadline,
                        )
                        closed_event.event_timeout = max(
                            0.001,
                            min(closed_event.event_timeout or budget.remaining(), budget.remaining()),
                        )
                        event = browser_session.event_bus.dispatch(closed_event)
                        await event.event_result(
                            timeout=max(0.001, budget.remaining()),
                            raise_if_any=True,
                            raise_if_none=False,
                        )
                    except TimeoutError:
                        error_msg = (
                            f"Focus repair for already closed tab {params.tab_id} timed out. "
                            "Check browser status, then retry."
                        )
                        logger.warning(error_msg)
                        return ActionResult(error=error_msg, success=False)
                    except FocusTargetError as focus_error:
                        if focus_error.code is FocusTargetCode.OBSERVATION_FAILED:
                            error_msg = (
                                f"Tab {params.tab_id} was already closed, but focus observation failed. {focus_error}"
                            )
                        else:
                            error_msg = str(focus_error)
                        logger.warning(error_msg)
                        return ActionResult(error=error_msg, success=False)
                    except Exception as focus_error:
                        error_msg = (
                            f"Closed tab {params.tab_id} focus repair failed: "
                            f"{type(focus_error).__name__}: {focus_error}"
                        )
                        logger.warning(error_msg)
                        return ActionResult(error=error_msg, success=False)
                    memory = f"Tab #{params.tab_id} was already closed"
                    return ActionResult(extracted_content=memory, long_term_memory=memory)
                error_msg = _tab_error_text("close", params.tab_id, error)
                logger.warning(error_msg)
                return ActionResult(error=error_msg, success=False)
            except Exception as error:
                error_msg = f"Failed to close tab {params.tab_id}: {type(error).__name__}: {error}"
                logger.warning(error_msg)
                return ActionResult(error=error_msg, success=False)

            def _post_close_error(detail: str, *, unknown_detail: str) -> str:
                try:
                    state = next(
                        (tab["state"] for tab in browser_session.tab_snapshot() if tab["target_id"] == target_id),
                        None,
                    )
                except Exception:
                    state = None
                if state == "closed":
                    return f"Tab {params.tab_id} is closed, but {detail}. Check browser status before retrying."
                return unknown_detail

            try:
                close_event = CloseTabEvent(
                    target_id=target_id,
                    focus_deadline_monotonic=budget.deadline,
                )
                close_event.event_timeout = max(
                    0.001,
                    min(close_event.event_timeout or budget.remaining(), budget.remaining()),
                )
                event = browser_session.event_bus.dispatch(close_event)
                await event.event_result(
                    timeout=max(0.001, budget.remaining()),
                    raise_if_any=True,
                    raise_if_none=False,
                )
            except TimeoutError:
                error_msg = _post_close_error(
                    "post-close handling timed out",
                    unknown_detail=(
                        f"Closing tab {params.tab_id} timed out. The tab may be closed. "
                        "Check browser status before retrying."
                    ),
                )
                logger.warning(error_msg)
                return ActionResult(error=error_msg, success=False)
            except FocusTargetError as error:
                if error.code is FocusTargetCode.OBSERVATION_FAILED:
                    error_msg = f"Tab {params.tab_id} is closed, but focus observation failed. {error}"
                    logger.warning(error_msg)
                    return ActionResult(error=error_msg, success=False)
                if error.code is FocusTargetCode.RECOVERY_FAILED:
                    logger.warning(str(error))
                    return ActionResult(error=str(error), success=False)
                error_msg = _post_close_error(
                    f"post-close handling failed: {error}",
                    unknown_detail=f"Failed to close tab {params.tab_id}: {error}",
                )
                logger.warning(error_msg)
                return ActionResult(error=error_msg, success=False)
            except Exception as error:
                error_msg = _post_close_error(
                    f"post-close handling failed: {type(error).__name__}: {error}",
                    unknown_detail=f"Failed to close tab {params.tab_id}: {type(error).__name__}: {error}",
                )
                logger.warning(error_msg)
                return ActionResult(error=error_msg, success=False)

            memory = f"Closed tab #{params.tab_id}"
            logger.info(f"🗑️  {memory}")
            return ActionResult(
                extracted_content=memory,
                long_term_memory=memory,
            )

        # Content Actions

        # TODO: Refactor to use events instead of direct page access
        # This action is temporarily disabled as it needs refactoring to use events

        @self.registry.action(
            """LLM extracts structured data from page markdown. Use when: on right page, know what to extract, haven't called before on same page+query. Can't get interactive elements. Set extract_links=True for URLs. Use start_from_char if truncated. If fails, use find_text instead.""",
        )
        async def extract(
            params: ExtractAction,
            browser_session: BrowserSession,
            page_extraction_llm: BaseChatModel,
            file_system: FileSystem,
        ):
            # Constants
            MAX_CHAR_LIMIT = 30000
            query = params["query"] if isinstance(params, dict) else params.query
            extract_links = params["extract_links"] if isinstance(params, dict) else params.extract_links
            start_from_char = params["start_from_char"] if isinstance(params, dict) else params.start_from_char

            # Extract clean markdown using the unified method
            try:
                from openbrowser.dom.markdown_extractor import extract_clean_markdown

                content, content_stats = await extract_clean_markdown(
                    browser_session=browser_session, extract_links=extract_links
                )
            except Exception as e:
                raise RuntimeError(f"Could not extract clean markdown: {type(e).__name__}")

            # Original content length for processing
            final_filtered_length = content_stats["final_filtered_chars"]

            if start_from_char > 0:
                if start_from_char >= len(content):
                    return ActionResult(
                        error=f"start_from_char ({start_from_char}) exceeds content length {final_filtered_length} characters."
                    )
                content = content[start_from_char:]
                content_stats["started_from_char"] = start_from_char

            # Smart truncation with context preservation
            truncated = False
            if len(content) > MAX_CHAR_LIMIT:
                # Try to truncate at a natural break point (paragraph, sentence)
                truncate_at = MAX_CHAR_LIMIT

                # Look for paragraph break within last 500 chars of limit
                paragraph_break = content.rfind("\n\n", MAX_CHAR_LIMIT - 500, MAX_CHAR_LIMIT)
                if paragraph_break > 0:
                    truncate_at = paragraph_break
                else:
                    # Look for sentence break within last 200 chars of limit
                    sentence_break = content.rfind(".", MAX_CHAR_LIMIT - 200, MAX_CHAR_LIMIT)
                    if sentence_break > 0:
                        truncate_at = sentence_break + 1

                content = content[:truncate_at]
                truncated = True
                next_start = (start_from_char or 0) + truncate_at
                content_stats["truncated_at_char"] = truncate_at
                content_stats["next_start_char"] = next_start

            # Add content statistics to the result
            original_html_length = content_stats["original_html_chars"]
            initial_markdown_length = content_stats["initial_markdown_chars"]
            chars_filtered = content_stats["filtered_chars_removed"]

            stats_summary = f"""Content processed: {original_html_length:,} HTML chars → {initial_markdown_length:,} initial markdown → {final_filtered_length:,} filtered markdown"""
            if start_from_char > 0:
                stats_summary += f" (started from char {start_from_char:,})"
            if truncated:
                stats_summary += f" → {len(content):,} final chars (truncated, use start_from_char={content_stats['next_start_char']} to continue)"
            elif chars_filtered > 0:
                stats_summary += f" (filtered {chars_filtered:,} chars of noise)"

            system_prompt = """
You are an expert at extracting data from the markdown of a webpage.

<input>
You will be given a query and the markdown of a webpage that has been filtered to remove noise and advertising content.
</input>

<instructions>
- You are tasked to extract information from the webpage that is relevant to the query.
- You should ONLY use the information available in the webpage to answer the query. Do not make up information or provide guess from your own knowledge.
- If the information relevant to the query is not available in the page, your response should mention that.
- If the query asks for all items, products, etc., make sure to directly list all of them.
- If the content was truncated and you need more information, note that the user can use start_from_char parameter to continue from where truncation occurred.
</instructions>

<output>
- Your output should present ALL the information relevant to the query in a concise way.
- Do not answer in conversational format - directly output the relevant information or that the information is unavailable.
</output>
""".strip()

            prompt = f"<query>\n{query}\n</query>\n\n<content_stats>\n{stats_summary}\n</content_stats>\n\n<webpage_content>\n{content}\n</webpage_content>"

            try:
                response = await asyncio.wait_for(
                    page_extraction_llm.ainvoke([SystemMessage(content=system_prompt), UserMessage(content=prompt)]),
                    timeout=120.0,
                )

                current_url = await browser_session.get_current_page_url()
                extracted_content = (
                    f"<url>\n{current_url}\n</url>\n"
                    f"<query>\n{query}\n</query>\n"
                    f"<result>\n{response.completion}\n</result>"
                )

                # Simple memory handling
                MAX_MEMORY_LENGTH = 1000
                if len(extracted_content) < MAX_MEMORY_LENGTH:
                    memory = extracted_content
                    include_extracted_content_only_once = False
                else:
                    file_name = await file_system.save_extracted_content(extracted_content)
                    memory = f"Query: {query}\nContent in {file_name} and once in <read_state>."
                    include_extracted_content_only_once = True

                logger.info(f"📄 {memory}")
                return ActionResult(
                    extracted_content=extracted_content,
                    include_extracted_content_only_once=include_extracted_content_only_once,
                    long_term_memory=memory,
                )
            except Exception as e:
                logger.debug(f"Error extracting content: {e}")
                raise RuntimeError(str(e))

        @self.registry.action(
            """Scroll by pages (down=True/False, pages=0.5-10.0, default 1.0). Use index for scroll containers (dropdowns/custom UI). High pages (10) reaches bottom. Multi-page scrolls sequentially. Viewport-based height, fallback 1000px/page.""",
            param_model=ScrollAction,
        )
        async def scroll(params: ScrollAction, browser_session: BrowserSession):
            try:
                # Look up the node from the selector map if index is provided
                # Special case: index 0 means scroll the whole page (root/body element)
                node = None
                if params.index is not None and params.index != 0:
                    selector_map = await browser_session.get_selector_map()
                    try:
                        index = require_element_index(params.index, selector_map=selector_map, action="scroll")
                    except ActionReadinessError as readiness_error:
                        return ActionResult(error=str(readiness_error))
                    node = selector_map[index]

                direction = "down" if params.down else "up"
                target = f"element {params.index}" if params.index is not None and params.index != 0 else ""

                # Get actual viewport height for more accurate scrolling
                try:
                    cdp_session = await browser_session.get_or_create_cdp_session()
                    metrics = await cdp_session.cdp_client.send.Page.getLayoutMetrics(session_id=cdp_session.session_id)

                    # Use cssVisualViewport for the most accurate representation
                    css_viewport = metrics.get("cssVisualViewport", {})
                    css_layout_viewport = metrics.get("cssLayoutViewport", {})

                    # Get viewport height, prioritizing cssVisualViewport
                    viewport_height = int(
                        css_viewport.get("clientHeight") or css_layout_viewport.get("clientHeight", 1000)
                    )

                    logger.debug(f"Detected viewport height: {viewport_height}px")
                except Exception as e:
                    viewport_height = 1000  # Fallback to 1000px
                    logger.debug(f"Failed to get viewport height, using fallback 1000px: {e}")

                # For multiple pages (>=1.0), scroll one page at a time to ensure each scroll completes
                if params.pages >= 1.0:
                    import asyncio

                    num_full_pages = int(params.pages)
                    remaining_fraction = params.pages - num_full_pages

                    completed_scrolls = 0

                    # Scroll one page at a time
                    for i in range(num_full_pages):
                        try:
                            pixels = viewport_height  # Use actual viewport height
                            if not params.down:
                                pixels = -pixels

                            event = browser_session.event_bus.dispatch(
                                ScrollEvent(direction=direction, amount=abs(pixels), node=node)
                            )
                            await event
                            await event.event_result(raise_if_any=True, raise_if_none=False)
                            completed_scrolls += 1

                            # Small delay to ensure scroll completes before next one
                            await asyncio.sleep(0.3)

                        except Exception as e:
                            logger.warning(f"Scroll {i + 1}/{num_full_pages} failed: {e}")
                            # Continue with remaining scrolls even if one fails

                    # Handle fractional page if present
                    if remaining_fraction > 0:
                        try:
                            pixels = int(remaining_fraction * viewport_height)
                            if not params.down:
                                pixels = -pixels

                            event = browser_session.event_bus.dispatch(
                                ScrollEvent(direction=direction, amount=abs(pixels), node=node)
                            )
                            await event
                            await event.event_result(raise_if_any=True, raise_if_none=False)
                            completed_scrolls += remaining_fraction

                        except Exception as e:
                            logger.warning(f"Fractional scroll failed: {e}")

                    if params.pages == 1.0:
                        long_term_memory = f"Scrolled {direction} {target} {viewport_height}px".replace("  ", " ")
                    else:
                        long_term_memory = f"Scrolled {direction} {target} {completed_scrolls:.1f} pages".replace(
                            "  ", " "
                        )
                else:
                    # For fractional pages <1.0, do single scroll
                    pixels = int(params.pages * viewport_height)
                    event = browser_session.event_bus.dispatch(
                        ScrollEvent(direction="down" if params.down else "up", amount=pixels, node=node)
                    )
                    await event
                    await event.event_result(raise_if_any=True, raise_if_none=False)
                    long_term_memory = f"Scrolled {direction} {target} {params.pages} pages".replace("  ", " ")

                msg = f"🔍 {long_term_memory}"
                logger.info(msg)
                return ActionResult(extracted_content=msg, long_term_memory=long_term_memory)
            except Exception as e:
                logger.error(f"Failed to dispatch ScrollEvent: {type(e).__name__}: {e}")
                error_msg = "Failed to execute scroll action."
                return ActionResult(error=error_msg)

        @self.registry.action(
            "Click CSS viewport coordinates. Use only when the target has no [i_N] index, such as canvas, PDF, embedded, or native-rendered content. Prefer click(index=) whenever an index exists.",
            param_model=ClickXYAction,
        )
        async def click_xy(params: ClickXYAction, browser_session: BrowserSession):
            from openbrowser.actor.mouse import Mouse

            try:
                cdp_session = await browser_session.get_or_create_cdp_session()
                mouse = Mouse(browser_session, session_id=cdp_session.session_id, target_id=cdp_session.target_id)
                await mouse.click(params.x, params.y, button=params.button, click_count=params.click_count)
                memory = f"Clicked at ({params.x:g}, {params.y:g}) button={params.button} count={params.click_count}"
                logger.info(memory)
                return ActionResult(extracted_content=memory, long_term_memory=memory)
            except Exception as e:
                error_msg = f"Failed click_xy at ({params.x:g}, {params.y:g}): {type(e).__name__}: {e}"
                logger.error(error_msg)
                return ActionResult(error=error_msg)

        @self.registry.action(
            "Wheel-scroll at CSS viewport coordinates. Use only for no-index scroll surfaces such as canvas, PDFs, maps, or embeds. Positive delta_y scrolls down and positive delta_x scrolls right.",
            param_model=ScrollXYAction,
        )
        async def scroll_xy(params: ScrollXYAction, browser_session: BrowserSession):
            from openbrowser.actor.mouse import Mouse

            try:
                cdp_session = await browser_session.get_or_create_cdp_session()
                mouse = Mouse(browser_session, session_id=cdp_session.session_id, target_id=cdp_session.target_id)
                await mouse.scroll(x=params.x, y=params.y, delta_x=params.delta_x, delta_y=params.delta_y)
                memory = f"Wheel at ({params.x:g}, {params.y:g}) dx={params.delta_x} dy={params.delta_y}"
                logger.info(memory)
                return ActionResult(extracted_content=memory, long_term_memory=memory)
            except Exception as e:
                error_msg = f"Failed scroll_xy at ({params.x:g}, {params.y:g}): {type(e).__name__}: {e}"
                logger.error(error_msg)
                return ActionResult(error=error_msg)

        @self.registry.action(
            "Move the pointer to CSS viewport coordinates. Use only for no-index targets to reveal hover UI such as canvas tooltips, embedded menus, or native-rendered widgets.",
            param_model=HoverXYAction,
        )
        async def hover_xy(params: HoverXYAction, browser_session: BrowserSession):
            from openbrowser.actor.mouse import Mouse

            try:
                cdp_session = await browser_session.get_or_create_cdp_session()
                mouse = Mouse(browser_session, session_id=cdp_session.session_id, target_id=cdp_session.target_id)
                await mouse.move(params.x, params.y)
                memory = f"Hovered at ({params.x:g}, {params.y:g})"
                logger.info(memory)
                return ActionResult(extracted_content=memory, long_term_memory=memory)
            except Exception as e:
                error_msg = f"Failed hover_xy at ({params.x:g}, {params.y:g}): {type(e).__name__}: {e}"
                logger.error(error_msg)
                return ActionResult(error=error_msg)

        @self.registry.action(
            "",
            param_model=SendKeysAction,
        )
        async def send_keys(params: SendKeysAction, browser_session: BrowserSession):
            # Dispatch send keys event
            try:
                event = browser_session.event_bus.dispatch(SendKeysEvent(keys=params.keys))
                await event
                await event.event_result(raise_if_any=True, raise_if_none=False)
                memory = f"Sent keys: {params.keys}"
                msg = f"⌨️  {memory}"
                logger.info(msg)
                return ActionResult(extracted_content=memory, long_term_memory=memory)
            except Exception as e:
                logger.error(f"Failed to dispatch SendKeysEvent: {type(e).__name__}: {e}")
                error_msg = f"Failed to send keys: {str(e)}"
                return ActionResult(error=error_msg)

        @self.registry.action("Scroll to text.")
        async def find_text(text: str, browser_session: BrowserSession):  # type: ignore
            # Dispatch scroll to text event
            event = browser_session.event_bus.dispatch(ScrollToTextEvent(text=text))

            try:
                # The handler returns None on success or raises an exception if text not found
                await event.event_result(raise_if_any=True, raise_if_none=False)
                memory = f"Scrolled to text: {text}"
                msg = f"🔍  {memory}"
                logger.info(msg)
                return ActionResult(extracted_content=memory, long_term_memory=memory)
            except Exception as e:
                # Text not found
                msg = f"Text '{text}' not found or not visible on page"
                logger.info(msg)
                return ActionResult(
                    extracted_content=msg,
                    long_term_memory=f"Tried scrolling to text '{text}' but it was not found",
                )

        @self.registry.action(
            "Get a screenshot of the current viewport. Use when: visual inspection needed, layout unclear, element positions uncertain, debugging UI issues, or verifying page state. Screenshot is included in the next browser_state No parameters are needed.",
            param_model=NoParamsAction,
        )
        async def screenshot(_: NoParamsAction):
            """Request that a screenshot be included in the next observation"""
            memory = "Requested screenshot for next observation"
            msg = f"📸 {memory}"
            logger.info(msg)

            # Return flag in metadata to signal that screenshot should be included
            return ActionResult(
                extracted_content=memory,
                metadata={"include_screenshot": True},
            )

        # Dropdown Actions

        @self.registry.action(
            "",
            param_model=GetDropdownOptionsAction,
        )
        async def dropdown_options(params: GetDropdownOptionsAction, browser_session: BrowserSession):
            """Get all options from a native dropdown or ARIA menu"""
            # Require an index that exists in the current browser state.
            selector_map = await browser_session.get_selector_map()
            try:
                index = require_element_index(params.index, selector_map=selector_map, action="dropdown_options")
            except ActionReadinessError as readiness_error:
                logger.warning(f"⚠️ {readiness_error}")
                return ActionResult(error=str(readiness_error))
            node = selector_map[index]

            # Dispatch GetDropdownOptionsEvent to the event handler

            event = browser_session.event_bus.dispatch(GetDropdownOptionsEvent(node=node))
            dropdown_data = await event.event_result(timeout=3.0, raise_if_none=True, raise_if_any=True)

            if not dropdown_data:
                raise ValueError("Failed to get dropdown options - no data returned")

            # Use structured memory from the handler
            return ActionResult(
                extracted_content=dropdown_data["short_term_memory"],
                long_term_memory=dropdown_data["long_term_memory"],
                include_extracted_content_only_once=True,
            )

        @self.registry.action(
            "Set the option of a <select> element.",
            param_model=SelectDropdownOptionAction,
        )
        async def select_dropdown(params: SelectDropdownOptionAction, browser_session: BrowserSession):
            """Select dropdown option by the text of the option you want to select"""
            # Require an index that exists in the current browser state.
            selector_map = await browser_session.get_selector_map()
            try:
                index = require_element_index(params.index, selector_map=selector_map, action="select_dropdown")
            except ActionReadinessError as readiness_error:
                logger.warning(f"⚠️ {readiness_error}")
                return ActionResult(error=str(readiness_error))
            node = selector_map[index]

            # Dispatch SelectDropdownOptionEvent to the event handler
            from openbrowser.browser.events import SelectDropdownOptionEvent

            event = browser_session.event_bus.dispatch(SelectDropdownOptionEvent(node=node, text=params.text))
            selection_data = await event.event_result()

            if not selection_data:
                raise ValueError("Failed to select dropdown option - no data returned")

            # Check if the selection was successful
            if selection_data.get("success") == "true":
                # Extract the message from the returned data
                msg = selection_data.get("message", f"Selected option: {params.text}")
                return ActionResult(
                    extracted_content=msg,
                    include_in_memory=True,
                    long_term_memory=f"Selected dropdown option '{params.text}' at index {params.index}",
                )
            else:
                # Handle structured error response
                # TODO: raise BrowserError instead of returning ActionResult
                if "short_term_memory" in selection_data and "long_term_memory" in selection_data:
                    return ActionResult(
                        extracted_content=selection_data["short_term_memory"],
                        long_term_memory=selection_data["long_term_memory"],
                        include_extracted_content_only_once=True,
                    )
                else:
                    # Fallback to regular error
                    error_msg = selection_data.get("error", f"Failed to select option: {params.text}")
                    return ActionResult(error=error_msg)

        # File System Actions

        @self.registry.action(
            "Write content to a file in the local file system. Use this to create new files or overwrite entire file contents. For targeted edits within existing files, use replace_file instead. Supports alphanumeric filename and file extension formats: .txt, .md, .json, .jsonl, .csv, .pdf. For PDF files, write content in markdown format and it will be automatically converted to a properly formatted PDF document."
        )
        async def write_file(
            file_name: str,
            content: str,
            file_system: FileSystem,
            append: bool = False,
            trailing_newline: bool = True,
            leading_newline: bool = False,
        ):
            if trailing_newline:
                content += "\n"
            if leading_newline:
                content = "\n" + content
            if append:
                result = await file_system.append_file(file_name, content)
            else:
                result = await file_system.write_file(file_name, content)
            logger.info(f"💾 {result}")
            return ActionResult(extracted_content=result, long_term_memory=result)

        @self.registry.action(
            "Replace specific text within a file by searching for old_str and replacing with new_str. Use this for targeted edits like updating todo checkboxes or modifying specific lines without rewriting the entire file."
        )
        async def replace_file(file_name: str, old_str: str, new_str: str, file_system: FileSystem):
            result = await file_system.replace_file_str(file_name, old_str, new_str)
            logger.info(f"💾 {result}")
            return ActionResult(extracted_content=result, long_term_memory=result)

        @self.registry.action(
            "Read the complete content of a file. Use this to view file contents before editing or to retrieve data from files."
        )
        async def read_file(file_name: str, available_file_paths: list[str], file_system: FileSystem):
            if available_file_paths and file_name in available_file_paths:
                result = await file_system.read_file(file_name, external_file=True)
            else:
                result = await file_system.read_file(file_name)

            MAX_MEMORY_SIZE = 1000
            if len(result) > MAX_MEMORY_SIZE:
                lines = result.splitlines()
                display = ""
                lines_count = 0
                for line in lines:
                    if len(display) + len(line) < MAX_MEMORY_SIZE:
                        display += line + "\n"
                        lines_count += 1
                    else:
                        break
                remaining_lines = len(lines) - lines_count
                memory = f"{display}{remaining_lines} more lines..." if remaining_lines > 0 else display
            else:
                memory = result
            logger.info(f"💾 {memory}")
            return ActionResult(
                extracted_content=result,
                long_term_memory=memory,
                include_extracted_content_only_once=True,
            )

        @self.registry.action(
            """Execute browser JavaScript. Best practice: wrap in IIFE (function(){...})() with try-catch for safety. Use ONLY browser APIs (document, window, DOM). NO Node.js APIs (fs, require, process). Example: (function(){try{const el=document.querySelector('#id');return el?el.value:'not found'}catch(e){return 'Error: '+e.message}})() Avoid comments. Use for hover, drag, zoom, custom selectors, extract/filter links, shadow DOM, or analysing page structure. Limit output size.""",
        )
        async def evaluate(code: str, browser_session: BrowserSession):
            # Execute JavaScript with proper error handling and promise support

            cdp_session = await browser_session.get_or_create_cdp_session()

            try:
                # Validate and potentially fix JavaScript code before execution
                validated_code = self._validate_and_fix_javascript(code)

                # Always use awaitPromise=True - it's ignored for non-promises
                result = await cdp_session.cdp_client.send.Runtime.evaluate(
                    params={"expression": validated_code, "returnByValue": True, "awaitPromise": True},
                    session_id=cdp_session.session_id,
                )

                # Check for JavaScript execution errors
                if result.get("exceptionDetails"):
                    exception = result["exceptionDetails"]
                    error_msg = f"JavaScript execution error: {exception.get('text', 'Unknown error')}"

                    # Enhanced error message with debugging info
                    enhanced_msg = f"""JavaScript Execution Failed:
{error_msg}

Validated Code (after quote fixing):
{validated_code[:500]}{"..." if len(validated_code) > 500 else ""}
"""

                    logger.debug(enhanced_msg)
                    return ActionResult(error=enhanced_msg)

                # Get the result data
                result_data = result.get("result", {})

                # Check for wasThrown flag (backup error detection)
                if result_data.get("wasThrown"):
                    msg = f"JavaScript code: {code} execution failed (wasThrown=true)"
                    logger.debug(msg)
                    return ActionResult(error=msg)

                # Get the actual value
                value = result_data.get("value")

                # Handle different value types
                if value is None:
                    # Could be legitimate null/undefined result
                    result_text = str(value) if "value" in result_data else "undefined"
                elif isinstance(value, (dict, list)):
                    # Complex objects - should be serialized by returnByValue
                    try:
                        result_text = json.dumps(value, ensure_ascii=False)
                    except (TypeError, ValueError):
                        # Fallback for non-serializable objects
                        result_text = str(value)
                else:
                    # Primitive values (string, number, boolean)
                    result_text = str(value)

                import re

                image_pattern = r"(data:image/[^;]+;base64,[A-Za-z0-9+/=]+)"
                found_images = re.findall(image_pattern, result_text)

                metadata = None
                if found_images:
                    # Store images in metadata so they can be added as ContentPartImageParam
                    metadata = {"images": found_images}

                    # Replace image data in result text with shorter placeholder
                    modified_text = result_text
                    for i, img_data in enumerate(found_images, 1):
                        placeholder = "[Image]"
                        modified_text = modified_text.replace(img_data, placeholder)
                    result_text = modified_text

                # Apply length limit with better truncation (after image extraction)
                if len(result_text) > 20000:
                    result_text = result_text[:19950] + "\n... [Truncated after 20000 characters]"

                # Don't log the code - it's already visible in the user's cell
                logger.debug(f"JavaScript executed successfully, result length: {len(result_text)}")

                # Return only the result, not the code (code is already in user's cell)
                return ActionResult(extracted_content=result_text, metadata=metadata)

            except Exception as e:
                # CDP communication or other system errors
                error_msg = f"Failed to execute JavaScript: {type(e).__name__}: {e}"
                logger.debug(f"JavaScript code that failed: {code[:200]}...")
                return ActionResult(error=error_msg)

    def _validate_and_fix_javascript(self, code: str) -> str:
        """Validate and fix common JavaScript issues before execution"""

        import re

        # Pattern 1: Fix double-escaped quotes (\\\" → \")
        fixed_code = re.sub(r'\\"', '"', code)

        # Pattern 2: Fix over-escaped regex patterns (\\\\d → \\d)
        # Common issue: regex gets double-escaped during parsing
        fixed_code = re.sub(r"\\\\([dDsSwWbBnrtfv])", r"\\\1", fixed_code)
        fixed_code = re.sub(r"\\\\([.*+?^${}()|[\]])", r"\\\1", fixed_code)

        # Pattern 3: Fix XPath expressions with mixed quotes
        xpath_pattern = r'document\.evaluate\s*\(\s*"([^"]*\'[^"]*)"'

        def fix_xpath_quotes(match):
            xpath_with_quotes = match.group(1)
            return f"document.evaluate(`{xpath_with_quotes}`,"

        fixed_code = re.sub(xpath_pattern, fix_xpath_quotes, fixed_code)

        # Pattern 4: Fix querySelector/querySelectorAll with mixed quotes
        selector_pattern = r'(querySelector(?:All)?)\s*\(\s*"([^"]*\'[^"]*)"'

        def fix_selector_quotes(match):
            method_name = match.group(1)
            selector_with_quotes = match.group(2)
            return f"{method_name}(`{selector_with_quotes}`)"

        fixed_code = re.sub(selector_pattern, fix_selector_quotes, fixed_code)

        # Pattern 5: Fix closest() calls with mixed quotes
        closest_pattern = r'\.closest\s*\(\s*"([^"]*\'[^"]*)"'

        def fix_closest_quotes(match):
            selector_with_quotes = match.group(1)
            return f".closest(`{selector_with_quotes}`)"

        fixed_code = re.sub(closest_pattern, fix_closest_quotes, fixed_code)

        # Pattern 6: Fix .matches() calls with mixed quotes (similar to closest)
        matches_pattern = r'\.matches\s*\(\s*"([^"]*\'[^"]*)"'

        def fix_matches_quotes(match):
            selector_with_quotes = match.group(1)
            return f".matches(`{selector_with_quotes}`)"

        fixed_code = re.sub(matches_pattern, fix_matches_quotes, fixed_code)

        # Note: Removed getAttribute fix - attribute names rarely have mixed quotes
        # getAttribute typically uses simple names like "data-value", not complex selectors

        # Log changes made
        changes_made = []
        if r"\"" in code and r"\"" not in fixed_code:
            changes_made.append("fixed escaped quotes")
        if "`" in fixed_code and "`" not in code:
            changes_made.append("converted mixed quotes to template literals")

        if changes_made:
            logger.debug(f"JavaScript fixes applied: {', '.join(changes_made)}")

        return fixed_code

    def _register_done_action(self, output_model: type[T] | None, display_files_in_done_text: bool = True):
        if output_model is not None:
            self.display_files_in_done_text = display_files_in_done_text

            @self.registry.action(
                "Complete task with structured output.",
                param_model=StructuredOutputAction[output_model],
            )
            async def done(params: StructuredOutputAction):
                # Exclude success from the output JSON since it's an internal parameter
                output_dict = params.data.model_dump()

                # Enums are not serializable, convert to string
                for key, value in output_dict.items():
                    if isinstance(value, enum.Enum):
                        output_dict[key] = value.value

                return ActionResult(
                    is_done=True,
                    success=params.success,
                    extracted_content=json.dumps(output_dict, ensure_ascii=False),
                    long_term_memory=f"Task completed. Success Status: {params.success}",
                )

        else:

            @self.registry.action(
                "Complete task.",
                param_model=DoneAction,
            )
            async def done(params: DoneAction, file_system: FileSystem):
                user_message = params.text

                len_text = len(params.text)
                len_max_memory = 100
                memory = f"Task completed: {params.success} - {params.text[:len_max_memory]}"
                if len_text > len_max_memory:
                    memory += f" - {len_text - len_max_memory} more characters"

                attachments = []
                if params.files_to_display:
                    if self.display_files_in_done_text:
                        file_msg = ""
                        for file_name in params.files_to_display:
                            file_content = file_system.display_file(file_name)
                            if file_content:
                                file_msg += f"\n\n{file_name}:\n{file_content}"
                                attachments.append(file_name)
                        if file_msg:
                            user_message += "\n\nAttachments:"
                            user_message += file_msg
                        else:
                            logger.warning("Agent wanted to display files but none were found")
                    else:
                        for file_name in params.files_to_display:
                            file_content = file_system.display_file(file_name)
                            if file_content:
                                attachments.append(file_name)

                attachments = [str(file_system.get_dir() / file_name) for file_name in attachments]

                return ActionResult(
                    is_done=True,
                    success=params.success,
                    extracted_content=user_message,
                    long_term_memory=memory,
                    attachments=attachments,
                )

    def use_structured_output_action(self, output_model: type[T]):
        self._register_done_action(output_model)

    # Register ---------------------------------------------------------------

    def action(self, description: str, **kwargs):
        """Decorator for registering custom actions

        @param description: Describe the LLM what the function does (better description == better function calling)
        """
        return self.registry.action(description, **kwargs)

    def availability_snapshot(self, page_url: str | None = None) -> ToolAvailabilitySnapshot:
        """Return the explicit action availability state for one page."""
        return self.registry.availability_snapshot(page_url)

    # Act --------------------------------------------------------------------
    @observe_debug(ignore_input=True, ignore_output=True, name="act")
    @time_execution_sync("--act")
    async def act(
        self,
        action: ActionModel,
        browser_session: BrowserSession,
        #
        page_extraction_llm: BaseChatModel | None = None,
        sensitive_data: dict[str, str | dict[str, str]] | None = None,
        available_file_paths: list[str] | None = None,
        file_system: FileSystem | None = None,
        page_url: str | None = None,
    ) -> ActionResult:
        """Execute an action"""

        for action_name, params in action.model_dump(exclude_unset=True).items():
            if params is not None:
                # Use Laminar span if available, otherwise use no-op context manager
                if Laminar is not None:
                    span_context = Laminar.start_as_current_span(
                        name=action_name,
                        input={
                            "action": action_name,
                            "params": params,
                        },
                        span_type="TOOL",
                    )
                else:
                    # No-op context manager when lmnr is not available
                    from contextlib import nullcontext

                    span_context = nullcontext()

                with span_context:
                    # Any action may change the document. Mark the published DOM view
                    # provisional before it runs, so the next index read revalidates.
                    mark_provisional = getattr(browser_session, "mark_dom_cache_provisional", None)
                    if callable(mark_provisional):
                        mark_provisional(reason=action_name)
                    try:
                        result = await self.registry.execute_action(
                            action_name=action_name,
                            params=params,
                            browser_session=browser_session,
                            page_extraction_llm=page_extraction_llm,
                            file_system=file_system,
                            sensitive_data=sensitive_data,
                            available_file_paths=available_file_paths,
                            page_url=page_url,
                        )
                    except ActionAvailabilityError as e:
                        logger.warning(f"Action {action_name} is unavailable: {e}")
                        result = ActionResult(error=str(e), error_code=e.code)
                    except BrowserError as e:
                        logger.error(f"❌ Action {action_name} failed with BrowserError: {str(e)}")
                        result = handle_browser_error(e)
                    except TimeoutError as e:
                        logger.error(f"❌ Action {action_name} failed with TimeoutError: {str(e)}")
                        result = ActionResult(error=f"{action_name} was not executed due to timeout.")
                    except Exception as e:
                        # Log the original exception with traceback for observability
                        logger.error(f"Action '{action_name}' failed with error: {str(e)}")
                        result = ActionResult(error=str(e))

                    if Laminar is not None:
                        Laminar.set_span_output(result)

                if isinstance(result, str):
                    return ActionResult(extracted_content=result)
                elif isinstance(result, ActionResult):
                    return result
                elif result is None:
                    return ActionResult()
                else:
                    raise ValueError(f"Invalid action result type: {type(result)} of {result}")
        return ActionResult()

    def __getattr__(self, name: str):
        """
        Enable direct action calls like tools.navigate(url=..., browser_session=...).
        This provides a simpler API for tests and direct usage while maintaining backward compatibility.
        """
        name = self.registry.resolve_action_name(name)
        if name in self.registry.exclude_actions:

            async def excluded_action(**_kwargs):
                raise ActionAvailabilityError(
                    ActionAvailabilityCode.ACTION_EXCLUDED,
                    action=name,
                )

            return excluded_action

        # Check if this is a registered action
        if name in self.registry.registry.actions:
            from typing import Union

            from pydantic import create_model

            action = self.registry.registry.actions[name]

            # Create a wrapper that calls act() to ensure consistent error handling and result normalization
            async def action_wrapper(**kwargs):
                # Extract browser_session (required positional argument for act())
                browser_session = cast(BrowserSession, kwargs.get("browser_session"))

                # Separate action params from special params (injected dependencies)
                special_param_names = {
                    "browser_session",
                    "page_extraction_llm",
                    "file_system",
                    "available_file_paths",
                    "sensitive_data",
                    "page_url",
                }

                # Extract action params (params for the action itself)
                action_params = {k: v for k, v in kwargs.items() if k not in special_param_names}

                # Extract special params (injected dependencies) - exclude browser_session as it's positional
                special_kwargs = {
                    k: v
                    for k, v in kwargs.items()
                    if k in special_param_names and k not in {"browser_session", "page_url"}
                }

                page_url = await self.registry.resolve_availability_page_url(
                    name,
                    browser_session,
                    kwargs.get("page_url"),
                )
                self.registry.check_action_available(name, page_url=page_url)

                # Create the param instance
                params_instance = action.param_model(**action_params)

                # Dynamically create an ActionModel with this action
                # Use Union for type compatibility with create_model
                DynamicActionModel = create_model(
                    "DynamicActionModel",
                    __base__=ActionModel,
                    **{name: (Union[action.param_model, None], None)},  # type: ignore
                )

                # Create the action model instance
                action_model = DynamicActionModel(**{name: params_instance})

                # Call act() which has all the error handling, result normalization, and observability
                # browser_session is passed as positional argument (required by act())
                return await self.act(
                    action=action_model,
                    browser_session=browser_session,
                    page_url=page_url,
                    **special_kwargs,
                )  # type: ignore

            return action_wrapper

        # If not an action, raise AttributeError for normal Python behavior
        raise AttributeError(f"'{type(self).__name__}' object has no attribute '{name}'")


# Alias for backwards compatibility
Controller = Tools


class CodeAgentTools(Tools[Context]):
    """Specialized Tools for CodeAgent agent optimized for Python-based browser automation.

    Includes:
    - All browser interaction tools (click, input, scroll, navigate, etc.)
    - JavaScript evaluation
    - Tab management (switch, close)
    - Navigation actions (go_back)
    - Upload file support
    - Dropdown interactions

    Excludes (optimized for code-use mode):
    - extract: Use Python + evaluate() instead
    - find_text: Use Python string operations
    - screenshot: Not needed in code-use mode
    - search: Use navigate() directly
    - File system actions (write_file, read_file, replace_file): Use Python file operations instead
    """

    def __init__(
        self,
        exclude_actions: list[str] | None = None,
        output_model: type[T] | None = None,
        display_files_in_done_text: bool = True,
    ):
        # Default exclusions for CodeAgent agent
        if exclude_actions is None:
            exclude_actions = [
                # 'scroll',  # Keep for code-use
                "extract",  # Exclude - use Python + evaluate()
                "find_text",  # Exclude - use Python string ops
                # 'select_dropdown',  # Keep for code-use
                # 'dropdown_options',  # Keep for code-use
                "screenshot",  # Exclude - not needed
                "browser_web_search",  # Exclude - use navigate() directly
                # 'click',  # Keep for code-use
                # 'input',  # Keep for code-use
                # 'switch',  # Keep for code-use
                # 'send_keys',  # Keep for code-use
                # 'close',  # Keep for code-use
                # 'go_back',  # Keep for code-use
                # 'upload_file',  # Keep for code-use
                # Exclude file system actions - CodeAgent should use Python file operations
                "write_file",
                "read_file",
                "replace_file",
            ]

        super().__init__(
            exclude_actions=exclude_actions,
            output_model=output_model,
            display_files_in_done_text=display_files_in_done_text,
        )

        # Override done action for CodeAgent with enhanced file handling
        self._register_code_use_done_action(output_model, display_files_in_done_text)

    def _register_code_use_done_action(self, output_model: type[T] | None, display_files_in_done_text: bool = True):
        """Register enhanced done action for CodeAgent that can read files from disk."""
        if output_model is not None:
            # Structured output done - use parent's implementation
            return

        # Override the done action with enhanced version
        @self.registry.action(
            "Complete task.",
            param_model=DoneAction,
        )
        async def done(params: DoneAction, file_system: FileSystem | None = None):
            user_message = params.text

            len_text = len(params.text)
            len_max_memory = 100
            memory = f"Task completed: {params.success} - {params.text[:len_max_memory]}"
            if len_text > len_max_memory:
                memory += f" - {len_text - len_max_memory} more characters"

            attachments = []
            if params.files_to_display:
                # Get the FileSystem data directory for checking file existence
                fs_dir = file_system.get_dir() if file_system else None
                logger.warning(f"[DEBUG] Looking for files to display: {params.files_to_display}")
                logger.warning(f"[DEBUG] FileSystem directory: {fs_dir}")
                logger.warning(f"[DEBUG] Current working directory: {os.getcwd()}")

                if self.display_files_in_done_text:
                    file_msg = ""
                    for file_name in params.files_to_display:
                        file_content = file_system.display_file(file_name)
                        if file_content:
                            file_msg += f"\n\n{file_name}:\n{file_content}"
                            attachments.append(file_name)
                            logger.info(f"Found file in FileSystem: {file_name}")
                        else:
                            # File not in FileSystem - try to read from disk
                            # Check multiple locations where the file might be
                            file_found = False
                            paths_to_try = [
                                file_name,  # As provided (might be absolute or relative to cwd)
                            ]
                            # Also check in FileSystem data directory
                            if fs_dir:
                                paths_to_try.append(str(fs_dir / file_name))
                            # Check current working directory explicitly
                            paths_to_try.append(os.path.join(os.getcwd(), file_name))

                            logger.warning(f"[DEBUG] File not in FileSystem, checking paths: {paths_to_try}")

                            for path in paths_to_try:
                                exists = os.path.exists(path)
                                is_file = os.path.isfile(path) if exists else False
                                logger.warning(f"[DEBUG] Checking path: {path} - exists: {exists}, isfile: {is_file}")
                                if exists and is_file:
                                    try:
                                        with open(path, "r", encoding="utf-8") as f:
                                            content = f.read()
                                        file_msg += f"\n\n{file_name}:\n{content}"
                                        attachments.append(path)  # Use the actual path found
                                        file_found = True
                                        logger.info(f"Successfully read file from: {path}")
                                        break
                                    except Exception as e:
                                        logger.warning(f"Failed to read file {path}: {e}")

                            if not file_found:
                                logger.warning(f"File not found in any location: {file_name}")

                    if file_msg:
                        user_message += "\n\nAttachments:"
                        user_message += file_msg
                    else:
                        logger.warning("Agent wanted to display files but none were found")
                else:
                    for file_name in params.files_to_display:
                        file_content = file_system.display_file(file_name)
                        if file_content:
                            attachments.append(file_name)
                        else:
                            # Check multiple locations
                            paths_to_try = [
                                file_name,
                            ]
                            if fs_dir:
                                paths_to_try.append(str(fs_dir / file_name))
                            paths_to_try.append(os.path.join(os.getcwd(), file_name))

                            for path in paths_to_try:
                                if os.path.exists(path) and os.path.isfile(path):
                                    attachments.append(path)
                                    break

            # Convert relative paths to absolute paths - handle both FileSystem-managed and regular files
            resolved_attachments = []
            for file_name in attachments:
                if os.path.isabs(file_name):
                    # Already absolute
                    resolved_attachments.append(file_name)
                elif file_system.get_file(file_name):
                    # Managed by FileSystem
                    resolved_attachments.append(str(file_system.get_dir() / file_name))
                elif os.path.exists(file_name):
                    # Regular file in current directory
                    resolved_attachments.append(os.path.abspath(file_name))
                else:
                    # File doesn't exist, but include the path anyway for error visibility
                    resolved_attachments.append(str(file_system.get_dir() / file_name))
            attachments = resolved_attachments

            return ActionResult(
                is_done=True,
                success=params.success,
                extracted_content=user_message,
                long_term_memory=memory,
                attachments=attachments,
            )

        # Override upload_file for code agent with relaxed path validation
        @self.registry.action(
            "Upload a file to a file input element. For code-use mode, any file accessible from the current directory can be uploaded.",
            param_model=UploadFileAction,
        )
        async def upload_file(
            params: UploadFileAction,
            browser_session: BrowserSession,
            available_file_paths: list[str],
            file_system: FileSystem | None = None,
        ):
            # Path validation logic for code-use mode:
            # 1. If available_file_paths provided (security mode), enforce it as a whitelist
            # 2. If no whitelist, for local browsers just check file exists
            # 3. For remote browsers, allow any path (assume it exists remotely)

            # If whitelist provided, validate path is in it
            if available_file_paths:
                if params.path not in available_file_paths:
                    # Also check if it's a recently downloaded file
                    downloaded_files = browser_session.downloaded_files
                    if params.path not in downloaded_files:
                        # Finally, check if it's a file in the FileSystem service (if provided)
                        if file_system is not None and file_system.get_dir():
                            # Check if the file is actually managed by the FileSystem service
                            # The path should be just the filename for FileSystem files
                            file_obj = file_system.get_file(params.path)
                            if file_obj:
                                # File is managed by FileSystem, construct the full path
                                file_system_path = str(file_system.get_dir() / params.path)
                                params = UploadFileAction(index=params.index, path=file_system_path)
                            else:
                                # If browser is remote, allow passing a remote-accessible absolute path
                                if not browser_session.is_local:
                                    pass
                                elif os.path.isabs(params.path) and os.path.exists(params.path):
                                    pass
                                else:
                                    msg = f'File path {params.path} is not available. To fix: add this file path to the available_file_paths parameter when creating the Agent. Example: Agent(task="...", llm=llm, browser=browser, available_file_paths=["{params.path}"])'
                                    logger.error(msg)
                                    return ActionResult(error=msg)
                        else:
                            # file_system is None (MCP mode) or has no directory
                            if not browser_session.is_local:
                                pass
                            elif os.path.isabs(params.path) and os.path.exists(params.path):
                                pass
                            else:
                                msg = f'File path {params.path} is not available. To fix: add this file path to the available_file_paths parameter when creating the Agent. Example: Agent(task="...", llm=llm, browser=browser, available_file_paths=["{params.path}"])'
                                logger.error(msg)
                                return ActionResult(error=msg)

            # For local browsers, ensure the file exists on the local filesystem
            if browser_session.is_local:
                if not os.path.exists(params.path):
                    msg = f"File {params.path} does not exist"
                    return ActionResult(error=msg)

            # Get the selector map to find the node
            selector_map = await browser_session.get_selector_map()
            try:
                index = require_element_index(params.index, selector_map=selector_map, action="upload_file")
            except ActionReadinessError as readiness_error:
                return ActionResult(error=str(readiness_error))

            node = selector_map[index]

            # Helper function to find file input near the selected element
            def find_file_input_near_element(
                node: EnhancedDOMTreeNode, max_height: int = 3, max_descendant_depth: int = 3
            ) -> EnhancedDOMTreeNode | None:
                """Find the closest file input to the selected element."""

                def find_file_input_in_descendants(n: EnhancedDOMTreeNode, depth: int) -> EnhancedDOMTreeNode | None:
                    if depth < 0:
                        return None
                    if browser_session.is_file_input(n):
                        return n
                    for child in n.children_nodes or []:
                        result = find_file_input_in_descendants(child, depth - 1)
                        if result:
                            return result
                    return None

                current = node
                for _ in range(max_height + 1):
                    # Check the current node itself
                    if browser_session.is_file_input(current):
                        return current
                    # Check all descendants of the current node
                    result = find_file_input_in_descendants(current, max_descendant_depth)
                    if result:
                        return result
                    # Check all siblings and their descendants
                    if current.parent_node:
                        for sibling in current.parent_node.children_nodes or []:
                            if sibling is current:
                                continue
                            if browser_session.is_file_input(sibling):
                                return sibling
                            result = find_file_input_in_descendants(sibling, max_descendant_depth)
                            if result:
                                return result
                    current = current.parent_node
                    if not current:
                        break
                return None

            # Try to find a file input element near the selected element
            file_input_node = find_file_input_near_element(node)

            # Highlight the file input element if found (truly non-blocking)
            if file_input_node:
                asyncio.create_task(browser_session.highlight_interaction_element(file_input_node))

            # If not found near the selected element, fallback to finding the closest file input to current scroll position
            if file_input_node is None:
                logger.info(
                    f"No file upload element found near index {params.index}, searching for closest file input to scroll position"
                )

                # Get current scroll position
                cdp_session = await browser_session.get_or_create_cdp_session()
                try:
                    scroll_info = await cdp_session.cdp_client.send.Runtime.evaluate(
                        params={"expression": "window.scrollY || window.pageYOffset || 0"},
                        session_id=cdp_session.session_id,
                    )
                    current_scroll_y = scroll_info.get("result", {}).get("value", 0)
                except Exception:
                    current_scroll_y = 0

                # Find all file inputs in the selector map and pick the closest one to scroll position
                closest_file_input = None
                min_distance = float("inf")

                for idx, element in selector_map.items():
                    if browser_session.is_file_input(element):
                        # Get element's Y position
                        if element.absolute_position:
                            element_y = element.absolute_position.y
                            distance = abs(element_y - current_scroll_y)
                            if distance < min_distance:
                                min_distance = distance
                                closest_file_input = element

                if closest_file_input:
                    file_input_node = closest_file_input
                    logger.info(f"Found file input closest to scroll position (distance: {min_distance}px)")
                    # Highlight the fallback file input element (truly non-blocking)
                    asyncio.create_task(browser_session.highlight_interaction_element(file_input_node))
                else:
                    msg = "No file upload element found on the page"
                    logger.error(msg)
                    raise BrowserError(msg)
                    # TODO: figure out why this fails sometimes + add fallback hail mary, just look for any file input on page

            # Dispatch upload file event with the file input node
            try:
                event = browser_session.event_bus.dispatch(UploadFileEvent(node=file_input_node, file_path=params.path))
                await event
                await event.event_result(raise_if_any=True, raise_if_none=False)
                msg = f"Successfully uploaded file to index {params.index}"
                logger.info(f"📁 {msg}")
                return ActionResult(
                    extracted_content=msg,
                    long_term_memory=f"Uploaded file {params.path} to element {params.index}",
                )
            except Exception as e:
                logger.error(f"Failed to upload file: {e}")
                raise BrowserError(f"Failed to upload file: {e}")
