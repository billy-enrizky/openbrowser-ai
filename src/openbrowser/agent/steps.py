"""Shared browser-agent step execution and terminal policy.

This module is engine-agnostic. The LangGraph adapter and the first-party
loop engines call the same fused step and the same router.
"""

from __future__ import annotations

import asyncio
import logging
import time
from typing import TYPE_CHECKING, Literal, TypedDict

if TYPE_CHECKING:
    from openbrowser.agent.service import Agent

from openbrowser.agent.views import (
    TERMINAL_AGENT_RUN_PHASES,
    ActionResult,
    AgentHistoryList,
    AgentRunInterrupted,
    AgentRunPhase,
    AgentStepInfo,
    StepMetadata,
)

logger = logging.getLogger(__name__)


class GraphState(TypedDict, total=False):
    """Minimal loop-control state. The agent holds the real state."""

    step_number: int
    max_steps: int
    is_done: bool


class StepExecutor:
    """Fused perceive -> plan -> execute -> finalize step plus the router."""

    __slots__ = ("_has_downloads", "_max_failures", "agent")

    def __init__(self, agent: Agent):
        self.agent = agent
        self._has_downloads = agent.has_downloads_path
        self._max_failures = agent.settings.max_failures + int(agent.settings.final_response_after_failure)

    async def step(self, state: GraphState) -> GraphState:
        """Run one fused step. The body is shared by every engine."""
        t0 = time.time()
        step = state.get("step_number", 0)
        max_steps = state.get("max_steps", 100)
        agent = self.agent
        agent.state.n_steps = agent._current_step_number(step)
        agent.state.step_sequence_started = True
        agent.state.step_sequence_is_next = False
        agent.logger.info(f"\nStep {agent.state.n_steps}:")

        try:
            await agent._check_stop_or_pause()

            if self._has_downloads:
                browser_state, _ = await asyncio.gather(
                    agent.browser_session.get_browser_state_summary(
                        include_screenshot=True,
                        include_recent_events=agent.include_recent_events,
                    ),
                    agent._check_and_update_downloads(f"Step {step}"),
                )
            else:
                browser_state = await agent.browser_session.get_browser_state_summary(
                    include_screenshot=True,
                    include_recent_events=agent.include_recent_events,
                )

            url = browser_state.url if browser_state else ""
            await agent._update_action_models_for_page(url)

            step_info = AgentStepInfo(step_number=step, max_steps=max_steps)

            agent._message_manager.create_state_messages(
                browser_state_summary=browser_state,
                model_output=agent.state.last_model_output,
                result=agent.state.last_result,
                step_info=step_info,
                use_vision=agent.settings.use_vision,
                page_filtered_actions=agent.tools.registry.get_prompt_description(url),
                sensitive_data=agent.sensitive_data,
                available_file_paths=agent.available_file_paths,
            )

            await asyncio.gather(
                agent._force_done_after_last_step(step_info),
                agent._force_done_after_failure(),
            )
            await agent._check_stop_or_pause()

            model_output = await asyncio.wait_for(
                agent._get_model_output_with_retry(agent._message_manager.get_messages()),
                timeout=agent.settings.llm_timeout,
            )
            agent.state.last_model_output = model_output
            await agent._check_stop_or_pause()

            if browser_state:
                await agent._handle_post_llm_processing(browser_state, agent._message_manager.get_messages())

            is_done = False
            results = []
            step_failed = False

            if model_output and model_output.action:
                results = await agent.multi_act(model_output.action)
                agent.state.last_result = results

                if self._has_downloads:
                    await agent._check_and_update_downloads("after actions")

                is_done = any(r.is_done for r in results if r)

                if any(r.error for r in results if r):
                    step_failed = True
            else:
                step_failed = True
                agent.state.last_result = [ActionResult(error="The model returned no actions")]

            t1 = time.time()
            history_count_before = len(agent.history.history)

            if results and browser_state:
                await agent._make_history_item(
                    model_output,
                    browser_state,
                    results,
                    StepMetadata(step_number=agent.state.n_steps, step_start_time=t0, step_end_time=t1),
                    state_message=agent._message_manager.last_state_message_text,
                )

            history_item_added = len(agent.history.history) > history_count_before
            is_done = bool(
                history_item_added
                and agent.history.history[-1].result
                and agent.history.history[-1].result[-1].is_done is True
            )

            try:
                agent.save_file_system_state()
            except Exception as error:
                if not is_done:
                    step_failed = True
                    agent.state.last_result = [ActionResult(error=f"File system state save failed: {error}")]
                    agent.logger.error(f"Failed to save file system state after step: {error}")
                else:
                    agent.logger.error(f"Failed to save file system state after accepted done: {error}")

            await agent._check_stop_or_pause()
            if agent.state.stopped:
                agent._neutralize_unaccepted_done()
                raise AgentRunInterrupted(agent._pending_stop_reason or "stopped")

            if step_failed:
                agent.state.consecutive_failures += 1
            elif agent.state.consecutive_failures > 0:
                agent.state.consecutive_failures = 0
            return {
                "step_number": step + 1,
                "is_done": is_done,
            }

        except AgentRunInterrupted as error:
            agent.logger.info(f"Interrupted: {error.reason}")
            agent._finish_run(AgentRunPhase.STOPPED, error.reason, False)
            return {"step_number": step + 1, "is_done": False}
        except InterruptedError:
            agent.logger.info("Interrupted")
            agent._finish_run(AgentRunPhase.STOPPED, "external_interrupt", False)
            return {"step_number": step + 1, "is_done": False}
        except TimeoutError:
            agent.logger.error("LLM timeout")
            if agent.state.stopped:
                agent._finish_run(AgentRunPhase.STOPPED, agent._pending_stop_reason or "stopped", False)
                return {"step_number": step + 1, "is_done": False}
            agent.state.consecutive_failures += 1
            agent.state.last_result = [ActionResult(error="LLM timeout")]
            return {"step_number": step + 1, "is_done": False}
        except Exception as e:
            logger.error(f"Step error: {e}")
            if agent.state.stopped:
                agent._finish_run(AgentRunPhase.STOPPED, agent._pending_stop_reason or "stopped", False)
                return {"step_number": step + 1, "is_done": False}
            agent.state.last_result = [ActionResult(error=str(e))]
            agent.state.consecutive_failures += 1
            return {"step_number": step + 1, "is_done": False}

    def should_continue(self, state: GraphState) -> Literal["continue", "done", "error"]:
        """Route after one step with the exact production precedence."""
        agent = self.agent
        if agent._run_phase in TERMINAL_AGENT_RUN_PHASES:
            return "error" if agent._run_phase is AgentRunPhase.FAILED else "done"
        if agent.state.stopped:
            agent._neutralize_unaccepted_done()
            agent._finish_run(AgentRunPhase.STOPPED, agent._pending_stop_reason or "stopped", False)
            return "done"
        if state.get("is_done"):
            phase = agent._done_terminal_phase()
            success = phase is AgentRunPhase.SUCCEEDED
            reason = (
                "done"
                if success
                else ("done_failed" if agent.history.is_successful() is False else "done_without_success")
            )
            agent._finish_run(phase, reason, success)
            if success:
                agent.logger.info("Task completed")
            return "done" if success else "error"
        if agent.state.consecutive_failures >= self._max_failures:
            agent._finish_run(
                AgentRunPhase.FAILED,
                "max_failures",
                False,
                error=f"{agent.state.consecutive_failures} consecutive failures",
            )
            return "error"
        if state.get("step_number", 0) >= state.get("max_steps", 100):
            agent._finish_run(AgentRunPhase.MAX_STEPS, "max_steps", False)
            return "done"
        return "continue"


def finish_missing_terminal(agent: Agent) -> AgentHistoryList:
    """Outer fallback shared by every engine."""
    if agent._run_phase not in TERMINAL_AGENT_RUN_PHASES:
        agent._finish_run(AgentRunPhase.FAILED, "missing_terminal_state", False)
    return agent.history
