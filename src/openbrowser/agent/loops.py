"""First-party loop engines for the browser agent.

Both engines call the shared StepExecutor. LangGraph remains the default
adapter until the A/B selects a winner.
"""

from __future__ import annotations

import os
from enum import StrEnum
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from openbrowser.agent.service import Agent

from openbrowser.agent.steps import GraphState, StepExecutor, finish_missing_terminal
from openbrowser.agent.views import TERMINAL_AGENT_RUN_PHASES, AgentHistoryList

ENGINE_ENV = "OPENBROWSER_AGENT_ENGINE"


class EnginePhase(StrEnum):
    READY = "ready"
    STEPPING = "stepping"
    ROUTING = "routing"
    DONE = "done"


class WhileLoopEngine:
    """Direct async while loop over the shared step and router."""

    def __init__(self, agent: Agent):
        self.agent = agent
        self.executor = StepExecutor(agent)

    async def run(self, max_steps: int = 100) -> AgentHistoryList:
        state: GraphState = {"step_number": 0, "max_steps": max_steps, "is_done": False}
        for _ in range(max_steps + 10):
            if self.agent._run_phase in TERMINAL_AGENT_RUN_PHASES:
                break
            state = {**state, **await self.executor.step(state)}
            if self.executor.should_continue(state) != "continue":
                break

        finish_missing_terminal(self.agent)
        if self.agent._run_success is True:
            await self.agent._publish_completion()
        return self.agent.history


class StateMachineEngine:
    """Explicit guarded state machine over the same step and router."""

    def __init__(self, agent: Agent):
        self.agent = agent
        self.executor = StepExecutor(agent)

    async def run(self, max_steps: int = 100) -> AgentHistoryList:
        state: GraphState = {"step_number": 0, "max_steps": max_steps, "is_done": False}
        phase = EnginePhase.READY
        for _ in range(max_steps + 10):
            if phase is EnginePhase.DONE or self.agent._run_phase in TERMINAL_AGENT_RUN_PHASES:
                phase = EnginePhase.DONE
                break
            if phase is EnginePhase.READY:
                phase = EnginePhase.STEPPING
            if phase is EnginePhase.STEPPING:
                state = {**state, **await self.executor.step(state)}
                phase = EnginePhase.ROUTING
            if phase is EnginePhase.ROUTING:
                decision = self.executor.should_continue(state)
                phase = EnginePhase.READY if decision == "continue" else EnginePhase.DONE

        finish_missing_terminal(self.agent)
        if self.agent._run_success is True:
            await self.agent._publish_completion()
        return self.agent.history


def create_agent_engine(agent: Agent):
    """Return the engine selected by OPENBROWSER_AGENT_ENGINE."""
    name = os.environ.get(ENGINE_ENV, "while_loop").strip().lower()
    if name in {"", "langgraph"}:
        from openbrowser.agent.graph import create_agent_graph

        return create_agent_graph(agent)
    if name == "while_loop":
        return WhileLoopEngine(agent)
    if name == "state_machine":
        return StateMachineEngine(agent)
    raise ValueError(f"Unknown {ENGINE_ENV}: {name!r}. Use langgraph, while_loop, or state_machine.")
