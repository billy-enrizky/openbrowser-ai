"""First-party while-loop engine for the browser agent.

The fused step and terminal policy live in `openbrowser.agent.steps`.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from openbrowser.agent.service import Agent

from openbrowser.agent.steps import GraphState, StepExecutor, finish_missing_terminal
from openbrowser.agent.views import TERMINAL_AGENT_RUN_PHASES, AgentHistoryList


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


def create_agent_engine(agent: Agent) -> WhileLoopEngine:
    """Create the first-party agent engine."""
    return WhileLoopEngine(agent)
