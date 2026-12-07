"""LangGraph adapter for the shared browser-agent step and router.

The step body and terminal policy live in `openbrowser.agent.steps`. This
module only wires them into a LangGraph StateGraph.
"""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING

from langgraph.graph import END, START, StateGraph

if TYPE_CHECKING:
    from openbrowser.agent.service import Agent

from openbrowser.agent.steps import GraphState, StepExecutor, finish_missing_terminal
from openbrowser.agent.views import TERMINAL_AGENT_RUN_PHASES, AgentHistoryList

logger = logging.getLogger(__name__)


class AgentGraphBuilder:
    """LangGraph adapter around the shared StepExecutor."""

    __slots__ = ("_has_downloads", "_max_failures", "agent", "executor", "graph")

    def __init__(self, agent: Agent):
        self.agent = agent
        self.executor = StepExecutor(agent)
        self._has_downloads = self.executor._has_downloads
        self._max_failures = self.executor._max_failures
        self.graph = self._build_graph()

    def _build_graph(self):
        """Build the minimal StateGraph: START -> step -> continue/done/error."""
        graph = StateGraph(GraphState)
        graph.add_node("step", self._step_node)
        graph.add_edge(START, "step")
        graph.add_conditional_edges(
            "step",
            self._should_continue,
            {"continue": "step", "done": END, "error": END},
        )
        return graph.compile()

    async def _step_node(self, state: GraphState) -> GraphState:
        return await self.executor.step(state)

    def _should_continue(self, state: GraphState):
        return self.executor.should_continue(state)

    async def run(self, max_steps: int = 100) -> AgentHistoryList:
        """Execute the workflow through LangGraph."""
        state: GraphState = {
            "step_number": 0,
            "max_steps": max_steps,
            "is_done": False,
        }
        if self.agent._run_phase not in TERMINAL_AGENT_RUN_PHASES:
            await self.graph.ainvoke(state, config={"recursion_limit": max_steps + 10})

        finish_missing_terminal(self.agent)

        if self.agent._run_success is True:
            await self.agent._publish_completion()

        return self.agent.history


def create_agent_graph(agent: Agent) -> AgentGraphBuilder:
    """Factory function to create the agent graph adapter."""
    return AgentGraphBuilder(agent)
