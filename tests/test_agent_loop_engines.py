"""First-party while-loop engine behavior."""

from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

from openbrowser.agent.loops import WhileLoopEngine, create_agent_engine
from openbrowser.agent.views import AgentRunPhase


def make_engine_agent():
    agent = SimpleNamespace()
    agent.has_downloads_path = False
    agent.settings = SimpleNamespace(max_failures=1, final_response_after_failure=True)
    agent._run_phase = AgentRunPhase.RUNNING
    agent._run_success = None
    agent.history = SimpleNamespace()
    agent._publish_completion = AsyncMock()

    def finish(phase, reason, success):
        agent._run_phase = phase
        agent._run_success = success

    agent._finish_run = finish
    return agent


def fake_executor(*, step=None, route="done"):
    return SimpleNamespace(
        step=AsyncMock(return_value=step or {"step_number": 1, "max_steps": 3, "is_done": True}),
        should_continue=MagicMock(return_value=route),
    )


async def test_engine_steps_then_routes_to_done():
    agent = make_engine_agent()
    engine = WhileLoopEngine(agent)
    engine.executor = fake_executor()

    await engine.run(max_steps=3)

    engine.executor.step.assert_awaited_once()
    engine.executor.should_continue.assert_called_once()
    agent._publish_completion.assert_not_awaited()


async def test_engine_merges_partial_state_before_routing():
    agent = make_engine_agent()
    engine = WhileLoopEngine(agent)
    engine.executor = fake_executor(step={"step_number": 1, "is_done": False}, route="done")
    engine.executor.should_continue = MagicMock(
        side_effect=lambda state: "done" if state["max_steps"] == 0 else "continue"
    )

    await engine.run(max_steps=0)

    engine.executor.should_continue.assert_called_once_with({"step_number": 1, "max_steps": 0, "is_done": False})


async def test_engine_publishes_success():
    agent = make_engine_agent()
    engine = WhileLoopEngine(agent)
    engine.executor = fake_executor()

    def route(_state):
        agent._run_phase = AgentRunPhase.SUCCEEDED
        agent._run_success = True
        return "done"

    engine.executor.should_continue = MagicMock(side_effect=route)

    await engine.run(max_steps=3)

    agent._publish_completion.assert_awaited_once()


async def test_engine_falls_back_when_no_terminal_is_reached():
    agent = make_engine_agent()
    engine = WhileLoopEngine(agent)
    engine.executor = fake_executor(step={"step_number": 1, "max_steps": 1, "is_done": False}, route="continue")

    await engine.run(max_steps=1)

    assert agent._run_phase is AgentRunPhase.FAILED
    agent._publish_completion.assert_not_awaited()


def test_create_agent_engine_returns_the_while_loop():
    agent = make_engine_agent()
    assert isinstance(create_agent_engine(agent), WhileLoopEngine)
