"""Engine selection and first-party loop behavior for the browser agent."""

from __future__ import annotations

import os
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from openbrowser.agent.loops import StateMachineEngine, WhileLoopEngine, create_agent_engine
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


@pytest.mark.parametrize("engine_cls", [WhileLoopEngine, StateMachineEngine])
async def test_engine_steps_then_routes_to_done(engine_cls):
    agent = make_engine_agent()
    engine = engine_cls(agent)
    engine.executor = fake_executor()

    await engine.run(max_steps=3)

    engine.executor.step.assert_awaited_once()
    engine.executor.should_continue.assert_called_once()
    agent._publish_completion.assert_not_awaited()


@pytest.mark.parametrize("engine_cls", [WhileLoopEngine, StateMachineEngine])
async def test_engine_publishes_success(engine_cls):
    agent = make_engine_agent()
    engine = engine_cls(agent)
    engine.executor = fake_executor()

    def route(_state):
        agent._run_phase = AgentRunPhase.SUCCEEDED
        agent._run_success = True
        return "done"

    engine.executor.should_continue = MagicMock(side_effect=route)

    await engine.run(max_steps=3)

    agent._publish_completion.assert_awaited_once()


@pytest.mark.parametrize("engine_cls", [WhileLoopEngine, StateMachineEngine])
async def test_engine_falls_back_when_no_terminal_is_reached(engine_cls):
    agent = make_engine_agent()
    engine = engine_cls(agent)
    engine.executor = fake_executor(
        step={"step_number": 1, "max_steps": 1, "is_done": False},
        route="continue",
    )

    await engine.run(max_steps=1)

    assert agent._run_phase is AgentRunPhase.FAILED
    agent._publish_completion.assert_not_awaited()


def test_create_agent_engine_selects_each_engine():
    agent = make_engine_agent()
    with patch.dict(os.environ, {"OPENBROWSER_AGENT_ENGINE": "while_loop"}):
        assert isinstance(create_agent_engine(agent), WhileLoopEngine)
    with patch.dict(os.environ, {"OPENBROWSER_AGENT_ENGINE": "state_machine"}):
        assert isinstance(create_agent_engine(agent), StateMachineEngine)
    with (
        patch.dict(os.environ, {"OPENBROWSER_AGENT_ENGINE": "langgraph"}),
        patch("openbrowser.agent.graph.create_agent_graph", return_value="graph") as factory,
    ):
        assert create_agent_engine(agent) == "graph"
        factory.assert_called_once_with(agent)


def test_create_agent_engine_rejects_unknown_names():
    agent = make_engine_agent()
    with (
        patch.dict(os.environ, {"OPENBROWSER_AGENT_ENGINE": "unknown"}),
        pytest.raises(ValueError, match="Unknown OPENBROWSER_AGENT_ENGINE"),
    ):
        create_agent_engine(agent)
