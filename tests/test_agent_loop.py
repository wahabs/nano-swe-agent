"""Level 4: The Agent Loop — The heart of the agent.

Tests for DefaultAgent.run(), step(), query(), execute_actions()
and exception hierarchy.
"""

import pytest

from nano_swe_agent.agents.default import DefaultAgent
from nano_swe_agent.environments.local import LocalEnvironment
from nano_swe_agent.exceptions import FormatError, InterruptAgentFlow, LimitsExceeded, Submitted

from conftest import agent_config, make_tc_model


class TestExceptionHierarchy:
    """Test the exception classes."""

    def test_interrupt_stores_messages(self):
        """InterruptAgentFlow should store messages."""
        msg = {"role": "exit", "content": "done"}
        e = InterruptAgentFlow(msg)
        assert e.messages == (msg,)

    def test_submitted_is_interrupt(self):
        """Submitted should be a subclass of InterruptAgentFlow."""
        assert issubclass(Submitted, InterruptAgentFlow)

    def test_limits_exceeded_is_interrupt(self):
        """LimitsExceeded should be a subclass of InterruptAgentFlow."""
        assert issubclass(LimitsExceeded, InterruptAgentFlow)

    def test_format_error_is_interrupt(self):
        """FormatError should be a subclass of InterruptAgentFlow."""
        assert issubclass(FormatError, InterruptAgentFlow)


class TestAgentLoop:
    """Test the core agent loop."""

    def test_agent_runs_to_completion(self):
        """Agent should run until COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT."""
        model = make_tc_model([
            ("I'll echo a message", [{"command": "echo 'hello'"}]),
            ("Now finishing", [{"command": "echo 'COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT'\necho 'done'"}]),
        ])
        agent = DefaultAgent(model=model, env=LocalEnvironment(), **agent_config())
        info = agent.run("Test task")
        assert info["exit_status"] == "Submitted"
        assert "done" in info["submission"]

    def test_tracks_cost_and_calls(self):
        """Agent should track cost and number of model calls."""
        model = make_tc_model([
            ("Step 1", [{"command": "echo 'step1'"}]),
            ("Finish", [{"command": "echo 'COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT'\necho 'done'"}]),
        ])
        agent = DefaultAgent(model=model, env=LocalEnvironment(), **agent_config())
        agent.run("Test")
        assert agent.n_calls == 2
        assert agent.cost == 2.0  # default cost_per_call is 1.0

    def test_step_adds_two_messages(self):
        """step() should add assistant message + observation message."""
        model = make_tc_model([("Test", [{"command": "echo 'hello'"}])])
        agent = DefaultAgent(model=model, env=LocalEnvironment(), **agent_config())
        agent.add_messages({"role": "system", "content": "sys"}, {"role": "user", "content": "usr"})
        initial = len(agent.messages)
        agent.step()
        assert len(agent.messages) == initial + 2

    def test_message_history_structure(self):
        """Messages should follow: system, user, assistant, observation, ..., exit."""
        model = make_tc_model([
            ("Response", [{"command": "echo 'test'"}]),
            ("Finish", [{"command": "echo 'COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT'\necho 'done'"}]),
        ])
        agent = DefaultAgent(model=model, env=LocalEnvironment(), **agent_config())
        agent.run("Test")
        assert agent.messages[0]["role"] == "system"
        assert agent.messages[1]["role"] == "user"
        assert agent.messages[2]["role"] == "assistant"
        assert agent.messages[3]["role"] == "tool"
        assert agent.messages[4]["role"] == "assistant"
        assert agent.messages[-1]["role"] == "exit"

    def test_query_returns_assistant_message(self):
        """query() should return the assistant message with actions."""
        model = make_tc_model([("Test", [{"command": "echo hi"}])])
        agent = DefaultAgent(model=model, env=LocalEnvironment(), **agent_config())
        agent.add_messages({"role": "system", "content": "s"}, {"role": "user", "content": "u"})
        msg = agent.query()
        assert msg["role"] == "assistant"
        assert msg["extra"]["actions"][0]["command"] == "echo hi"

    def test_execute_actions_runs_commands(self):
        """execute_actions() should run commands and return observation messages."""
        model = make_tc_model([("Test", [{"command": "echo 'executed'"}])])
        agent = DefaultAgent(model=model, env=LocalEnvironment(), **agent_config())
        agent.add_messages({"role": "system", "content": "s"}, {"role": "user", "content": "u"})
        msg = agent.query()
        obs = agent.execute_actions(msg)
        assert len(obs) >= 1
        assert "executed" in obs[0]["content"]

    def test_submission_captured(self):
        """Submission text should be captured from output after COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT."""
        model = make_tc_model([
            ("Finish", [{"command": "echo 'COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT'\necho 'my answer'"}]),
        ])
        agent = DefaultAgent(model=model, env=LocalEnvironment(), **agent_config())
        info = agent.run("Test")
        assert info["exit_status"] == "Submitted"
        assert "my answer" in info["submission"]

    def test_multiple_steps(self):
        """Agent should handle multiple steps before completion."""
        model = make_tc_model([
            ("Step 1", [{"command": "echo 'first'"}]),
            ("Step 2", [{"command": "echo 'second'"}]),
            ("Step 3", [{"command": "echo 'third'"}]),
            ("Done", [{"command": "echo 'COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT'\necho 'all done'"}]),
        ])
        agent = DefaultAgent(model=model, env=LocalEnvironment(), **agent_config())
        info = agent.run("Multi-step")
        assert info["exit_status"] == "Submitted"
        assert agent.n_calls == 4

    def test_observations_contain_output(self):
        """Observation messages should contain command output."""
        model = make_tc_model([
            ("Test", [{"command": "echo 'observable'"}]),
            ("Done", [{"command": "echo 'COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT'\necho 'done'"}]),
        ])
        agent = DefaultAgent(model=model, env=LocalEnvironment(), **agent_config())
        agent.run("Test")
        observations = [m for m in agent.messages if m.get("role") == "tool"]
        assert any("observable" in obs["content"] for obs in observations)

    def test_check_finished_requires_returncode_zero(self):
        """_check_finished should only trigger on returncode 0."""
        env = LocalEnvironment()
        # This should NOT raise Submitted because the command fails
        result = env.execute({"command": "echo 'COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT' && exit 1"})
        # If we get here without Submitted being raised, test passes
        assert result["returncode"] != 0
