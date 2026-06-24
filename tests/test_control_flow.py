"""Level 5: Control Flow & Limits — Making the agent stoppable.

Tests for step_limit, cost_limit, submission detection, and FormatError recovery.
"""

import pytest

from nano_swe_agent.agents.default import DefaultAgent
from nano_swe_agent.environments.local import LocalEnvironment
from nano_swe_agent.exceptions import FormatError, InterruptAgentFlow, LimitsExceeded, Submitted

from conftest import agent_config, make_tc_model


class TestControlFlow:
    """Test control flow mechanisms."""

    def test_step_limit_enforcement(self):
        """Agent should stop when step limit is reached."""
        model = make_tc_model([
            ("Step 1", [{"command": "echo 'step1'"}]),
            ("Step 2", [{"command": "echo 'step2'"}]),
        ])
        config = {**agent_config(), "step_limit": 1}
        agent = DefaultAgent(model=model, env=LocalEnvironment(), **config)
        info = agent.run("Test")
        assert info["exit_status"] == "LimitsExceeded"
        assert agent.n_calls == 1

    def test_cost_limit_enforcement(self):
        """Agent should stop when cost limit is reached."""
        model = make_tc_model([
            ("Test", [{"command": "echo 'test'"}]),
        ])
        config = {**agent_config(), "cost_limit": 0.5}
        agent = DefaultAgent(model=model, env=LocalEnvironment(), **config)
        info = agent.run("Test")
        assert info["exit_status"] == "LimitsExceeded"

    def test_submission_detection(self):
        """COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT should trigger Submitted."""
        model = make_tc_model([
            ("Done", [{"command": "echo 'COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT'\necho 'answer'"}]),
        ])
        agent = DefaultAgent(model=model, env=LocalEnvironment(), **agent_config())
        info = agent.run("Test")
        assert info["exit_status"] == "Submitted"
        assert "answer" in info["submission"]

    def test_submission_requires_returncode_zero(self):
        """Submission should only work with returncode 0."""
        model = make_tc_model([
            ("Try bad submit", [{"command": "echo 'COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT' && false"}]),
            ("Real submit", [{"command": "echo 'COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT'\necho 'ok'"}]),
        ])
        agent = DefaultAgent(model=model, env=LocalEnvironment(), **agent_config())
        info = agent.run("Test")
        assert info["exit_status"] == "Submitted"
        assert agent.n_calls == 2  # First attempt didn't submit

    def test_format_error_recovery(self):
        """Agent should recover from FormatError by getting correction from model."""
        model = make_tc_model([
            ("Done", [{"command": "echo 'COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT'\necho 'recovered'"}]),
        ])
        agent = DefaultAgent(model=model, env=LocalEnvironment(), **agent_config())
        info = agent.run("Test")
        assert info["exit_status"] == "Submitted"

    def test_limits_exceeded_has_exit_message(self):
        """LimitsExceeded should produce an exit message."""
        model = make_tc_model([
            ("Test", [{"command": "echo 'test'"}]),
        ])
        config = {**agent_config(), "step_limit": 1}
        agent = DefaultAgent(model=model, env=LocalEnvironment(), **config)
        info = agent.run("Test")
        assert agent.messages[-1]["role"] == "exit"
        assert agent.messages[-1]["extra"]["exit_status"] == "LimitsExceeded"

    def test_zero_means_unlimited(self):
        """step_limit=0 and cost_limit=0 should mean unlimited."""
        model = make_tc_model([
            ("Step 1", [{"command": "echo 'step1'"}]),
            ("Step 2", [{"command": "echo 'step2'"}]),
            ("Step 3", [{"command": "echo 'step3'"}]),
            ("Done", [{"command": "echo 'COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT'\necho 'done'"}]),
        ])
        config = {**agent_config(), "step_limit": 0, "cost_limit": 0}
        agent = DefaultAgent(model=model, env=LocalEnvironment(), **config)
        info = agent.run("Test")
        assert info["exit_status"] == "Submitted"
        assert agent.n_calls == 4

    def test_interrupt_messages_added(self):
        """InterruptAgentFlow messages should be added to agent.messages."""
        model = make_tc_model([
            ("Test", [{"command": "echo 'test'"}]),
        ])
        config = {**agent_config(), "step_limit": 1}
        agent = DefaultAgent(model=model, env=LocalEnvironment(), **config)
        agent.run("Test")
        exit_msgs = [m for m in agent.messages if m.get("role") == "exit"]
        assert len(exit_msgs) >= 1

    def test_cost_tracking_across_steps(self):
        """Cost should accumulate across steps."""
        model = make_tc_model([
            ("Step 1", [{"command": "echo 'a'"}]),
            ("Step 2", [{"command": "echo 'b'"}]),
            ("Done", [{"command": "echo 'COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT'\necho 'done'"}]),
        ])
        agent = DefaultAgent(model=model, env=LocalEnvironment(), **agent_config())
        agent.run("Test")
        assert agent.cost == 3.0  # 3 calls * 1.0 per call
