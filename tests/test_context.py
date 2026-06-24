"""Level 9: Context Management — Fitting an agent in a finite window.

Tests for truncate_output(), compact_observations(), and their wiring
into the model and agent. Integration tests depend on Levels 1-5.
"""

import pytest

from nano_swe_agent.agents.default import DefaultAgent
from nano_swe_agent.environments.local import LocalEnvironment
from nano_swe_agent.models.utils.context import (
    OBSERVATION_PLACEHOLDER,
    compact_observations,
    truncate_output,
)

from conftest import agent_config, make_tc_model


class TestTruncateOutput:
    """Test head/tail truncation of a single observation."""

    def test_short_output_unchanged(self):
        """Output within the budget should pass through unchanged."""
        text = "line1\nline2\nline3"
        assert truncate_output(text, max_lines=10) == text

    def test_zero_means_no_truncation(self):
        """max_lines=0 should disable truncation entirely."""
        text = "\n".join(str(i) for i in range(1, 101))
        assert truncate_output(text, max_lines=0) == text

    def test_keeps_head_and_tail(self):
        """Long output should keep the first and last lines, dropping the middle."""
        text = "\n".join(str(i) for i in range(1, 101))  # "1".."100"
        result = truncate_output(text, max_lines=10)
        lines = result.split("\n")
        assert lines[:5] == ["1", "2", "3", "4", "5"]
        assert lines[-5:] == ["96", "97", "98", "99", "100"]
        assert "50" not in lines

    def test_marker_reports_elided_count(self):
        """The elision marker should say how many lines were removed."""
        text = "\n".join(str(i) for i in range(1, 101))
        result = truncate_output(text, max_lines=10)
        assert "<output truncated: 90 lines omitted>" in result.split("\n")

    def test_line_budget_respected(self):
        """Result should contain exactly max_lines original lines plus the marker."""
        text = "\n".join(str(i) for i in range(1, 101))
        result = truncate_output(text, max_lines=10)
        assert len(result.split("\n")) == 11

    def test_odd_budget_favors_tail(self):
        """With an odd budget, the tail gets the extra line (errors live there)."""
        text = "\n".join(str(i) for i in range(1, 11))  # "1".."10"
        result = truncate_output(text, max_lines=5)
        lines = result.split("\n")
        assert lines[:2] == ["1", "2"]
        assert lines[-3:] == ["8", "9", "10"]

    def test_custom_marker(self):
        """A custom elision marker should be used and formatted."""
        text = "\n".join(str(i) for i in range(1, 21))
        result = truncate_output(text, max_lines=4, elision_marker="[snip {elided_lines}]")
        assert "[snip 16]" in result.split("\n")


def _history():
    """A hand-built message history with three tool observations."""
    return [
        {"role": "system", "content": "sys"},
        {"role": "user", "content": "task"},
        {"role": "assistant", "content": "a1"},
        {"role": "tool", "tool_call_id": "c1", "content": "out1", "extra": {"raw_output": "out1"}},
        {"role": "assistant", "content": "a2"},
        {"role": "tool", "tool_call_id": "c2", "content": "out2", "extra": {"raw_output": "out2"}},
        {"role": "assistant", "content": "a3"},
        {"role": "tool", "tool_call_id": "c3", "content": "out3", "extra": {"raw_output": "out3"}},
    ]


class TestCompactObservations:
    """Test in-place compaction of old observation messages."""

    def test_keeps_recent_observations(self):
        """Only observations older than keep_recent should be compacted."""
        messages = _history()
        compact_observations(messages, keep_recent=1)
        tool_msgs = [m for m in messages if m["role"] == "tool"]
        assert tool_msgs[0]["content"] == OBSERVATION_PLACEHOLDER
        assert tool_msgs[1]["content"] == OBSERVATION_PLACEHOLDER
        assert tool_msgs[2]["content"] == "out3"

    def test_returns_count_of_newly_compacted(self):
        """Should return how many messages were newly compacted."""
        messages = _history()
        assert compact_observations(messages, keep_recent=1) == 2

    def test_idempotent(self):
        """A second call should find nothing new to compact."""
        messages = _history()
        compact_observations(messages, keep_recent=1)
        assert compact_observations(messages, keep_recent=1) == 0

    def test_keep_recent_zero_compacts_all(self):
        """keep_recent=0 should compact every observation."""
        messages = _history()
        assert compact_observations(messages, keep_recent=0) == 3
        assert all(m["content"] == OBSERVATION_PLACEHOLDER for m in messages if m["role"] == "tool")

    def test_keep_recent_larger_than_history(self):
        """Nothing should change when keep_recent exceeds the observation count."""
        messages = _history()
        assert compact_observations(messages, keep_recent=5) == 0
        assert [m["content"] for m in messages if m["role"] == "tool"] == ["out1", "out2", "out3"]

    def test_preserves_extra(self):
        """Compaction must not touch 'extra' — the trajectory keeps the full data."""
        messages = _history()
        compact_observations(messages, keep_recent=0)
        tool_msgs = [m for m in messages if m["role"] == "tool"]
        assert tool_msgs[0]["extra"]["raw_output"] == "out1"

    def test_non_tool_messages_untouched(self):
        """System, user, and assistant messages must never be compacted."""
        messages = _history()
        compact_observations(messages, keep_recent=0)
        assert messages[0]["content"] == "sys"
        assert messages[1]["content"] == "task"
        assert messages[2]["content"] == "a1"

    def test_custom_placeholder(self):
        """A custom placeholder should be used."""
        messages = _history()
        compact_observations(messages, keep_recent=0, placeholder="[gone]")
        assert all(m["content"] == "[gone]" for m in messages if m["role"] == "tool")


class TestContextIntegration:
    """Test the wiring into the agent and model (requires Levels 1-5)."""

    def test_agent_compacts_old_observations(self):
        """With keep_recent_observations set, old observations should age out during a run."""
        model = make_tc_model([
            ("Step 1", [{"command": "echo 'first'"}]),
            ("Step 2", [{"command": "echo 'second'"}]),
            ("Step 3", [{"command": "echo 'third'"}]),
            ("Done", [{"command": "echo 'COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT'\necho 'done'"}]),
        ])
        config = {**agent_config(), "keep_recent_observations": 1}
        agent = DefaultAgent(model=model, env=LocalEnvironment(), **config)
        info = agent.run("Test")
        assert info["exit_status"] == "Submitted"
        tool_msgs = [m for m in agent.messages if m.get("role") == "tool"]
        assert tool_msgs[0]["content"] == OBSERVATION_PLACEHOLDER
        assert tool_msgs[1]["content"] == OBSERVATION_PLACEHOLDER
        assert "third" in tool_msgs[2]["content"]

    def test_compaction_preserves_trajectory_data(self):
        """Compacted messages should still carry the full output in extra."""
        model = make_tc_model([
            ("Step 1", [{"command": "echo 'first'"}]),
            ("Step 2", [{"command": "echo 'second'"}]),
            ("Done", [{"command": "echo 'COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT'\necho 'done'"}]),
        ])
        config = {**agent_config(), "keep_recent_observations": 1}
        agent = DefaultAgent(model=model, env=LocalEnvironment(), **config)
        agent.run("Test")
        tool_msgs = [m for m in agent.messages if m.get("role") == "tool"]
        assert tool_msgs[0]["content"] == OBSERVATION_PLACEHOLDER
        assert "first" in tool_msgs[0]["extra"]["raw_output"]

    def test_compaction_disabled_by_default(self):
        """Without opting in, no observation should ever be compacted."""
        model = make_tc_model([
            ("Step 1", [{"command": "echo 'first'"}]),
            ("Step 2", [{"command": "echo 'second'"}]),
            ("Done", [{"command": "echo 'COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT'\necho 'done'"}]),
        ])
        agent = DefaultAgent(model=model, env=LocalEnvironment(), **agent_config())
        agent.run("Test")
        assert not any(
            m["content"] == OBSERVATION_PLACEHOLDER for m in agent.messages if m.get("role") == "tool"
        )

    def test_model_truncates_long_observations(self):
        """With max_observation_lines set, long outputs should be truncated in the context."""
        model = make_tc_model(
            [
                ("Long output", [{"command": "seq 1 50"}]),
                ("Done", [{"command": "echo 'COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT'\necho 'done'"}]),
            ],
            max_observation_lines=4,
        )
        agent = DefaultAgent(model=model, env=LocalEnvironment(), **agent_config())
        agent.run("Test")
        tool_msgs = [m for m in agent.messages if m.get("role") == "tool"]
        assert "lines omitted" in tool_msgs[0]["content"]
        assert "50" in tool_msgs[0]["content"]  # tail survives
        assert "\n25\n" not in tool_msgs[0]["content"]  # middle is gone

    def test_truncation_disabled_by_default(self):
        """Without opting in, long outputs should arrive in full."""
        model = make_tc_model([
            ("Long output", [{"command": "seq 1 50"}]),
            ("Done", [{"command": "echo 'COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT'\necho 'done'"}]),
        ])
        agent = DefaultAgent(model=model, env=LocalEnvironment(), **agent_config())
        agent.run("Test")
        tool_msgs = [m for m in agent.messages if m.get("role") == "tool"]
        assert "\n25\n" in tool_msgs[0]["content"]
        assert "lines omitted" not in tool_msgs[0]["content"]
