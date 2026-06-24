"""Level 3: Observation Formatting — Closing the feedback loop.

Tests for format_toolcall_observation_messages()
"""

import pytest

from nano_swe_agent.models.tools import format_toolcall_observation_messages


class TestFormatObservations:
    """Test formatting of execution results into observation messages."""

    def test_basic_formatting(self):
        """Basic output should be formatted correctly."""
        actions = [{"command": "echo test", "tool_call_id": "call_1"}]
        outputs = [{"output": "test output", "returncode": 0}]
        result = format_toolcall_observation_messages(
            actions=actions, outputs=outputs, observation_template="{{ output.output }}"
        )
        assert len(result) == 1
        assert result[0]["role"] == "tool"
        assert result[0]["tool_call_id"] == "call_1"
        assert result[0]["content"] == "test output"

    def test_multiple_outputs(self):
        """Multiple actions should produce multiple observation messages."""
        actions = [
            {"command": "cmd1", "tool_call_id": "call_1"},
            {"command": "cmd2", "tool_call_id": "call_2"},
        ]
        outputs = [
            {"output": "out1", "returncode": 0},
            {"output": "out2", "returncode": 1},
        ]
        result = format_toolcall_observation_messages(
            actions=actions, outputs=outputs, observation_template="{{ output.output }}"
        )
        assert len(result) == 2
        assert result[0]["content"] == "out1"
        assert result[1]["content"] == "out2"

    def test_template_rendering(self):
        """Jinja2 template should render correctly with output variables."""
        actions = [{"command": "test", "tool_call_id": "call_1"}]
        outputs = [{"output": "hello", "returncode": 0}]
        template = "<returncode>{{output.returncode}}</returncode>\n<output>{{output.output}}</output>"
        result = format_toolcall_observation_messages(
            actions=actions, outputs=outputs, observation_template=template
        )
        assert "<returncode>0</returncode>" in result[0]["content"]
        assert "<output>hello</output>" in result[0]["content"]

    def test_custom_template_vars(self):
        """Additional template variables should be available in the template."""
        actions = [{"command": "test", "tool_call_id": "call_1"}]
        outputs = [{"output": "result", "returncode": 0}]
        result = format_toolcall_observation_messages(
            actions=actions,
            outputs=outputs,
            observation_template="{{ output.output }} - {{ custom_var }}",
            template_vars={"custom_var": "extra_info"},
        )
        assert result[0]["content"] == "result - extra_info"

    def test_exception_info_in_extra(self):
        """Exception info should be included in the extra dict."""
        actions = [{"command": "test", "tool_call_id": "call_1"}]
        outputs = [{"output": "", "returncode": 1, "exception_info": "Error occurred"}]
        result = format_toolcall_observation_messages(
            actions=actions, outputs=outputs, observation_template="{{ output.output }}"
        )
        assert result[0]["extra"]["exception_info"] == "Error occurred"

    def test_returncode_in_extra(self):
        """Returncode should be available in the extra dict."""
        actions = [{"command": "test", "tool_call_id": "call_1"}]
        outputs = [{"output": "ok", "returncode": 42}]
        result = format_toolcall_observation_messages(
            actions=actions, outputs=outputs, observation_template="{{ output.output }}"
        )
        assert result[0]["extra"]["returncode"] == 42

    def test_padding_unexecuted_actions(self):
        """Actions without outputs should be padded with 'not executed' placeholders."""
        actions = [
            {"command": "cmd1", "tool_call_id": "call_1"},
            {"command": "cmd2", "tool_call_id": "call_2"},
        ]
        outputs = [{"output": "out1", "returncode": 0}]  # Only 1 output for 2 actions
        result = format_toolcall_observation_messages(
            actions=actions, outputs=outputs, observation_template="{{ output.output }}"
        )
        assert len(result) == 2
        assert result[0]["content"] == "out1"
        assert result[1]["content"] == ""  # Padded with empty output
        assert result[1]["extra"]["exception_info"] == "action was not executed"

    def test_default_template(self):
        """The default observation template from the model should work."""
        actions = [{"command": "echo hi", "tool_call_id": "call_1"}]
        outputs = [{"output": "hi\n", "returncode": 0, "exception_info": ""}]
        template = (
            "{% if output.exception_info %}<exception>{{output.exception_info}}</exception>\n{% endif %}"
            "<returncode>{{output.returncode}}</returncode>\n<output>\n{{output.output}}</output>"
        )
        result = format_toolcall_observation_messages(
            actions=actions, outputs=outputs, observation_template=template
        )
        assert "<returncode>0</returncode>" in result[0]["content"]
        assert "hi" in result[0]["content"]

    def test_actions_without_tool_call_id(self):
        """Actions without tool_call_id should get role='user' instead of 'tool'."""
        actions = [{"command": "echo test"}]  # No tool_call_id
        outputs = [{"output": "test", "returncode": 0}]
        result = format_toolcall_observation_messages(
            actions=actions, outputs=outputs, observation_template="{{ output.output }}"
        )
        assert result[0]["role"] == "user"
        assert "tool_call_id" not in result[0]
