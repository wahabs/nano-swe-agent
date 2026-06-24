"""Level 2: Tool Definition & Parsing — How LLMs call tools.

Tests for BASH_TOOL and parse_toolcall_actions()
"""

from unittest.mock import MagicMock

import pytest

from nano_swe_agent.exceptions import FormatError
from nano_swe_agent.models.tools import BASH_TOOL, parse_toolcall_actions


class TestBashToolSchema:
    """Test the BASH_TOOL schema definition."""

    def test_schema_structure(self):
        """BASH_TOOL should follow OpenAI function calling format."""
        assert BASH_TOOL["type"] == "function"
        assert BASH_TOOL["function"]["name"] == "bash"
        assert "parameters" in BASH_TOOL["function"]

    def test_requires_command(self):
        """The bash tool should require a 'command' parameter."""
        assert "command" in BASH_TOOL["function"]["parameters"]["properties"]
        assert "command" in BASH_TOOL["function"]["parameters"]["required"]


class TestParseToolcallActions:
    """Test parsing of tool calls from model responses."""

    def test_parse_valid_single(self):
        """Should parse a valid bash tool call."""
        tc = MagicMock()
        tc.function.name = "bash"
        tc.function.arguments = '{"command": "echo hello"}'
        tc.id = "call_123"
        result = parse_toolcall_actions([tc], format_error_template="{{ error }}")
        assert result == [{"command": "echo hello", "tool_call_id": "call_123"}]

    def test_parse_valid_multiple(self):
        """Should parse multiple valid tool calls."""
        calls = []
        for i in range(3):
            tc = MagicMock()
            tc.function.name = "bash"
            tc.function.arguments = f'{{"command": "cmd{i}"}}'
            tc.id = f"call_{i}"
            calls.append(tc)
        result = parse_toolcall_actions(calls, format_error_template="{{ error }}")
        assert len(result) == 3
        assert result[0]["command"] == "cmd0"
        assert result[2]["command"] == "cmd2"

    def test_format_error_on_empty(self):
        """Empty tool_calls should raise FormatError."""
        with pytest.raises(FormatError):
            parse_toolcall_actions([], format_error_template="{{ error }}")

    def test_format_error_on_none(self):
        """None tool_calls should raise FormatError."""
        with pytest.raises(FormatError):
            parse_toolcall_actions(None, format_error_template="{{ error }}")

    def test_format_error_on_unknown_tool(self):
        """Unknown tool names should raise FormatError."""
        tc = MagicMock()
        tc.function.name = "unknown_tool"
        tc.function.arguments = '{"command": "test"}'
        tc.id = "call_1"
        with pytest.raises(FormatError) as exc_info:
            parse_toolcall_actions([tc], format_error_template="{{ error }}")
        assert "Unknown tool" in exc_info.value.messages[0]["content"]

    def test_format_error_on_invalid_json(self):
        """Invalid JSON arguments should raise FormatError."""
        tc = MagicMock()
        tc.function.name = "bash"
        tc.function.arguments = "not valid json"
        tc.id = "call_1"
        with pytest.raises(FormatError):
            parse_toolcall_actions([tc], format_error_template="{{ error }}")

    def test_format_error_on_missing_command(self):
        """Missing 'command' key should raise FormatError."""
        tc = MagicMock()
        tc.function.name = "bash"
        tc.function.arguments = '{"other_arg": "value"}'
        tc.id = "call_1"
        with pytest.raises(FormatError):
            parse_toolcall_actions([tc], format_error_template="{{ error }}")

    def test_format_error_carries_message(self):
        """FormatError should carry a message dict with role='user'."""
        with pytest.raises(FormatError) as exc_info:
            parse_toolcall_actions([], format_error_template="{{ error }}")
        msg = exc_info.value.messages[0]
        assert msg["role"] == "user"
        assert "content" in msg
