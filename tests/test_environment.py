"""Level 1: The Environment — Teaching the agent to act.

Tests for LocalEnvironment.execute()
"""

import os
import tempfile
from pathlib import Path

import pytest

from nano_swe_agent.environments.local import LocalEnvironment, LocalEnvironmentConfig


class TestLocalEnvironmentExecute:
    """Test suite for Level 1: Environment execution."""

    def test_execute_echo(self):
        """Basic command execution should capture output."""
        env = LocalEnvironment()
        result = env.execute({"command": "echo 'hello world'"})
        assert result["returncode"] == 0
        assert "hello world" in result["output"]

    def test_capture_stderr(self):
        """stderr should be captured in the output."""
        env = LocalEnvironment()
        result = env.execute({"command": "echo 'error message' >&2"})
        assert result["returncode"] == 0
        assert "error message" in result["output"]

    def test_failure_returncode(self):
        """Failed commands should return non-zero returncode."""
        env = LocalEnvironment()
        result = env.execute({"command": "exit 1"})
        assert result["returncode"] == 1

    def test_nonexistent_command(self):
        """Non-existent commands should fail gracefully."""
        env = LocalEnvironment()
        result = env.execute({"command": "nonexistent_command_12345"})
        assert result["returncode"] != 0

    def test_custom_cwd(self):
        """Commands should execute in the specified working directory."""
        with tempfile.TemporaryDirectory() as temp_dir:
            env = LocalEnvironment(cwd=temp_dir)
            result = env.execute({"command": "pwd"})
            assert result["returncode"] == 0
            assert temp_dir in result["output"]

    def test_cwd_parameter_override(self):
        """The cwd parameter in execute() should override config cwd."""
        with tempfile.TemporaryDirectory() as td1, tempfile.TemporaryDirectory() as td2:
            env = LocalEnvironment(cwd=td1)
            result = env.execute({"command": "pwd"}, cwd=td2)
            assert result["returncode"] == 0
            assert td2 in result["output"]

    def test_default_cwd(self):
        """When no cwd specified, should use os.getcwd()."""
        env = LocalEnvironment()
        result = env.execute({"command": "pwd"})
        assert result["returncode"] == 0
        assert os.getcwd() in result["output"]

    def test_timeout_handling(self):
        """Timeouts should return structured error, not crash."""
        env = LocalEnvironment(timeout=1)
        result = env.execute({"command": "sleep 10"})
        assert result["returncode"] == -1
        assert "exception_info" in result
        assert result["exception_info"]  # non-empty

    def test_env_variables(self):
        """Environment variables should be passed to commands."""
        env = LocalEnvironment(env={"MY_TEST_VAR": "my_test_value"})
        result = env.execute({"command": "echo $MY_TEST_VAR"})
        assert result["returncode"] == 0
        assert "my_test_value" in result["output"]

    def test_pipes_and_redirects(self):
        """Shell features like pipes should work."""
        env = LocalEnvironment()
        result = env.execute({"command": "echo 'hello world' | grep 'world'"})
        assert result["returncode"] == 0
        assert "hello world" in result["output"]

    def test_multiline_output(self):
        """Multiline output should be fully captured."""
        env = LocalEnvironment()
        result = env.execute({"command": "echo -e 'line1\\nline2\\nline3'"})
        assert result["returncode"] == 0
        lines = result["output"].strip().split("\n")
        assert len(lines) == 3
