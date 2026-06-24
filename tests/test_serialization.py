"""Level 8: Serialization & Trajectory — Learning from the agent.

Tests for DefaultAgent.serialize() and save().
"""

import json
import tempfile
from pathlib import Path

import pytest

from nano_swe_agent.agents.default import DefaultAgent
from nano_swe_agent.environments.local import LocalEnvironment

from conftest import agent_config, make_tc_model


class TestSerialization:
    """Test agent serialization and trajectory saving."""

    def _run_agent(self, **extra_config):
        """Helper to run an agent to completion."""
        config = {**agent_config(), **extra_config}
        model = make_tc_model([
            ("Test", [{"command": "echo 'hello'"}]),
            ("Done", [{"command": "echo 'COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT'\necho 'result'"}]),
        ])
        agent = DefaultAgent(model=model, env=LocalEnvironment(), **config)
        agent.run("Test task")
        return agent

    def test_structure_has_info_messages_format(self):
        """Serialized output should have info, messages, and trajectory_format."""
        agent = self._run_agent()
        data = agent.serialize()
        assert "info" in data
        assert "messages" in data
        assert "trajectory_format" in data

    def test_includes_config(self):
        """Serialized info should include agent config."""
        agent = self._run_agent()
        data = agent.serialize()
        assert "config" in data["info"]
        assert "agent" in data["info"]["config"]

    def test_includes_class_names(self):
        """Serialized info should include class type names."""
        agent = self._run_agent()
        data = agent.serialize()
        assert "agent_type" in data["info"]["config"]
        assert "model_type" in data["info"]["config"]
        assert "environment_type" in data["info"]["config"]

    def test_includes_model_stats(self):
        """Serialized info should include model stats."""
        agent = self._run_agent()
        data = agent.serialize()
        assert "model_stats" in data["info"]
        assert data["info"]["model_stats"]["api_calls"] == 2
        assert data["info"]["model_stats"]["instance_cost"] == 2.0

    def test_includes_exit_status(self):
        """Serialized info should include exit status."""
        agent = self._run_agent()
        data = agent.serialize()
        assert data["info"]["exit_status"] == "Submitted"
        assert "result" in data["info"]["submission"]

    def test_merges_extra_dicts(self):
        """Extra dicts should be merged into the output."""
        agent = self._run_agent()
        data = agent.serialize({"custom_key": "custom_value"})
        assert data["custom_key"] == "custom_value"

    def test_save_writes_json(self):
        """save() should write a JSON file."""
        agent = self._run_agent()
        with tempfile.TemporaryDirectory() as tmpdir:
            path = Path(tmpdir) / "trajectory.json"
            data = agent.save(path)
            assert path.exists()
            loaded = json.loads(path.read_text())
            assert loaded["info"]["exit_status"] == "Submitted"

    def test_save_returns_data(self):
        """save() should return the serialized data."""
        agent = self._run_agent()
        with tempfile.TemporaryDirectory() as tmpdir:
            path = Path(tmpdir) / "traj.json"
            data = agent.save(path)
            assert "info" in data
            assert "messages" in data

    def test_none_path_writes_nothing(self):
        """save(None) should serialize but not write any file."""
        agent = self._run_agent()
        data = agent.save(None)
        assert "info" in data
        # No file should have been created

    def test_creates_parent_dirs(self):
        """save() should create parent directories if they don't exist."""
        agent = self._run_agent()
        with tempfile.TemporaryDirectory() as tmpdir:
            path = Path(tmpdir) / "nested" / "deep" / "trajectory.json"
            agent.save(path)
            assert path.exists()
