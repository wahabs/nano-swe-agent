"""Level 6: Prompt Engineering — The agent's brain.

Tests for system_template and instance_template in agent.yaml.
"""

import platform

import pytest
import yaml

from nano_swe_agent.agents.default import DefaultAgent
from nano_swe_agent.config import get_config
from nano_swe_agent.environments.local import LocalEnvironment

from conftest import make_tc_model


class TestPromptTemplates:
    """Test the prompt templates in agent.yaml."""

    @pytest.fixture
    def yaml_config(self):
        """Load the agent.yaml config."""
        return get_config("agent")

    def test_system_template_renders(self, yaml_config):
        """System template should render without errors."""
        model = make_tc_model([
            ("Done", [{"command": "echo 'COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT'\necho 'ok'"}]),
        ])
        agent = DefaultAgent(
            model=model, env=LocalEnvironment(),
            **yaml_config["agent"],
        )
        agent.extra_template_vars = {"task": "test task"}
        # Should not raise
        rendered = agent._render_template(agent.config.system_template)
        assert len(rendered) > 0

    def test_instance_template_renders_task(self, yaml_config):
        """Instance template should include the task."""
        model = make_tc_model([
            ("Done", [{"command": "echo 'COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT'\necho 'ok'"}]),
        ])
        agent = DefaultAgent(
            model=model, env=LocalEnvironment(),
            **yaml_config["agent"],
        )
        agent.extra_template_vars = {"task": "Fix the broken parser"}
        rendered = agent._render_template(agent.config.instance_template)
        assert "Fix the broken parser" in rendered

    def test_instance_template_includes_system_info(self, yaml_config):
        """Instance template should include system information."""
        model = make_tc_model([
            ("Done", [{"command": "echo 'COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT'\necho 'ok'"}]),
        ])
        agent = DefaultAgent(
            model=model, env=LocalEnvironment(),
            **yaml_config["agent"],
        )
        agent.extra_template_vars = {"task": "test"}
        rendered = agent._render_template(agent.config.instance_template)
        # Should contain some system info (platform, arch, etc.)
        uname = platform.uname()
        assert uname.system in rendered or uname.machine in rendered

    def test_custom_templates_work(self):
        """Agent should work with custom templates."""
        model = make_tc_model([
            ("Done", [{"command": "echo 'COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT'\necho 'ok'"}]),
        ])
        agent = DefaultAgent(
            model=model, env=LocalEnvironment(),
            system_template="Custom system: {{model_name}}",
            instance_template="Custom task: {{task}}",
            step_limit=0, cost_limit=0,
        )
        agent.run("my task")
        assert "Custom system" in agent.messages[0]["content"]
        assert "my task" in agent.messages[1]["content"]

    def test_template_vars_include_model_stats(self):
        """Template vars should include n_model_calls and model_cost."""
        model = make_tc_model([("Test", [{"command": "echo 'x'"}])])
        agent = DefaultAgent(
            model=model, env=LocalEnvironment(),
            system_template="test", instance_template="test",
            step_limit=0, cost_limit=0,
        )
        agent.add_messages({"role": "system", "content": "s"}, {"role": "user", "content": "u"})
        agent.query()
        tvars = agent.get_template_vars()
        assert "n_model_calls" in tvars
        assert "model_cost" in tvars

    def test_first_message_is_system(self, yaml_config):
        """First message should be the system message."""
        model = make_tc_model([
            ("Done", [{"command": "echo 'COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT'\necho 'ok'"}]),
        ])
        agent = DefaultAgent(model=model, env=LocalEnvironment(), **yaml_config["agent"])
        agent.run("test task")
        assert agent.messages[0]["role"] == "system"

    def test_second_message_is_instance_with_task(self, yaml_config):
        """Second message should be the user instance message containing the task."""
        model = make_tc_model([
            ("Done", [{"command": "echo 'COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT'\necho 'ok'"}]),
        ])
        agent = DefaultAgent(model=model, env=LocalEnvironment(), **yaml_config["agent"])
        agent.run("Solve the bug in auth.py")
        assert agent.messages[1]["role"] == "user"
        assert "Solve the bug in auth.py" in agent.messages[1]["content"]
