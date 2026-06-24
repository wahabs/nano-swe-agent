"""Shared fixtures and helpers for build-your-own-agent tests."""

import json
import threading
import time

import pytest

from nano_swe_agent.models import GLOBAL_MODEL_STATS
from nano_swe_agent.models.test_models import DeterministicToolcallModel, make_toolcall_output


_global_stats_lock = threading.Lock()


@pytest.fixture(autouse=True)
def reset_global_stats():
    """Reset global model stats for test isolation."""
    with _global_stats_lock:
        GLOBAL_MODEL_STATS._cost = 0.0
        GLOBAL_MODEL_STATS._n_calls = 0
        yield
        GLOBAL_MODEL_STATS._cost = 0.0
        GLOBAL_MODEL_STATS._n_calls = 0


def make_tc_model(outputs_spec: list[tuple[str, list[dict]]], **kwargs) -> DeterministicToolcallModel:
    """Create a DeterministicToolcallModel from a list of (content, actions) tuples.

    Each tuple is (content_string, list_of_action_dicts).
    Action dicts should have at least {"command": "..."}.
    """
    outputs = []
    for i, (content, actions) in enumerate(outputs_spec):
        tc_actions = []
        tool_calls = []
        for j, action in enumerate(actions):
            tool_call_id = f"call_{i}_{j}"
            tc_actions.append({"command": action["command"], "tool_call_id": tool_call_id})
            tool_calls.append(
                {
                    "id": tool_call_id,
                    "type": "function",
                    "function": {"name": "bash", "arguments": json.dumps({"command": action["command"]})},
                }
            )
        outputs.append(make_toolcall_output(content, tool_calls, tc_actions))
    return DeterministicToolcallModel(outputs=outputs, **kwargs)


def agent_config():
    """Return a minimal agent config for testing."""
    return {
        "system_template": "You are a helpful assistant.",
        "instance_template": "Please solve: {{task}}",
        "step_limit": 0,
        "cost_limit": 0,
    }
