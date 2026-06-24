"""Default agent harness implementation."""

import json
import logging
import traceback
from pathlib import Path

from jinja2 import StrictUndefined, Template
from pydantic import BaseModel

from nano_swe_agent import Environment, Model, __version__
from nano_swe_agent.exceptions import InterruptAgentFlow, LimitsExceeded
from nano_swe_agent.models.utils.context import OBSERVATION_PLACEHOLDER, compact_observations
from nano_swe_agent.utils.serialize import recursive_merge


class AgentConfig(BaseModel):
    """Configuration for the default agent."""

    system_template: str
    """Template for the system message."""
    instance_template: str
    """Template for the first user message specifying the task."""
    step_limit: int = 0
    """Maximum number of steps (0 = unlimited)."""
    cost_limit: float = 3.0
    """Stop agent after exceeding this cost (0 = unlimited)."""
    output_path: Path | None = None
    """Save the trajectory to this path."""
    keep_recent_observations: int = 0
    """Keep only this many recent observations at full length in the context (0 = keep all)."""
    observation_placeholder: str = OBSERVATION_PLACEHOLDER
    """Replacement content for compacted observation messages."""


class DefaultAgent:
    def __init__(self, model: Model, env: Environment, *, config_class: type = AgentConfig, **kwargs):
        """See the AgentConfig class for permitted keyword arguments."""
        self.config = config_class(**kwargs)
        self.messages: list[dict] = []
        self.model = model
        self.env = env
        self.extra_template_vars = {}
        self.logger = logging.getLogger("agent")
        self.cost = 0.0
        self.n_calls = 0

    def get_template_vars(self, **kwargs) -> dict:
        return recursive_merge(
            self.config.model_dump(),
            self.env.get_template_vars(),
            self.model.get_template_vars(),
            {"n_model_calls": self.n_calls, "model_cost": self.cost},
            self.extra_template_vars,
            kwargs,
        )

    def _render_template(self, template: str) -> str:
        return Template(template, undefined=StrictUndefined).render(**self.get_template_vars())

    def add_messages(self, *messages: dict) -> list[dict]:
        self.logger.debug(messages)
        self.messages.extend(messages)
        return list(messages)

    def handle_uncaught_exception(self, e: Exception) -> list[dict]:
        return self.add_messages(
            self.model.format_message(
                role="exit",
                content=str(e),
                extra={
                    "exit_status": type(e).__name__,
                    "submission": "",
                    "exception_str": str(e),
                    "traceback": traceback.format_exc(),
                },
            )
        )

    def run(self, task: str = "", **kwargs) -> dict:
        """Core loop: step() until agent is finished. Returns exit_status, submission keys."""

        self.extra_template_vars = {"task": task, **kwargs}

        self.messages = [
            self.model.format_message(role="system", content=self._render_template(self.config.system_template)), # e.g. "you are a coding agent..."
            self.model.format_message(role="user", content=self._render_template(self.config.instance_template)), # e.g. "please solve {{task}}..."
        ]

        while True:
            if self.messages[-1].get("role") == "exit": break

            try:
                self.step()
            except InterruptAgentFlow as e:
                self.add_messages(*e.messages)
            except Exception as e:
                self.handle_uncaught_exception(e)
                raise e
            finally:
                self.save(self.config.output_path)
        
        return self.messages[-1].get("extra", {})

    def step(self) -> list[dict]:
        """Query the model, execute actions, return result"""

        return self.execute_actions(self.query())

    def _check_limits(self):
        if (0 < self.config.step_limit <= self.n_calls) or (0 < self.config.cost_limit <= self.cost):
            raise LimitsExceeded({
                "role": "exit",
                "content": "",
                "extra": {"exit_status": "LimitsExceeded", "submission": ""}
            })


    def query(self) -> dict:
        """Query the model and return the assistant message."""

        self._check_limits()

        if self.config.keep_recent_observations > 0:
            compact_observations(
                self.messages,
                keep_recent=self.config.keep_recent_observations,
                placeholder=self.config.observation_placeholder
            )

        self.n_calls += 1 
        model_response = self.model.query(self.messages)
        self.cost += model_response["extra"]["cost"]
        self.add_messages(model_response)

        return model_response


    def execute_actions(self, message: dict) -> list[dict]:
        """Execute actions in message, add observation messages, return them."""

        outputs = [self.env.execute(action) for action in message["extra"]["actions"]]
        observation_messages = self.model.format_observation_messages(message, outputs, self.get_template_vars())
        return self.add_messages(*observation_messages)


    def serialize(self, *extra_dicts) -> dict:
        """Serialize agent state to a json-compatible dictionary"""

        last_message_extra = self.messages[-1].get("extra", {}) if self.messages else {}

        agent_data = {
            "info": {
                "model_stats": {
                    "instance_cost": self.cost,
                    "api_calls": self.n_calls,
                },
                "config": {
                    "agent": self.config.model_dump(mode="json"),
                    "agent_type": f"{self.__class__.__module__}.{self.__class__.__name__}",
                },
                "nano_swe_agent_version": __version__,
                "exit_status": last_message_extra.get("exit_status", ""),
                "submission": last_message_extra.get("submission", ""),
            },
            "messages": self.messages,
            "trajectory_format": "tf-1.0",
        }

        return recursive_merge(agent_data, self.model.serialize(), self.env.serialize(), *extra_dicts)


    def save(self, path: Path | None, *extra_dicts) -> dict:
        """Save the trajectory to a file if path is given."""

        saved = self.serialize(*extra_dicts)

        if path:
            path = Path(path) # account for `path` being a str
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps(saved, indent=2, default=str))

        return saved
