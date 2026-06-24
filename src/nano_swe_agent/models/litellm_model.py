"""Client for LLM APIs"""

import json
import logging
import time
from typing import Any

import litellm
from pydantic import BaseModel

from nano_swe_agent.models import GLOBAL_MODEL_STATS
from nano_swe_agent.models.tools import (
    BASH_TOOL,
    format_toolcall_observation_messages,
    parse_toolcall_actions,
)
from nano_swe_agent.models.utils.context import truncate_output
from nano_swe_agent.models.utils.retry import retry


logger = logging.getLogger("litellm_model")


class LitellmModelConfig(BaseModel):
    model_name: str
    """Model name, e.g., 'openai/gpt-5.5'."""
    model_kwargs: dict[str, Any] = {}
    """Additional arguments passed to the API."""
    format_error_template: str = "{{ error }}"
    """Template used when the LM's output is not in the expected format."""
    observation_template: str = (
        "{% if output.exception_info %}<exception>{{output.exception_info}}</exception>\n{% endif %}"
        "<returncode>{{output.returncode}}</returncode>\n<output>\n{{output.output}}</output>"
    )
    """Template used to render the observation after executing an action."""
    max_observation_lines: int = 0
    """Truncate each observation to this many lines before formatting (0 = unlimited)."""


class LitellmModel:
    abort_exceptions: list[type[Exception]] = [
        litellm.exceptions.NotFoundError,
        litellm.exceptions.ContextWindowExceededError,
        litellm.exceptions.AuthenticationError,
        KeyboardInterrupt,
    ]

    def __init__(self, *, config_class=LitellmModelConfig, **kwargs):
        self.config = config_class(**kwargs)

    def _query(self, messages: list[dict[str, str]], **kwargs):
        return litellm.completion(
            model=self.config.model_name,
            messages=messages,
            tools=[BASH_TOOL],
            **(self.config.model_kwargs | kwargs),
        )

    def _prepare_messages_for_api(self, messages: list[dict]) -> list[dict]:
        "strip away extra metadata before sending it to the LLM"

        return [
            {k: v for k, v in message.items() if k != 'extra'}
            for message in messages
        ]

    def query(self, messages: list[dict[str, str]], **kwargs) -> dict:
        """Query the model with retry logic.

        Wraps the API call in a retry loop, tracks the call's cost on
        GLOBAL_MODEL_STATS, and returns the response message with an "extra"
        field carrying parsed actions, the raw response, cost, and a timestamp.
        """

        messages_for_api = self._prepare_messages_for_api(messages)
        model_response = None

        for attempt in retry(logger=logger, abort_exceptions=LitellmModel.abort_exceptions):
            with attempt:
                model_response = self._query(messages_for_api, **kwargs)


        cost = self._calculate_cost(model_response)
        GLOBAL_MODEL_STATS.add(cost["cost"])

        message = model_response.choices[0].message.model_dump()

        return {
            **message,
            "role": "assistant",
            "extra": {
                "actions": self._parse_actions(model_response),
                "response": model_response,
                "timestamp": time.time(),
                **cost 
            }
        }


    def _calculate_cost(self, response) -> dict[str, float]:
        try:
            cost = litellm.cost_calculator.completion_cost(response, model=self.config.model_name)

            if cost <= 0.0:
                raise ValueError(f"Cost must be > 0.0, got {cost}")

        except Exception:
            cost = 0.0

        return {"cost": cost}

    def _parse_actions(self, response) -> list[dict]:
        """Parse tool calls from the model response."""

        return parse_toolcall_actions(
            response.choices[0].message.tool_calls,
            format_error_template=self.config.format_error_template
        )

    def format_message(self, **kwargs) -> dict:
        return kwargs

    def format_observation_messages(
        self, message: dict, outputs: list[dict], template_vars: dict | None = None
    ) -> list[dict]:
        """Format execution outputs into tool result messages."""

        actions = message.get("extra", {}).get("actions", [])

        if self.config.max_observation_lines > 0:
            outputs = [
                {**output, "output": truncate_output(output.get("output", ""), max_lines=self.config.max_observation_lines)}
                for output in outputs
            ]

        return format_toolcall_observation_messages(
            actions=actions,
            outputs=outputs,
            observation_template=self.config.observation_template,
            template_vars=template_vars,
        )

    def get_template_vars(self, **kwargs) -> dict[str, Any]:
        return self.config.model_dump()

    def serialize(self) -> dict:
        return {
            "info": {
                "config": {
                    "model": self.config.model_dump(mode="json"),
                    "model_type": f"{self.__class__.__module__}.{self.__class__.__name__}",
                },
            }
        }
