"""Command-line entry point: run the agent on a task.

This is where all the components meet a real task — model, environment, agent
loop, and serializer:

    nsa --demo                      # scripted run, no API key
    nsa "your task" -m <model>      # real run via litellm
"""

import argparse
import json
import os
from pathlib import Path

from nano_swe_agent.agents.default import DefaultAgent
from nano_swe_agent.config import get_config
from nano_swe_agent.environments.local import LocalEnvironment
from nano_swe_agent.models.litellm_model import LitellmModel


class PrintingAgent(DefaultAgent):
    """A DefaultAgent that pretty-prints every message as it is added.

    All messages — model output, observations, exit signals — flow through
    add_messages(), which makes it the one chokepoint where a UI can hook in
    without touching the agent loop.
    """

    def add_messages(self, *messages: dict) -> list[dict]:
        for message in messages:
            _print_message(message)
        return super().add_messages(*messages)


def _print_message(message: dict) -> None:
    role = message.get("role", "?")
    print(f"\n\033[1m── {role} " + "─" * max(0, 64 - len(role)) + "\033[0m")
    content = message.get("content") or ""
    if content:
        print(content)
    for action in message.get("extra", {}).get("actions", []):
        print(f"\033[33m$ {action.get('command', '')}\033[0m")


def _parse_model_kwargs(value: str) -> dict:
    if not value:
        return {}

    parsed = json.loads(value)
    if not isinstance(parsed, dict):
        raise ValueError("model kwargs must be a JSON object")
    return parsed


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="nsa",
        description="Run the agent you built on a task.",
    )
    parser.add_argument("task", nargs="?", default="", help="The task for the agent to solve")
    parser.add_argument(
        "-m",
        "--model",
        default=os.environ.get("NSA_MODEL", ""),
        help="Model name in litellm format, e.g. 'openai/gpt-5.5'"
        " (or set NSA_MODEL)",
    )
    parser.add_argument("-o", "--output", default="trajectory.json", help="Trajectory output path")
    parser.add_argument(
        "--model-kwargs",
        default=os.environ.get("NSA_MODEL_KWARGS", ""),
        help='Additional LitellmModel model_kwargs as JSON, e.g. \'{"reasoning": {"effort": "medium"}}\''
        " (or set NSA_MODEL_KWARGS)",
    )
    parser.add_argument("--cost-limit", type=float, default=None, help="Override the cost limit")
    parser.add_argument("--step-limit", type=int, default=None, help="Override the step limit")
    parser.add_argument("--cwd", default="", help="Working directory for the agent's commands")
    parser.add_argument("--demo", action="store_true", help="Run the scripted no-API-key demo")
    args = parser.parse_args(argv)

    if args.demo:
        from nano_swe_agent.demo import run_demo

        result = run_demo()
        return 0 if result["exit_status"] == "Submitted" else 1

    if not args.task:
        parser.error("a task is required (or pass --demo)")
    if not args.model:
        parser.error("no model given: pass -m/--model or set NSA_MODEL")
    try:
        model_kwargs = _parse_model_kwargs(args.model_kwargs)
    except (json.JSONDecodeError, ValueError) as exc:
        parser.error(f"invalid --model-kwargs: {exc}")

    config = get_config("agent")["agent"]
    if not config.get("system_template") or not config.get("instance_template"):
        print("The templates in src/nano_swe_agent/config/agent.yaml are empty.")
        return 2
    if args.cost_limit is not None:
        config["cost_limit"] = args.cost_limit
    if args.step_limit is not None:
        config["step_limit"] = args.step_limit
    config["output_path"] = Path(args.output)

    agent = PrintingAgent(
        model=LitellmModel(model_name=args.model, model_kwargs=model_kwargs),
        env=LocalEnvironment(cwd=args.cwd),
        **config,
    )
    info = agent.run(args.task)

    print(f"\nExit status: {info.get('exit_status', '')}")
    if info.get("submission"):
        print(f"Submission:\n{info['submission']}")
    print(f"Model calls: {agent.n_calls}, cost: ${agent.cost:.4f}")
    print(f"Trajectory saved to: {args.output}")
    return 0 if info.get("exit_status") == "Submitted" else 1
