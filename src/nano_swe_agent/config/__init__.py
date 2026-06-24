"""Configuration utilities for build-your-own-agent."""

from pathlib import Path

import yaml

builtin_config_dir = Path(__file__).parent


def get_config(config_name: str = "agent") -> dict:
    """Load a YAML config file from the builtin config directory."""
    config_path = builtin_config_dir / f"{config_name}.yaml"
    if not config_path.exists():
        msg = f"Config file not found: {config_path}"
        raise FileNotFoundError(msg)
    return yaml.safe_load(config_path.read_text())
