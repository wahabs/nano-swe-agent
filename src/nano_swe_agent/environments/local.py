"""Local environment for executing bash commands."""

import os
import subprocess
import platform
from typing import Any

from pydantic import BaseModel

from nano_swe_agent.utils.serialize import recursive_merge

from nano_swe_agent.exceptions import Submitted


class LocalEnvironmentConfig(BaseModel):
    cwd: str = ""
    env: dict[str, str] = {}
    timeout: int = 30


class LocalEnvironment:
    def __init__(self, *, config_class: type = LocalEnvironmentConfig, **kwargs):
        self.config = config_class(**kwargs)

    def execute(self, action: dict, cwd: str = "", *, timeout: int | None = None) -> dict[str, Any]:
        """Execute a command in the local environment and return the result as a dict."""

        try:
            cwd = cwd or self.config.cwd or os.getcwd()
            timeout = timeout or self.config.timeout

            completed_process = subprocess.run(
                ["bash", "-lc", action["command"]],
                cwd=cwd,
                timeout=timeout,
                env=os.environ | self.config.env,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                errors="replace",
                encoding="utf-8"
            )

            output = {
                "output": completed_process.stdout,
                "returncode": completed_process.returncode,
                "exception_info": ""
            }

        except Exception as e:
            output = {
                "output": getattr(e, "output", ""),
                "returncode": getattr(e, "returncode", -1),
                "exception_info": str(e),
                "extra": {
                    "exception_type": type(e).__name__,
                    "exception": str(e)
                }
            }

        self._check_finished(output)
        return output


    def _check_finished(self, output: dict):
        """Check if the output indicates task completion."""

        lines = str(output["output"]).split("\n")
        returncode = output["returncode"]

        if lines[0] == "COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT" and returncode == 0:
            submission = "\n".join(lines[1:])

            raise Submitted({
                "role": "exit",
                "content": submission,
                "extra": {"exit_status": "Submitted", "submission": submission}
            })


    def get_template_vars(self, **kwargs) -> dict[str, Any]:
        return recursive_merge(self.config.model_dump(), platform.uname()._asdict(), os.environ, kwargs)

    def serialize(self) -> dict:
        return {
            "info": {
                "config": {
                    "environment": self.config.model_dump(mode="json"),
                    "environment_type": f"{self.__class__.__module__}.{self.__class__.__name__}",
                }
            }
        }
