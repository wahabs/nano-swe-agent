"""A scripted, no-API-key demo of the agent.

This builds a tiny broken project in a temp directory, then runs the agent on
it. The "model" is a DeterministicToolcallModel whose responses are scripted
below — but everything else is real: the environment executes real commands,
the agent loop drives the conversation, the serializer writes the trajectory.

The agent inspects the project, watches the test fail, fixes the bug, verifies,
and submits.
"""

import json
import tempfile
from pathlib import Path

from nano_swe_agent.agents.default import DefaultAgent
from nano_swe_agent.models.test_models import DeterministicToolcallModel, make_toolcall_output
from nano_swe_agent.environments.local import LocalEnvironment
from nano_swe_agent.run import PrintingAgent

DEMO_TASK = "The add() function in calculator.py is broken. Find the bug, fix it, and verify with the tests."

CALCULATOR_PY = """\
def add(a, b):
    return a - b


def multiply(a, b):
    return a * b
"""

TEST_CALCULATOR_PY = """\
from calculator import add, multiply

assert add(2, 3) == 5, f"add(2, 3) returned {add(2, 3)}, expected 5"
assert multiply(2, 3) == 6, f"multiply(2, 3) returned {multiply(2, 3)}, expected 6"
print("All tests passed!")
"""

# -B keeps Python from writing a __pycache__: the fix below preserves the file
# size and can land within the same second, which would make the stale bytecode
# cache look valid and the old (broken) code run again.
_FIX_COMMAND = (
    "python3 -c \"p = 'calculator.py'; src = open(p).read(); "
    "open(p, 'w').write(src.replace('a - b', 'a + b'))\" && python3 -B test_calculator.py"
)

# The script: (assistant narration, bash command) per step.
DEMO_SCRIPT = [
    ("Let me look at the project first.", "ls && cat calculator.py"),
    ("Now I'll run the tests to see what fails.", "python3 -B test_calculator.py"),
    (
        "There's the bug: add() subtracts instead of adding. I'll fix it and re-run the tests.",
        _FIX_COMMAND,
    ),
    (
        "The tests pass now. Submitting.",
        "echo 'COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT'\n"
        "echo 'Fixed add() in calculator.py: it returned a - b instead of a + b.'",
    ),
]


def _scripted_model() -> DeterministicToolcallModel:
    outputs = []
    for i, (narration, command) in enumerate(DEMO_SCRIPT):
        tool_call_id = f"demo_call_{i}"
        tool_calls = [
            {
                "id": tool_call_id,
                "type": "function",
                "function": {"name": "bash", "arguments": json.dumps({"command": command})},
            }
        ]
        actions = [{"command": command, "tool_call_id": tool_call_id}]
        outputs.append(make_toolcall_output(narration, tool_calls, actions))
    return DeterministicToolcallModel(outputs=outputs)


def make_demo_project() -> Path:
    """Create the broken demo project in a fresh temp directory."""
    project_dir = Path(tempfile.mkdtemp(prefix="nsa_demo_"))
    (project_dir / "calculator.py").write_text(CALCULATOR_PY)
    (project_dir / "test_calculator.py").write_text(TEST_CALCULATOR_PY)
    return project_dir


def run_demo(*, print_messages: bool = True) -> dict:
    """Run the scripted demo. Returns exit info plus the paths involved."""
    project_dir = make_demo_project()
    trajectory_path = project_dir / "trajectory.json"

    agent_class = PrintingAgent if print_messages else DefaultAgent
    agent = agent_class(
        model=_scripted_model(),
        env=LocalEnvironment(cwd=str(project_dir)),
        system_template="You are a software engineering agent solving tasks with bash commands.",
        instance_template="Please solve this task: {{task}}",
        step_limit=10,
        cost_limit=0,  # the scripted model charges fake costs; don't trip the limit
        output_path=trajectory_path,
    )
    info = agent.run(DEMO_TASK)

    if print_messages:
        print(f"\nExit status: {info.get('exit_status', '')}")
        print(f"Demo project: {project_dir}")
        print(f"Trajectory saved to: {trajectory_path}")
        print("\nEverything in that transcript was real — the agent loop, the")
        print("environment, and the trajectory. Only the model's lines were scripted.")

    return {
        "exit_status": info.get("exit_status", ""),
        "submission": info.get("submission", ""),
        "project_dir": project_dir,
        "trajectory_path": trajectory_path,
    }
