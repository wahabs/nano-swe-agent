# nano-swe-agent

A minimalist, extendable software engineering agent inspired by [SWE-agent](https://github.com/SWE-agent/). 80% hand-coded, 20% vibe-coded.

## Design

The core components are:
- **Model** — [litellm](https://github.com/BerriAI/litellm)-based API gateway to an LLM provider, with retries and cost tracking.
- **Environment** — executor for the agent's commands (uses a local shell by default).
- **Agent** — harness for running the loop until task completion while managing the message log, context, and serialized trajectory.


```mermaid
flowchart TD
    CLI["CLI"]
    Agent["<b>Agent</b><br/>"]
    Model["<b>Model</b>"]
    Env["<b>Environment</b>"]
    Provider["LLM Provider API"]
    Bash["Bash"]

    CLI --> Agent

    Agent -. "exit on submit message,<br/>cost/tokens exceeded, or<br/>unhandled error" .-> CLI

    Agent -- "1. prompt with<br/>messages" --> Model
    Model -- "2. assistant message" --> Agent

    Agent -- "3. execute<br/>actions" --> Env
    Env -- "4. observation<br/>messages" --> Agent

    Model <--> Provider
    Env <--> Bash
```


## Install

```bash
pip install git+https://github.com/wahabs/nano-swe-agent.git
```

Or from a clone, for development:

```bash
git clone https://github.com/wahabs/nano-swe-agent.git
cd nano-swe-agent
pip install -e ".[dev]"
```

## Use via CLI

Pass a model in litellm format and set the matching API key:

```bash
export OPENAI_API_KEY=...
nsa "Fix the failing test in src/parser.py" -m openai/gpt-5.5
```

Flags:

| Flag | Description |
| --- | --- |
| `-m, --model` | Model name in litellm format (or set `NSA_MODEL`) |
| `-o, --output` | Trajectory output path (default `trajectory.json`) |
| `--cwd` | Working directory for the agent's commands |
| `--cost-limit` / `--step-limit` | Override the run limits |
| `--model-kwargs` | Extra model kwargs as JSON (or set `NSA_MODEL_KWARGS`) |

By default, the agent prints its messages (model output, observations, exit signals) to STDOUT.

## Use as a library

```python
from nano_swe_agent.agents.default import DefaultAgent
from nano_swe_agent.models.litellm_model import LitellmModel
from nano_swe_agent.environments.local import LocalEnvironment

# See src/nano_swe_agent/config/agent.yaml for config defaults
agent = DefaultAgent(
    model=LitellmModel(model_name="openai/gpt-5.5"),
    env=LocalEnvironment(cwd=".")
)

info = agent.run("Fix the failing test in src/parser.py")
print(info["exit_status"], info.get("submission"))
```

## Development

```bash
pip install -e ".[dev]"
pytest
```

## License

MIT: see [LICENSE](LICENSE).
