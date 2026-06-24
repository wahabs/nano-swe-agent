"""Tool definitions and parsing for the agent."""

from jinja2 import Template, StrictUndefined
from nano_swe_agent.exceptions import FormatError
import json
import time


# A "bash" tool that takes a "command" string parameter in the OpenAI function calling format.
BASH_TOOL = {
    "type": "function",
    "function": {
        "name": "bash",
        "description": "Execute a bash command",
        "parameters": {
            "type": "object",
            "properties": {
                "command": {
                    "type": "string",
                    "description": "The bash command to execute",
                }
            },
            "required": ["command"],
        },
    },
}

TOOLS = [BASH_TOOL]

def parse_toolcall_actions(tool_calls: list, *, format_error_template: str) -> list[dict]:
    """Parse tool calls from the model response into action dicts.

    Args:
        tool_calls: List of tool call objects (with .function.name, .function.arguments, .id)
        format_error_template: Jinja2 template for formatting error messages

    Returns:
        List of action dicts: [{"command": "...", "tool_call_id": "..."}]

    Raises:
        FormatError: If tool_calls is empty/None, contains unknown tools,
                     has invalid JSON arguments, or is missing "command".
                     Error message has role="user" so agent sees it as a client issue.
    """

    error_template = Template(format_error_template)
    actions = []

    if not tool_calls: raise FormatError({"role": "user", "content": error_template.render(error="No tool calls found")})

    for tc in tool_calls:
        fname = tc.function.name

        try:
            fargs = json.loads(tc.function.arguments)
        except json.JSONDecodeError as e:
            raise FormatError({"role": "user", "content": error_template.render(error=f'Error parsing tool call arguments: {e}')})

        try:
            named_tool = next(tool for tool in TOOLS if fname == tool['function']['name'])
        except StopIteration:
            raise FormatError({"role": "user", "content": error_template.render(error=f'Unknown tool {fname}')})

        required = set(named_tool['function']['parameters']['required'])
        present = set(fargs.keys())
        missing = required - present

        if missing:
            raise FormatError({"role": "user", "content": error_template.render(error=f'Missing {missing}')})

        actions.append({**{k: fargs[k] for k in required}, "tool_call_id": tc.id})

    return actions




def format_toolcall_observation_messages(
    *,
    actions: list[dict],
    outputs: list[dict],
    observation_template: str,
    template_vars: dict | None = None,
) -> list[dict]:
    """Format execution outputs into tool result messages.

    Args:
        actions: List of action dicts (from parse_toolcall_actions)
        outputs: List of output dicts from environment execution
        observation_template: Jinja2 template for rendering each observation
        template_vars: Additional variables for the template

    Returns:
        List of message dicts, one per action.
        message == {role=..., content=..., extra=..., ...}
    """

    messages = []
    padded_outputs = []
    template = Template(observation_template, undefined=StrictUndefined)
    template_vars = template_vars or {}

    for i in range(len(actions)):
        if i < len(outputs):
            padded_outputs.append(outputs[i])
        else:
            padded_outputs.append({"output": "", "returncode": -1, "exception_info": "action was not executed"})

    for action, output in zip(actions, padded_outputs):
        message = {"content": template.render(output=output, **template_vars)}

        message["extra"] = {
            "timestamp": time.time(),
            "raw_output": output["output"],
            "returncode": output["returncode"],
            "exception_info": output.get("exception_info", ""),
            **output.get("extra", {})
        }

        if "tool_call_id" in action:
            message["role"] = "tool"
            message["tool_call_id"] = action["tool_call_id"]
        else:
            message["role"] = "user"

        messages.append(message)

    return messages
