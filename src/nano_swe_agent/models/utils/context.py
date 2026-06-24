"""Context window management utilities.

Provides truncate_output() for trimming oversized command output and
compact_observations() for collapsing old observations to keep the context
window bounded. The default marker/placeholder text below is relied on by the
tests; pass custom values at the call site if you need different text.
"""

ELISION_MARKER = "<output truncated: {elided_lines} lines omitted>"
"""Default marker inserted where lines were removed. Format with `elided_lines`."""

OBSERVATION_PLACEHOLDER = "<old output omitted to save context>"
"""Default text that replaces the content of aged-out observation messages."""


def truncate_output(text: str, *, max_lines: int, elision_marker: str = ELISION_MARKER) -> str:
    """Truncate long output, keeping the beginning and the end."""

    lines = text.split("\n")
    if max_lines <= 0 or len(lines) <= max_lines: return text

    elided_lines = len(lines) - max_lines
    m = max_lines // 2
    odd = max_lines % 2 != 0

    return "\n".join(lines[:m] + [elision_marker.format(elided_lines=elided_lines)] + lines[-m-odd:])


def compact_observations(
    messages: list[dict], *, keep_recent: int, placeholder: str = OBSERVATION_PLACEHOLDER
) -> int:
    """Replace the content of old observation messages with a placeholder, in place. Raw output is still available in the message `extra` data for preserving trajectory"""

    keep_recent = max(0, keep_recent)
    tool_messages = [m for m in messages if m.get("role", None) == "tool"]
    compacted = 0

    for i in range(len(tool_messages) - keep_recent):
        if tool_messages[i]["content"] != placeholder:
            tool_messages[i]["content"] = placeholder
            compacted += 1

    return compacted







