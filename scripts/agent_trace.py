"""Summarizes a Claude Code session recorded with `--output-format stream-json --verbose`.

Usage: claude -p "..." --output-format stream-json --verbose | uv run python scripts/agent_trace.py
       uv run python scripts/agent_trace.py < session.jsonl

One line per step of the agent loop: what the model asked for (→) and what the
tool answered (←), and at the end the turns, the time and the tokens. Steps taken by a
subagent are indented: they happen in its own context, not in the main session's.
"""

import json
import sys
from collections.abc import Mapping, Sequence

WIDTH = 90


def short(text: str) -> str:
    """The first line of a text, cut to fit on one line."""
    first = text.strip().split("\n", 1)[0]
    return first if len(first) <= WIDTH else first[: WIDTH - 1] + "…"


MAIN_ARGUMENTS = (
    "command",
    "file_path",
    "pattern",
    "path",
    "url",
    "skill",
    "subagent_type",
    "description",
)
"""The argument that best describes each tool call, in order of preference."""


def describe_call(name: str, arguments: Mapping[str, object]) -> str:
    """A tool call as one readable line: the tool and its main argument."""
    main = next((arguments[key] for key in MAIN_ARGUMENTS if key in arguments), "")
    return f"→ {name} {short(str(main))}"


def describe_tools(tools: Sequence[str]) -> str:
    """The built-in tools by name; MCP tools only counted, since they belong to the user."""
    built_in = [tool for tool in tools if not tool.startswith("mcp__")]
    mcp = len(tools) - len(built_in)
    return ", ".join(built_in) + (f" + {mcp} MCP tools" if mcp else "")


def main() -> None:
    for raw in sys.stdin:
        if not raw.startswith("{"):
            continue  # warnings the CLI may print among the events
        event = json.loads(raw)
        indent = "    " if event.get("parent_tool_use_id") else ""
        match event.get("type"):
            case "system" if event.get("subtype") == "init":
                print(f"model {event['model']} · tools: {describe_tools(event['tools'])}")
            case "assistant":
                for block in event["message"]["content"]:
                    if block["type"] == "tool_use":
                        print(indent + describe_call(block["name"], block["input"]))
                    elif block["type"] == "text" and block["text"].strip():
                        print(f"{indent}  {short(block['text'])}")
            case "user":
                for block in event["message"]["content"]:
                    if block.get("type") == "tool_result":
                        content = block.get("content")
                        text = content if isinstance(content, str) else json.dumps(content)
                        print(f"{indent}← {short(text)}")
            case "result":
                usage = event["usage"]
                context = (
                    usage["input_tokens"]
                    + usage["cache_creation_input_tokens"]
                    + usage["cache_read_input_tokens"]
                )
                print()
                print(
                    f"{event['num_turns']} turns · {event['duration_ms'] / 1000:.1f} s · "
                    f"input {context:,} tokens · output {usage['output_tokens']:,} tokens"
                )
                print()
                print(
                    event.get(
                        "result", f"(no result: the session ended with {event.get('subtype')})"
                    )
                )
            case _:
                pass


if __name__ == "__main__":
    main()
