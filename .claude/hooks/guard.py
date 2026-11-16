"""PreToolUse hook for unattended sessions: logs every tool call and blocks the risky ones.

Claude Code runs it before each tool call with the call as JSON on stdin. Exit code 2 blocks the
call, and what is written to stderr goes back to the model as the reason.
"""

import json
import os
import re
import sys
from datetime import UTC, datetime
from pathlib import Path

BLOCKED_COMMANDS = re.compile(r"\b(git\s+(push|commit|reset|rebase|checkout)|curl|wget|rm\s+-rf)\b")
"""Commands an unattended session never runs: the driver commits, nothing leaves the machine."""

PROTECTED = ("CLAUDE.md", ".claude/", "pyproject.toml", "uv.lock")
"""The rules, guards and dependencies of the session: it cannot change its own limits."""


def reason_to_block(tool: str, arguments: dict[str, object]) -> str | None:
    if tool == "Bash" and BLOCKED_COMMANDS.search(str(arguments.get("command", ""))):
        return "This command is not allowed in an unattended session."
    if tool in ("Edit", "Write") and any(
        p in str(arguments.get("file_path", "")) for p in PROTECTED
    ):
        return "The rules, guards and dependencies of this session cannot be modified."
    return None


def main() -> None:
    call = json.load(sys.stdin)
    tool, arguments = call.get("tool_name", ""), call.get("tool_input", {})
    reason = reason_to_block(tool, arguments)
    log = Path(os.environ.get("DOCKET_AUDIT_LOG", "audit.jsonl"))
    entry = {
        "at": datetime.now(UTC).isoformat(),
        "tool": tool,
        "input": arguments,
        "blocked": reason,
    }
    with log.open("a", encoding="utf-8") as file:
        file.write(json.dumps(entry, ensure_ascii=False) + "\n")
    if reason is not None:
        print(reason, file=sys.stderr)
        sys.exit(2)


if __name__ == "__main__":
    main()
