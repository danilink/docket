"""Runs a plan unattended, one Claude Code session per piece, and leaves a report for the morning.

Usage: uv run python scripts/run_plan.py reconciliation 1 2 3

Run it in a git worktree on its own branch, never in your working copy. For each piece it launches
`/implement-piece <plan> <piece>` with the guard hook, runs the quality gate itself and commits only
if the gate is green. It stops at the first red piece. The traces, the guard's audit log and the
report go to `runs/<plan>/`, which is not versioned.
"""

import json
import os
import subprocess
import sys
from pathlib import Path

from docket.night import PieceRun, count_blocked, morning_report, summarize_session

SESSION_TIMEOUT = 30 * 60
"""Seconds a session may run before the driver kills it: the backstop behind `--max-turns`."""

MAX_TURNS = "30"

GUARD = {
    "hooks": {
        "PreToolUse": [
            {
                "matcher": "Bash|Edit|Write",
                "hooks": [{"type": "command", "command": "python3 .claude/hooks/guard.py"}],
            }
        ]
    }
}

GATE = (
    ["uv", "run", "ruff", "format", "--check", "."],
    ["uv", "run", "ruff", "check", "."],
    ["uv", "run", "pyright"],
    ["uv", "run", "pytest"],
)


def run_session(plan: str, piece: str, trace: Path, audit: Path) -> None:
    """One session for one piece. Its trace is written as it goes, so a kill keeps what happened."""
    command = [
        "claude",
        "-p",
        f"/implement-piece {plan} {piece}",
        "--tools",
        "Read,Edit,Write,Glob,Grep,Bash,Skill",
        "--allowedTools",
        "Bash(uv run *)",
        "Bash(git diff *)",
        "Bash(git status *)",
        "Skill",
        "--permission-mode",
        "acceptEdits",
        "--settings",
        json.dumps(GUARD),
        "--strict-mcp-config",
        "--max-turns",
        MAX_TURNS,
        "--no-session-persistence",
        "--output-format",
        "stream-json",
        "--verbose",
    ]
    environment = {**os.environ, "DOCKET_AUDIT_LOG": str(audit)}
    with trace.open("w", encoding="utf-8") as output:
        try:
            subprocess.run(
                command,
                stdin=subprocess.DEVNULL,
                stdout=output,
                stderr=subprocess.STDOUT,
                env=environment,
                timeout=SESSION_TIMEOUT,
                check=False,
            )
        except subprocess.TimeoutExpired:
            output.write("Killed by the driver: the session ran out of time.\n")


def run_gate() -> tuple[tuple[str, ...], bool]:
    """The last line of each check, and whether all of them passed."""
    lines: list[str] = []
    green = True
    for check in GATE:
        result = subprocess.run(check, capture_output=True, text=True, check=False)
        output = (result.stdout + result.stderr).strip().splitlines()
        lines.append(f"{' '.join(check[2:])}: {output[-1] if output else '(no output)'}")
        green = green and result.returncode == 0
    return tuple(lines), green


def commit(plan: str, piece: str) -> None:
    subprocess.run(["git", "add", "-A"], check=True)
    subprocess.run(
        ["git", "commit", "-q", "-m", f"feat: {plan}, piece {piece} (unattended run)"], check=True
    )


def main() -> None:
    plan, pieces = sys.argv[1], sys.argv[2:]
    folder = Path("runs") / plan
    folder.mkdir(parents=True, exist_ok=True)
    audit = folder / "audit.jsonl"

    runs: list[PieceRun] = []
    for piece in pieces:
        trace = folder / f"piece-{piece}.jsonl"
        blocked_before = count_blocked(audit.read_text().splitlines()) if audit.exists() else 0
        run_session(plan, piece, trace, audit)
        gate, green = run_gate()
        blocked = count_blocked(audit.read_text().splitlines()) if audit.exists() else 0
        session = summarize_session(trace.read_text(encoding="utf-8").splitlines())
        runs.append(PieceRun(piece, session, gate, green, blocked - blocked_before))
        if not green:
            break
        commit(plan, piece)

    report = morning_report(plan, runs, pieces)
    (folder / "report.md").write_text(report + "\n", encoding="utf-8")
    print(report)
    sys.exit(0 if all(run.green for run in runs) and len(runs) == len(pieces) else 1)


if __name__ == "__main__":
    main()
