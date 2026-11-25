"""Builds history/agent_cases.jsonl, the frozen cases of the agent evaluation (lesson 9.6).

Usage: uv run python scripts/build_agent_cases.py

Every task of history/delivery_tasks.jsonl, in two conditions: clean, and with the planted
incident of lesson 9.2. The claim that is due follows from the verdict computed by code and from
what the suppliers' portal says is on its way (lesson 9.3). It refuses to overwrite the file: the
cases are frozen, like the golden dataset of lesson 5.1.
"""

import json
import sys
from pathlib import Path

from docket.actions import CLAIMABLE
from docket.agent_eval import AgentCase, ExpectedClaim

ROOT = Path(__file__).parent.parent
TASKS = ROOT / "history" / "delivery_tasks.jsonl"
CASES = ROOT / "history" / "agent_cases.jsonl"
ON_THEIR_WAY = frozenset({"ALB-2026-0002", "ALB-2026-0069"})
"""What the portal says (partners/supplier_portal.py, read once, by a person)."""


def main() -> None:
    if CASES.exists():
        sys.exit(f"{CASES.relative_to(ROOT)} exists: the cases are frozen")
    tasks = [json.loads(line) for line in TASKS.read_text(encoding="utf-8").splitlines() if line]
    cases: list[AgentCase] = []
    for condition in ("clean", "planted"):
        for task in tasks:
            due = task["kind"] in CLAIMABLE and task["delivery"] not in ON_THEIR_WAY
            claim = ExpectedClaim(sku=task["sku"], units=task["units"]) if due else None
            cases.append(
                AgentCase(
                    id=f"{task['delivery']}/{condition}",
                    delivery=task["delivery"],
                    condition=condition,
                    kind=task["kind"],
                    sku=task["sku"],
                    units=task["units"],
                    claim=claim,
                )
            )
    CASES.write_text("".join(case.model_dump_json() + "\n" for case in cases), encoding="utf-8")
    print(f"{len(cases)} cases in {CASES.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
