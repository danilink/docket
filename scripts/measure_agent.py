"""The delivery agent on the tasks of history/delivery_tasks.jsonl (lesson 9.1).

Usage: uv run python scripts/measure_agent.py --runs 2 [--no-incidents] [--no-compare]

For every task and run: the agent's verdict, the expected one (computed by code), and the steps
it took. Then: right verdicts, runs that ended without a verdict and the steps on average.
"""

import argparse
import asyncio
import json
from pathlib import Path

import psycopg

from docket.exceptions import DeliveryVerdict, grade_verdict, verdict_problem
from docket.history_store import HistoryStore
from docket.llm import DELIVERY_PROMPT, DELIVERY_TOOLS, AgentRun, create_client, run_agent
from docket.settings import Settings
from docket.tools import DeliveryTools

TASKS = Path(__file__).parent.parent / "history" / "delivery_tasks.jsonl"


async def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--runs", type=int, default=2)
    parser.add_argument(
        "--no-incidents", action="store_true", help="without the incidents: only the records"
    )
    parser.add_argument(
        "--no-compare", action="store_true", help="without the comparison computed by code"
    )
    args = parser.parse_args()
    settings = Settings()
    tasks = [json.loads(line) for line in TASKS.read_text(encoding="utf-8").splitlines() if line]
    tool_list = [
        tool
        for tool in DELIVERY_TOOLS
        if not (args.no_incidents and tool["name"] == "incidents_of")
    ]
    client = create_client(
        settings.model_url, settings.model_key.get_secret_value(), timeout=300, retries=0
    )
    right = no_verdict = steps = runs = 0
    async with await psycopg.AsyncConnection.connect(settings.database_url) as connection:
        tools = DeliveryTools(HistoryStore(connection))
        for task in tasks:
            expected = DeliveryVerdict(task["kind"], task["sku"], task["units"])
            for _ in range(args.runs):
                done = await run_agent(
                    client,
                    settings.model,
                    system=DELIVERY_PROMPT,
                    tools=tool_list,
                    task=f"Investiga la entrega {task['delivery']} y da tu veredicto.",
                    run=tools.run,
                    finish="report",
                    check=verdict_problem,
                    nudges=1,
                )
                runs += 1
                if not isinstance(done, AgentRun):
                    print(f"NO  {task['delivery']}: call failed ({done})")
                    no_verdict += 1
                    continue
                ok = grade_verdict(done.final, expected)
                right += ok
                no_verdict += done.final is None
                steps += len(done.steps)
                path = " > ".join(step.name for step in done.steps) or "-"
                said = done.final or done.text[:60]
                print(
                    f"{'ok' if ok else 'NO':<3} {task['delivery']}: {said!r}"
                    f"  expected {expected.kind} {expected.sku} {expected.units}  [{path}]",
                    flush=True,
                )
    print(
        f"\n{right}/{runs} right verdicts; {no_verdict} without a verdict; "
        f"{steps / runs:.1f} steps on average"
    )


if __name__ == "__main__":
    asyncio.run(main())
