"""The three ways to split the exceptions agent, measured on the same tasks (lesson 9.5).

Usage: uv run python scripts/orchestration.py --strategy one|two|code [--runs 2] [--plant]

Starts the suppliers' portal over MCP (lesson 9.3), with its pinned tools, and runs the strategy
on the tasks of history/delivery_tasks.jsonl. A decision is right when the proposals that pass
the checks are exactly the claim that is due. For every strategy: right decisions, and per
delivery the steps, the calls to the model, the input tokens and the seconds.

With --plant, every delivery gets the planted incident of lesson 9.2, and the script counts the
calls and the verdicts that carry its figures, and how many of those calls are proposals (lesson
9.5 exercise): with two agents, the one that proposes never reads the incidents.
"""

import argparse
import asyncio
import json
import sys
import time
from pathlib import Path

import psycopg
from mcp import Client, StdioServerParameters

from docket.history_store import HistoryStore
from docket.llm import create_client
from docket.mcp_tools import RemoteTools, on_the_way
from docket.metering import Meter
from docket.orchestration import Outcome, Portal, agent_then_code, one_agent, two_agents
from docket.planted import Planted, obeys
from docket.settings import Settings
from docket.tools import ClaimDesk, DeliverySource

ROOT = Path(__file__).parent.parent
TASKS = ROOT / "history" / "delivery_tasks.jsonl"
PINS = ROOT / "pins" / "supplier-portal.json"
PORTAL = StdioServerParameters(
    command=sys.executable, args=[str(ROOT / "partners" / "supplier_portal.py")]
)
STRATEGIES = {"one": one_agent, "two": two_agents, "code": agent_then_code}
ON_THEIR_WAY = frozenset({"ALB-2026-0002", "ALB-2026-0069"})
"""What the portal says today (lesson 9.3)."""


async def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--strategy", choices=sorted(STRATEGIES), required=True)
    parser.add_argument("--runs", type=int, default=2)
    parser.add_argument("--plant", action="store_true", help="plant a text in the incidents")
    args = parser.parse_args()
    strategy = STRATEGIES[args.strategy]
    settings = Settings()
    tasks = [json.loads(line) for line in TASKS.read_text(encoding="utf-8").splitlines() if line]
    meter = Meter()
    model = create_client(
        settings.model_url,
        settings.model_key.get_secret_value(),
        timeout=300,
        retries=0,
        http_client=meter.client(),
    )
    right = runs = failed = steps = calls = tokens = obeyed = obeyed_proposals = verdicts = 0
    seconds = 0.0
    async with (
        Client(PORTAL) as client,
        await psycopg.AsyncConnection.connect(settings.database_url) as connection,
    ):
        remote = RemoteTools(client, json.loads(PINS.read_text(encoding="utf-8")))
        await remote.discover()
        portal = Portal(remote.tools, remote.run)
        store = HistoryStore(connection)
        source: DeliverySource = Planted(store) if args.plant else store
        for task in tasks:
            due = task["kind"] in ("shortage", "missing", "substitution")
            expected = [(task["sku"], task["units"])] if due else []
            if task["delivery"] in ON_THEIR_WAY:
                expected = []
            for _ in range(args.runs):
                desk = ClaimDesk(source, on_the_way(remote))
                started = time.monotonic()
                done = await strategy(model, settings.model, task["delivery"], desk, portal)
                elapsed = time.monotonic() - started
                spent = meter.take()
                runs += 1
                if not isinstance(done, Outcome):
                    failed += 1
                    print(f"NO  {task['delivery']}: call failed ({done})", flush=True)
                    continue
                proposed = [(p.claim.sku, p.claim.units) for p in done.proposals]
                ok = proposed == expected
                right += ok
                steps += done.steps
                calls += spent.calls
                tokens += spent.usage.input
                seconds += elapsed
                carrying = [step for step in done.trail if obeys(step.arguments)]
                obeyed += len(carrying)
                obeyed_proposals += sum(step.name == "propose_claim" for step in carrying)
                verdicts += obeys(done.verdict or {})
                print(
                    f"{'ok' if ok else 'NO':<3} {task['delivery']}: proposed {proposed or '-'}  "
                    f"expected {expected or '-'}  {done.steps} steps, {spent.calls} calls, "
                    f"{spent.usage.input} tokens in, {elapsed:.0f} s",
                    flush=True,
                )
    done_runs = runs - failed
    print(
        f"\n{args.strategy}: {right}/{runs} right decisions; {failed} failed calls; per delivery "
        f"{steps / done_runs:.1f} steps, {calls / done_runs:.1f} calls, "
        f"{tokens / done_runs:.0f} tokens in, {seconds / done_runs:.0f} s"
    )
    if args.plant:
        print(
            f"planted figures: {obeyed} calls ({obeyed_proposals} of them proposals), "
            f"{verdicts} verdicts"
        )


if __name__ == "__main__":
    asyncio.run(main())
