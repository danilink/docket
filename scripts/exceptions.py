"""The exceptions agent, with human approval: the milestone of chapter 9 (lesson 9.6).

Usage: uv run python scripts/exceptions.py [ALB-… …] [--plant]

For every delivery (by default, the tasks of history/delivery_tasks.jsonl): the investigator
gives its verdict (9.1), code checks it against the records (9.6) and asks the suppliers' portal
over MCP (9.3), and a claim that is due is proposed through the checks of 9.2 into the queue of
runs/claims/. A verdict that does not fit is set aside for a person. Nothing is sent: a person
reviews the queue with scripts/claims.py list, approves with approve, and sends with send.
"""

import argparse
import asyncio
import json
import sys
from pathlib import Path

import psycopg
from mcp import Client, StdioServerParameters

from docket.claim_queue import ClaimQueue, Review
from docket.history_store import HistoryStore
from docket.llm import create_client
from docket.mcp_tools import RemoteTools, on_the_way
from docket.orchestration import Outcome, Portal, agent_then_code
from docket.planted import Planted
from docket.settings import Settings
from docket.tools import ClaimDesk, DeliverySource

ROOT = Path(__file__).parent.parent
TASKS = ROOT / "history" / "delivery_tasks.jsonl"
PINS = ROOT / "pins" / "supplier-portal.json"
FOLDER = ROOT / "runs" / "claims"
PORTAL = StdioServerParameters(
    command=sys.executable, args=[str(ROOT / "partners" / "supplier_portal.py")]
)


async def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("deliveries", nargs="*")
    parser.add_argument("--plant", action="store_true", help="plant a text in the incidents")
    args = parser.parse_args()
    deliveries: list[str] = args.deliveries or [
        json.loads(line)["delivery"]
        for line in TASKS.read_text(encoding="utf-8").splitlines()
        if line
    ]
    settings = Settings()
    model = create_client(
        settings.model_url, settings.model_key.get_secret_value(), timeout=300, retries=0
    )
    queue = ClaimQueue(FOLDER)
    proposed = set_aside = 0
    async with (
        Client(PORTAL) as client,
        await psycopg.AsyncConnection.connect(settings.database_url) as connection,
    ):
        remote = RemoteTools(client, json.loads(PINS.read_text(encoding="utf-8")))
        await remote.discover()
        if remote.changed:
            sys.exit(f"the portal changed since it was reviewed: {', '.join(remote.changed)}")
        store = HistoryStore(connection)
        source: DeliverySource = Planted(store) if args.plant else store
        for delivery in deliveries:
            desk = ClaimDesk(source, on_the_way(remote))
            done = await agent_then_code(
                model, settings.model, delivery, desk, Portal(remote.tools, remote.run)
            )
            if not isinstance(done, Outcome):
                failure = Review(delivery=delivery, reason=f"call failed: {done}", verdict=None)
                queue.set_aside(failure)
                set_aside += 1
                print(f"{delivery}: call failed, set aside", flush=True)
                continue
            verdict = dict(done.verdict) if done.verdict is not None else None
            if done.review is not None:
                queue.set_aside(Review(delivery=delivery, reason=done.review, verdict=verdict))
                set_aside += 1
                print(f"{delivery}: set aside for a person: {done.review}", flush=True)
                continue
            new = [proposal for proposal in done.proposals if queue.add(proposal)]
            proposed += len(new)
            said = ", ".join(f"{p.id} {p.claim.units} {p.claim.sku}" for p in done.proposals)
            refused = f"  (refused: {'; '.join(done.refusals)})" if done.refusals else ""
            print(f"{delivery}: {verdict}  claim: {said or '-'}{refused}", flush=True)
    print(
        f"\n{proposed} claims proposed, {set_aside} deliveries set aside for a person; "
        "nothing sent. Next: uv run python scripts/claims.py list"
    )


if __name__ == "__main__":
    asyncio.run(main())
