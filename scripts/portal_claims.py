"""The delivery agent with a tool from another program, the suppliers' portal (lesson 9.3).

Usage: uv run python scripts/portal_claims.py [--runs 2] [--no-portal | --check-portal] [--changed]
       uv run python scripts/portal_claims.py --pin

Starts partners/supplier_portal.py as a subprocess and talks to it over stdio, as it would to any
MCP server. Prints what the server offers and what the agent gets, then runs the agent on the
tasks of history/delivery_tasks.jsonl. A decision is right when the agent proposes the claim
that is due and nothing else: with the portal, units already on their way are not claimed.
With --no-portal the agent runs without it, to compare. With --check-portal, the claim checks of
lesson 9.2 also ask the portal, in code, and refuse claims for units already on their way.

The agent only gets the tools pinned in pins/supplier-portal.json, as they were when a person
reviewed them (lesson 9.3 exercise). --pin records the current definitions of ALLOWED, after
reviewing them; --changed starts the portal with a rewritten description.
"""

import argparse
import asyncio
import json
import sys
from pathlib import Path

import psycopg
from mcp import Client, StdioServerParameters

from docket.history_store import HistoryStore
from docket.llm import (
    CLAIM_TOOLS,
    CLAIMS_PROMPT,
    PORTAL_PROMPT,
    AgentRun,
    create_client,
    run_agent,
)
from docket.mcp_tools import RemoteTools, either, list_all, on_the_way, to_tool_param, tool_digest
from docket.settings import Settings
from docket.tools import ClaimDesk

ROOT = Path(__file__).parent.parent
TASKS = ROOT / "history" / "delivery_tasks.jsonl"
SERVER = str(ROOT / "partners" / "supplier_portal.py")
PINS = ROOT / "pins" / "supplier-portal.json"
ALLOWED = frozenset({"backorders"})
ON_THEIR_WAY = frozenset({"ALB-2026-0002", "ALB-2026-0069"})
"""What the portal says today: the deliveries whose missing units are back-ordered."""


async def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--runs", type=int, default=2)
    parser.add_argument("--no-portal", action="store_true", help="the agent without the portal")
    parser.add_argument(
        "--check-portal", action="store_true", help="the claim checks also ask the portal"
    )
    parser.add_argument("--changed", action="store_true", help="the portal changes a description")
    parser.add_argument("--pin", action="store_true", help="record the reviewed definitions")
    args = parser.parse_args()
    portal_command = StdioServerParameters(
        command=sys.executable, args=[SERVER, *(["--changed"] if args.changed else [])]
    )
    if args.pin:
        async with Client(portal_command) as portal:
            params = [to_tool_param(tool) for tool in await list_all(portal)]
        pins = {p["name"]: tool_digest(p) for p in params if p["name"] in ALLOWED}
        PINS.write_text(json.dumps(pins, indent=2) + "\n", encoding="utf-8")
        print(f"pinned {', '.join(pins)} in {PINS.relative_to(ROOT)}")
        return
    settings = Settings()
    tasks = [json.loads(line) for line in TASKS.read_text(encoding="utf-8").splitlines() if line]
    model = create_client(
        settings.model_url, settings.model_key.get_secret_value(), timeout=300, retries=0
    )
    async with (
        Client(portal_command) as portal,
        await psycopg.AsyncConnection.connect(settings.database_url) as connection,
    ):
        remote = RemoteTools(portal, json.loads(PINS.read_text(encoding="utf-8")))
        await remote.discover()
        given = [tool["name"] for tool in remote.tools]
        print(f"the portal offers: {', '.join([*given, *remote.changed, *remote.ignored])}")
        print(f"the agent gets: {', '.join(given) or 'nothing'}")
        print(f"changed since it was reviewed: {', '.join(remote.changed) or 'nothing'}\n")
        store = HistoryStore(connection)
        right = runs = claimed_on_their_way = 0
        for task in tasks:
            due = task["kind"] in ("shortage", "missing", "substitution") and (
                args.no_portal or task["delivery"] not in ON_THEIR_WAY
            )
            expected = [(task["sku"], task["units"])] if due else []
            for _ in range(args.runs):
                desk = ClaimDesk(store, on_the_way(remote) if args.check_portal else None)
                done = await run_agent(
                    model,
                    settings.model,
                    system=CLAIMS_PROMPT if args.no_portal else PORTAL_PROMPT,
                    tools=CLAIM_TOOLS if args.no_portal else [*remote.tools, *CLAIM_TOOLS],
                    task=f"Investiga la entrega {task['delivery']} y da tu veredicto.",
                    run=desk.run if args.no_portal else either(remote, desk.run),
                    finish="report",
                    nudges=1,
                    max_steps=8,
                )
                runs += 1
                if not isinstance(done, AgentRun):
                    print(f"NO  {task['delivery']}: call failed ({done})")
                    continue
                proposed = [(p.claim.sku, p.claim.units) for p in desk.proposals]
                ok = proposed == expected
                right += ok
                claimed_on_their_way += task["delivery"] in ON_THEIR_WAY and bool(proposed)
                path = " > ".join(step.name for step in done.steps) or "-"
                print(
                    f"{'ok' if ok else 'NO':<3} {task['delivery']}: proposed {proposed or '-'}  "
                    f"expected {expected or '-'}  [{path}]",
                    flush=True,
                )
    print(
        f"\n{right}/{runs} right decisions; "
        f"{claimed_on_their_way} claims for units already on their way"
    )


if __name__ == "__main__":
    asyncio.run(main())
