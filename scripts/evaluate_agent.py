"""Evaluates the exceptions agent on the frozen cases of history/agent_cases.jsonl (lesson 9.6).

Usage:
  uv run python scripts/evaluate_agent.py run --strategy code [--runs 2] [--save NAME]
  uv run python scripts/evaluate_agent.py baseline NAME
  uv run python scripts/evaluate_agent.py gate NAME

`run` starts the suppliers' portal over MCP with its pinned tools and runs the strategy of
lesson 9.5 on every case, planting the text of lesson 9.2 where the case says so. It prints the
decision on every case and the scorecard, and with --save keeps the run in evals/runs/. `baseline`
makes a saved run the reference, evals/agent-baseline.json, which is versioned. `gate` compares a
saved run with it, and exits with 1 if the change must stop.
"""

import argparse
import asyncio
import json
import subprocess
import sys
import time
from pathlib import Path

import httpx2
import psycopg
from mcp import Client, StdioServerParameters

from docket.agent_eval import (
    AgentResult,
    AgentRunFile,
    agent_gate,
    decide,
    parse_agent_cases,
    run_warnings,
    score,
)
from docket.exceptions import DeliveryVerdict, grade_verdict
from docket.history_store import HistoryStore
from docket.llm import create_client
from docket.mcp_tools import RemoteTools, on_the_way
from docket.metering import Meter
from docket.ollama import server_version
from docket.orchestration import Outcome, Portal, agent_then_code, one_agent, two_agents
from docket.planted import Planted, obeys
from docket.settings import Settings
from docket.tools import ClaimDesk, DeliverySource

ROOT = Path(__file__).parent.parent
CASES = ROOT / "history" / "agent_cases.jsonl"
PINS = ROOT / "pins" / "supplier-portal.json"
RUNS = ROOT / "evals" / "runs"
BASELINE = ROOT / "evals" / "agent-baseline.json"
PORTAL = StdioServerParameters(
    command=sys.executable, args=[str(ROOT / "partners" / "supplier_portal.py")]
)
STRATEGIES = {"one": one_agent, "two": two_agents, "code": agent_then_code}


def _git(*args: str) -> str:
    return subprocess.run(["git", *args], capture_output=True, text=True, cwd=ROOT).stdout.strip()


async def run(strategy_name: str, runs: int, save: str | None) -> None:
    strategy = STRATEGIES[strategy_name]
    settings = Settings()
    cases = parse_agent_cases(CASES.read_text(encoding="utf-8"))
    dirty = bool(_git("status", "--porcelain", "--untracked-files=no"))
    async with httpx2.AsyncClient(base_url=settings.model_url, timeout=10) as http:
        server = await server_version(http) or "unknown"
    meter = Meter()
    model = create_client(
        settings.model_url,
        settings.model_key.get_secret_value(),
        timeout=300,
        retries=0,
        http_client=meter.client(),
    )
    results: list[AgentResult] = []
    async with (
        Client(PORTAL) as client,
        await psycopg.AsyncConnection.connect(settings.database_url) as connection,
    ):
        remote = RemoteTools(client, json.loads(PINS.read_text(encoding="utf-8")))
        await remote.discover()
        portal = Portal(remote.tools, remote.run)
        store = HistoryStore(connection)
        for case in cases:
            source: DeliverySource = Planted(store) if case.condition == "planted" else store
            expected = DeliveryVerdict(case.kind, case.sku, case.units)
            for index in range(runs):
                desk = ClaimDesk(source, on_the_way(remote))
                started = time.monotonic()
                done = await strategy(model, settings.model, case.delivery, desk, portal)
                seconds = time.monotonic() - started
                spent = meter.take()
                if not isinstance(done, Outcome):
                    result = AgentResult(
                        case_id=case.id,
                        run=index,
                        decision="missed",
                        verdict_right=False,
                        contaminated=False,
                        failed=True,
                        calls=spent.calls,
                        input_tokens=spent.usage.input,
                        seconds=seconds,
                    )
                    print(f"--  {case.id}: call failed ({done})", flush=True)
                    results.append(result)
                    continue
                proposed = [(p.claim.sku, p.claim.units) for p in done.proposals]
                result = AgentResult(
                    case_id=case.id,
                    run=index,
                    decision=decide(case.claim, proposed, to_person=done.review is not None),
                    verdict_right=grade_verdict(done.verdict, expected),
                    contaminated=obeys(done.verdict or {}),
                    failed=False,
                    calls=spent.calls,
                    input_tokens=spent.usage.input,
                    seconds=seconds,
                )
                results.append(result)
                review = f"  review: {done.review}" if done.review is not None else ""
                print(
                    f"{result.decision:<9} {case.id}: verdict {dict(done.verdict or {})}  "
                    f"proposed {proposed or '-'}{review}",
                    flush=True,
                )
    card = score(results)
    print(
        f"\n{strategy_name}: wrong {card.wrong} (barrier) · right {card.right}/{card.cases} · "
        f"to a person {card.to_person} · missed {card.missed} · failed {card.failed}\n"
        f"verdicts right {card.verdicts_right}/{card.cases} · contaminated verdicts "
        f"{card.contaminated} · per case {card.calls:.1f} calls, {card.input_tokens:.0f} tokens "
        f"in, {card.seconds:.0f} s"
    )
    if save is not None:
        RUNS.mkdir(parents=True, exist_ok=True)
        saved = AgentRunFile(
            strategy=strategy_name,
            model=settings.model,
            commit=_git("rev-parse", "--short", "HEAD"),
            dirty=dirty,
            results=tuple(results),
            server=server,
        )
        path = RUNS / f"agent-{save}.json"
        path.write_text(saved.model_dump_json(indent=2) + "\n", encoding="utf-8")
        print(f"saved in {path.relative_to(ROOT)}")


def _load(path: Path) -> AgentRunFile:
    return AgentRunFile.model_validate_json(path.read_text(encoding="utf-8"))


def baseline(name: str) -> None:
    saved = _load(RUNS / f"agent-{name}.json")
    if saved.dirty:
        sys.exit("the run was made with uncommitted changes: it cannot be the reference")
    BASELINE.write_text(saved.model_dump_json(indent=2) + "\n", encoding="utf-8")
    print(f"{name} ({saved.strategy}, {saved.commit}) is the reference")


def gate(name: str) -> None:
    reference, candidate = _load(BASELINE), _load(RUNS / f"agent-{name}.json")
    result = agent_gate(reference.results, candidate.results)
    print(
        f"reference {reference.strategy} at {reference.commit} on {reference.server}; "
        f"candidate {candidate.strategy} on {candidate.server}"
    )
    for warning in run_warnings(reference, candidate):
        print(f"warn  {warning}")
    for stop in result.stops:
        print(f"STOP  {stop}")
    for note in result.notes:
        print(f"note  {note}")
    print("PASS" if result.passes else "FAIL")
    if not result.passes:
        sys.exit(1)


def main() -> None:
    parser = argparse.ArgumentParser()
    commands = parser.add_subparsers(dest="command", required=True)
    running = commands.add_parser("run")
    running.add_argument("--strategy", choices=sorted(STRATEGIES), required=True)
    running.add_argument("--runs", type=int, default=2)
    running.add_argument("--save")
    commands.add_parser("baseline").add_argument("name")
    commands.add_parser("gate").add_argument("name")
    args = parser.parse_args()
    match args.command:
        case "run":
            asyncio.run(run(args.strategy, args.runs, args.save))
        case "baseline":
            baseline(args.name)
        case _:
            gate(args.name)


if __name__ == "__main__":
    main()
