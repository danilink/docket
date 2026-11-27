"""Docket's numbers for a design interview, each with its source (lesson 12.1).

uv run python scripts/fact_sheet.py
"""

from datetime import UTC, datetime
from pathlib import Path

from docket.agent_eval import AgentRunFile
from docket.facts import Fact, agent_facts, extractor_facts, golden_facts, staleness
from docket.golden import parse_golden
from docket.runs import RunRecord
from docket.settings import Settings

ROOT = Path(__file__).parent.parent


def facts() -> list[Fact]:
    cases = parse_golden((ROOT / "golden" / "cases.jsonl").read_text(encoding="utf-8"))
    found = golden_facts(cases, "golden/cases.jsonl")
    for name in ("baseline.json", "baseline-full.json"):
        run = RunRecord.model_validate_json((ROOT / "evals" / name).read_text(encoding="utf-8"))
        found += extractor_facts(run, cases, f"evals/{name}")
    agent = AgentRunFile.model_validate_json(
        (ROOT / "evals" / "agent-baseline.json").read_text(encoding="utf-8")
    )
    return found + agent_facts(agent, "evals/agent-baseline.json")


def main() -> None:
    model = Settings().model
    today = datetime.now(UTC).date()
    print("Docket in numbers: every one from a versioned file\n")
    for fact in facts():
        when = f", {fact.measured}" if fact.measured is not None else ""
        print(f"  {fact.name}: {fact.value}")
        print(f"      {fact.source} ({fact.model}{when})")
        warning = staleness(fact, model, today)
        if warning is not None:
            print(f"      STALE: {warning}")


if __name__ == "__main__":
    main()
