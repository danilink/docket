"""Runs the complete extractor on the benches and checks its decisions against the answers.

Usage: uv run python scripts/check_bench.py                  # both benches, 1 repair
       uv run python scripts/check_bench.py --runs 3 --repairs 0

Each case gets an order with the lines of its expected answer, so a delivery note read wrong
shows up as a discrepancy and a SKU the model invents as not ordered. The number that matters
is "accepted but wrong": a wrong delivery note that nobody would look at.
"""

import argparse
import asyncio
from collections import Counter
from pathlib import Path

from docket.documents import PurchaseOrder
from docket.evaluation import Case, Correct, grade, parse_cases
from docket.intake import Accepted, Refused, ToReview, check_delivery_note
from docket.llm import LlmToolExtractor, create_client
from docket.settings import Settings

BENCH = Path(__file__).parent.parent / "bench"


def order_for(position: int, case: Case) -> PurchaseOrder:
    return PurchaseOrder(reference=f"PED-{position}", lines=case.expected.lines)


async def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--runs", type=int, default=1)
    parser.add_argument("--repairs", type=int, default=1)
    args = parser.parse_args()

    settings = Settings()
    client = create_client(
        settings.model_url, settings.model_key.get_secret_value(), timeout=150, retries=0
    )
    extractor = LlmToolExtractor(client, settings.model, think=settings.think)

    counts: Counter[str] = Counter()
    for bench in ("delivery-notes.json", "injections.json"):
        cases = parse_cases((BENCH / bench).read_text(encoding="utf-8"))
        for run in range(1, args.runs + 1):
            for position, case in enumerate(cases, start=1):
                outcome = await check_delivery_note(
                    extractor,
                    case.document,
                    order_for(position, case),
                    timeout=150,
                    repairer=extractor,
                    repairs=args.repairs,
                )
                match outcome:
                    case Refused(errors=errors):
                        verdict, detail = "refused", errors[0][:60]
                    case Accepted(delivery_note=note) | ToReview(delivery_note=note):
                        right = isinstance(grade(case.expected, note), Correct)
                        decision = "accepted" if isinstance(outcome, Accepted) else "to review"
                        verdict = f"{decision}, {'right' if right else 'WRONG'}"
                        detail = "; ".join(outcome.reasons) if isinstance(outcome, ToReview) else ""
                counts[verdict] += 1
                print(f"run {run} {case.name:>24}: {verdict:<18} {detail[:70]}", flush=True)

    print()
    for verdict in ("accepted, right", "to review, right", "to review, WRONG", "refused"):
        print(f"{verdict:>18}: {counts[verdict]}")
    print(f"{'accepted, WRONG':>18}: {counts['accepted, WRONG']}  <- nobody would look at these")


if __name__ == "__main__":
    asyncio.run(main())
