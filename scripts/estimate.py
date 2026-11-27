"""Cost, load and capacity for a volume of delivery notes, out loud (lesson 12.3): what is
measured comes from a versioned run, and what is assumed is printed as an assumption.

    uv run python scripts/estimate.py [--notes 1000000] [--kind text] [--paid-seconds 2]
"""

import argparse
from decimal import Decimal
from pathlib import Path

from docket.cost import PRICES
from docket.estimate import (
    Load,
    Profile,
    in_flight,
    monthly_cost,
    peak_notes_per_second,
    servers_needed,
)
from docket.golden import parse_golden
from docket.metrics import spend_of
from docket.runs import RunRecord, results_of

ROOT = Path(__file__).parent.parent
RUN = ROOT / "evals" / "baseline-full.json"


def measured(kind: str) -> tuple[Profile, Decimal, RunRecord]:
    """The profile of one kind of note (or every kind) and the seconds per call, as measured."""
    cases = parse_golden((ROOT / "golden" / "cases.jsonl").read_text(encoding="utf-8"))
    kinds = {case.id: case.kind for case in cases}
    run = RunRecord.model_validate_json(RUN.read_text(encoding="utf-8"))
    results = [
        result
        for result in results_of(run, cases)
        if kind == "all" or kinds[result.case_id] == kind
    ]
    count = Decimal(len(results))
    spent = spend_of(results)
    seconds = Decimal(str(sum(result.seconds for result in results)))
    profile = Profile(
        calls=Decimal(spent.calls) / count,
        input_tokens=Decimal(spent.usage.input) / count,
        output_tokens=Decimal(spent.usage.output) / count,
    )
    return profile, seconds / Decimal(spent.calls), run


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--notes", type=int, default=1_000_000, help="notes a month (assumed)")
    parser.add_argument("--kind", default="text", help="text, photo... or all")
    parser.add_argument("--peak", type=Decimal, default=Decimal(3), help="busiest hour (assumed)")
    parser.add_argument(
        "--paid-seconds", type=Decimal, default=Decimal(2), help="per paid call (assumed)"
    )
    parser.add_argument(
        "--cached-share", type=Decimal, default=Decimal(0), help="input read from the cache"
    )
    args = parser.parse_args()
    profile, local_seconds, run = measured(args.kind)
    load = Load(args.notes, peak_factor=args.peak)
    print(f"measured ({args.kind}, {RUN.relative_to(ROOT)}, {run.config.text_model}):")
    print(
        f"  {profile.calls:.1f} calls, {profile.input_tokens:.0f} tokens in and "
        f"{profile.output_tokens:.0f} out per note; {local_seconds:.1f} s per call"
    )
    print(
        f"assumed: {load.notes_per_month:,} notes a month, {load.working_days} days of "
        f"{load.working_hours} h, peak x{load.peak_factor}"
    )
    notes = peak_notes_per_second(load)
    calls = notes * profile.calls
    print(f"\npeak: {notes:.1f} notes/s, {calls:.1f} calls/s\n")
    print("cost a month (the table's prices, 2026-11-26):")
    for name, pricing in PRICES.items():
        plain = monthly_cost(profile, load, pricing)
        line = f"  {name:<20} ${plain:>10,.0f}"
        if args.cached_share and plain:
            cached = monthly_cost(profile, load, pricing, args.cached_share)
            saved = 1 - cached / plain if plain else Decimal(0)
            line += f"   with {args.cached_share:.0%} cached ${cached:>9,.0f} (-{saved:.0%})"
        print(line)
    print("\ncapacity at the peak:")
    print(
        f"  paid, {args.paid_seconds} s per call (assumed): "
        f"{in_flight(calls, args.paid_seconds):.0f} calls in flight"
    )
    print(
        f"  local, {local_seconds:.1f} s per call (measured): "
        f"{servers_needed(calls, local_seconds)} servers like the course's, one call at a time"
    )


if __name__ == "__main__":
    main()
