"""Two windows of the check log, side by side, and what moved between them (lesson 11.2).

    uv run python scripts/watch.py runs/week-1.jsonl runs/week-2.jsonl [--truth]

With --truth, it also reads the files `scripts/traffic.py` writes next to each log, with the
right reading of every note: what production does not have, to check what the monitor said.
"""

import argparse
import json
from pathlib import Path

from docket.monitoring import Window, changes, parse_records, summarize


def show(name: str, window: Window) -> None:
    rates = ", ".join(
        f"{decision} {rate.hits} ({rate.rate:.0%})" for decision, rate in window.decisions.items()
    )
    reasons = ", ".join(f"{kind} {rate.hits}" for kind, rate in window.reasons.items()) or "-"
    print(
        f"{name}: {window.notes} notes, {', '.join(window.models)}, {window.median_seconds:.1f} s"
    )
    print(f"    {rates}")
    print(f"    reasons: {reasons}")
    print(f"    accepted with a surplus: {window.surplus.hits} ({window.surplus.rate:.0%})")


def truth(log: Path) -> str:
    rows = [json.loads(line) for line in log.with_suffix(".truth.jsonl").read_text().splitlines()]
    right = sum(1 for row in rows if row["right"])
    silent = sum(1 for row in rows if row["silent"])
    return f"right {right}/{len(rows)}, silent errors {silent}"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("before", type=Path)
    parser.add_argument("after", type=Path)
    parser.add_argument("--truth", action="store_true", help="what only a course has")
    args = parser.parse_args()
    before = summarize(parse_records(args.before.read_text(encoding="utf-8").splitlines()))
    after = summarize(parse_records(args.after.read_text(encoding="utf-8").splitlines()))
    show("before", before)
    show("after ", after)
    print()
    found = changes(before, after)
    for change in found:
        print(f"changed: {change.what}")
    print("SOMETHING MOVED: a person looks" if found else "nothing moved beyond noise")
    if args.truth:
        print(f"\ntruth before: {truth(args.before)}\ntruth after:  {truth(args.after)}")


if __name__ == "__main__":
    main()
