"""Prints what the golden dataset holds: how many cases of each kind and with each tag.

Usage: uv run python scripts/golden_stats.py
"""

from collections import Counter
from pathlib import Path

from docket.golden import parse_golden, problems

GOLDEN = Path(__file__).parent.parent / "golden"


def main() -> None:
    cases = parse_golden((GOLDEN / "cases.jsonl").read_text(encoding="utf-8"))
    print(f"{len(cases)} cases; problems: {list(problems(cases, GOLDEN)) or 'none'}")
    print("by kind:", dict(Counter(case.kind for case in cases)))
    tags: Counter[str] = Counter()
    for case in cases:
        tags.update(case.tags)
    print("by tag: ", dict(tags.most_common()))
    print("must be reviewed:", sum(case.must_review for case in cases))


if __name__ == "__main__":
    main()
