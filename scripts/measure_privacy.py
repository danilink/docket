"""The personal data detector against the bench of lesson 11.5: what it finds, misses and invents.

uv run python scripts/measure_privacy.py
"""

import json
from collections import Counter
from pathlib import Path

from docket.privacy import find_personal

BENCH = Path(__file__).parent.parent / "bench" / "personal.json"


def main() -> None:
    cases = json.loads(BENCH.read_text(encoding="utf-8"))
    found: Counter[str] = Counter()
    missed: Counter[str] = Counter()
    invented: Counter[str] = Counter()
    for case in cases:
        got = {(item.kind, item.text) for item in find_personal(case["document"])}
        expected = {(item["kind"], item["text"]) for item in case["expected"]}
        for kind, _ in got & expected:
            found[kind] += 1
        for kind, text in expected - got:
            missed[kind] += 1
            print(f"missed   {case['id']}: {kind} {text!r}")
        for kind, text in got - expected:
            invented[kind] += 1
            print(f"invented {case['id']}: {kind} {text!r}")
    print()
    for kind in sorted(found.keys() | missed.keys() | invented.keys()):
        total = found[kind] + missed[kind]
        print(f"{kind:>6}: found {found[kind]}/{total}, invented {invented[kind]}")
    total = sum(found.values()) + sum(missed.values())
    print(f"   all: found {sum(found.values())}/{total}, invented {sum(invented.values())}")


if __name__ == "__main__":
    main()
