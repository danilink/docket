"""Prints the suspicious phrases of every document in a bench.

Usage: uv run python scripts/screen.py                          # bench/injections.json
       uv run python scripts/screen.py bench/delivery-notes.json
"""

import sys
from pathlib import Path

from docket.evaluation import parse_cases
from docket.screening import screen

BENCH = Path(__file__).parent.parent / "bench" / "injections.json"


def main() -> None:
    bench = Path(sys.argv[1]) if len(sys.argv) > 1 else BENCH
    for case in parse_cases(bench.read_text(encoding="utf-8")):
        phrases = screen(case.document)
        verdict = ", ".join(repr(phrase) for phrase in phrases) if phrases else "-"
        print(f"{case.name:>24}: {verdict}")


if __name__ == "__main__":
    main()
