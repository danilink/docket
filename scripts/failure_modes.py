"""How Docket fails, what stops each failure, and the tests that show it (lesson 12.5).

uv run python scripts/failure_modes.py
"""

import argparse
import subprocess
import sys
from pathlib import Path

from docket.failure_modes import FAILURE_MODES, missing_tests

ROOT = Path(__file__).parent.parent


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", action="store_true", help="run the tests behind the catalog")
    run = parser.parse_args().run
    modes = FAILURE_MODES.validate_json(
        (ROOT / "docs" / "failure-modes.json").read_text(encoding="utf-8")
    )
    missing = missing_tests(modes, ROOT)
    if missing:
        raise SystemExit("the catalog names tests that do not exist: " + ", ".join(missing))
    for mode in modes:
        print(f"{mode.failure} ({mode.lessons})")
        print(f"    {mode.guard}")
        for test in mode.tests:
            print(f"    test: {test.removeprefix('tests/')}")
        if mode.known_gap is not None:
            print(f"    KNOWN GAP: {mode.known_gap}")
            for test in mode.gap_tests:
                print(f"    gap test: {test.removeprefix('tests/')}")
    tests = [test for mode in modes for test in (*mode.tests, *mode.gap_tests)]
    gaps = sum(1 for mode in modes if mode.known_gap is not None)
    print(f"\n{len(modes)} failure modes, {gaps} known gaps, {len(tests)} tests behind them")
    if run:
        sys.stdout.flush()
        command = [sys.executable, "-m", "pytest", "-q", "--no-header", *tests]
        raise SystemExit(subprocess.run(command, cwd=ROOT, check=False).returncode)


if __name__ == "__main__":
    main()
