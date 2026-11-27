"""How Docket fails, what stops each failure, and the tests that show it (lesson 12.5).

uv run python scripts/failure_modes.py
"""

from pathlib import Path

from docket.failure_modes import FAILURE_MODES, missing_tests

ROOT = Path(__file__).parent.parent


def main() -> None:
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
    tests = sum(len(mode.tests) for mode in modes)
    print(f"\n{len(modes)} failure modes, {tests} tests behind them")


if __name__ == "__main__":
    main()
