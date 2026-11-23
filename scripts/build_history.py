"""Generates the purchase history once and freezes it in history/history.json (lesson 8.1).

Usage: uv run python scripts/build_history.py

It refuses to run again: the history is frozen, like the golden dataset, so that the answer to
every question about it stays the same. --force rebuilds it on purpose.
"""

import argparse
from pathlib import Path

from docket.catalog import parse_catalog
from docket.history import generate_history, problems

ROOT = Path(__file__).parent.parent
TARGET = ROOT / "history" / "history.json"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--force", action="store_true", help="rebuild the frozen history")
    args = parser.parse_args()
    if TARGET.exists() and not args.force:
        parser.error("the history exists and is frozen; use --force to rebuild it")
    items = parse_catalog((ROOT / "catalog" / "items.jsonl").read_text(encoding="utf-8"))
    history = generate_history(
        2026, 2026, [item.sku for item in items], {item.sku: item.description for item in items}
    )
    found = problems(history)
    if found:
        raise SystemExit("problems: " + "; ".join(found))
    TARGET.parent.mkdir(exist_ok=True)
    TARGET.write_text(history.model_dump_json(indent=1) + "\n", encoding="utf-8")
    print(
        f"{len(history.orders)} orders, {len(history.deliveries)} delivery notes, "
        f"{len(history.incidents)} incidents -> {TARGET.relative_to(ROOT)}"
    )


if __name__ == "__main__":
    main()
