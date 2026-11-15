"""Generates delivery_notes.jsonl: 10,000 delivery notes, one per line, some invalid.

Usage: uv run python scripts/generate_batch.py
"""

import json
from pathlib import Path

SKUS = ("screw-m6", "washer-8", "nut-m6")


def delivery_note(number: int) -> str:
    if number % 2500 == 0:
        return f'{{"reference": "ALB-{number}", "lines": ['  # JSON cortado

    lines: list[dict[str, object]] = [
        {"sku": sku, "quantity": (number * (position + 1)) % 60}
        for position, sku in enumerate(SKUS)
    ]
    if number % 1000 == 0:
        lines[1] = {**lines[1], "quantity": "muchas"}  # a quantity that is not a number
    return json.dumps({"reference": f"alb-{number}", "lines": lines})


def main() -> None:
    content = "\n".join(delivery_note(number) for number in range(1, 10_001))
    Path("delivery_notes.jsonl").write_text(content + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
