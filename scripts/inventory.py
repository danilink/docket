"""Where Docket keeps personal data on disk: every store, scanned with the detector of lesson 11.5.

uv run python scripts/inventory.py
"""

import json
from collections import Counter
from collections.abc import Iterator
from pathlib import Path
from typing import cast

from docket.privacy import find_personal

ROOT = Path(__file__).parent.parent

STORES = (
    ("pending queue", "runs/pending*.jsonl"),
    ("check log", "runs/week-*.jsonl"),
    ("check log", "runs/live.jsonl"),
    ("shadow log", "runs/shadow.jsonl"),
    ("claims", "runs/claims/*"),
    ("eval runs", "evals/runs/*.json"),
    ("model readings", "models/*/golden-readings.jsonl"),
    ("training data", "training/*.jsonl"),
    ("golden dataset", "golden/files/text/*.txt"),
    ("history", "history/*.json*"),
)


def strings_in(value: object) -> Iterator[str]:
    """Every string inside a JSON value: a document inside a record is scanned as text, with
    its line breaks, not as the escaped line of a file."""
    if isinstance(value, str):
        yield value
    elif isinstance(value, list):
        for item in cast(list[object], value):
            yield from strings_in(item)
    elif isinstance(value, dict):
        for item in cast(dict[str, object], value).values():
            yield from strings_in(item)


def texts_of(path: Path) -> Iterator[str]:
    content = path.read_text(encoding="utf-8")
    if path.suffix == ".jsonl":
        for line in content.splitlines():
            if line.strip():
                yield from strings_in(json.loads(line))
    elif path.suffix == ".json":
        yield from strings_in(json.loads(content))
    else:
        yield content


def main() -> None:
    for store, pattern in STORES:
        files = sorted(path for path in ROOT.glob(pattern) if path.is_file())
        kinds: Counter[str] = Counter()
        for path in files:
            for text in texts_of(path):
                kinds.update(item.kind for item in find_personal(text))
        found = ", ".join(f"{kind} {count}" for kind, count in sorted(kinds.items())) or "-"
        print(f"{store:>15}  {pattern:<32} {len(files):>4} files  {found}")


if __name__ == "__main__":
    main()
