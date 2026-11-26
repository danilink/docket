"""What the training data looks like, next to the evaluation (lesson 10.2 exercise).

Usage: uv run python scripts/training_report.py

For the frozen training/train.jsonl and training/validation.jsonl: how many examples each
phenomenon has, how close every set is to the golden dataset and to each other, and how many
texts are repeated. Validation comes from the same generator as training, so it is much closer
to it than the golden dataset is: it says whether the model learnt the generated notes, and only
the golden dataset says whether it can read real ones.
"""

import json
from collections import Counter
from pathlib import Path

from docket.golden import parse_golden
from docket.training_data import Closeness, closeness, repeated

ROOT = Path(__file__).parent.parent


def texts_of(name: str) -> tuple[list[str], Counter[str]]:
    rows = [json.loads(line) for line in (ROOT / "training" / f"{name}.jsonl").open()]
    return [row["messages"][1]["content"] for row in rows], Counter(
        row["phenomenon"] for row in rows
    )


def show(label: str, found: Closeness) -> None:
    print(f"{label:>32}: median {found.median:.2f}, p90 {found.p90:.2f}, max {found.highest:.2f}")


def main() -> None:
    train, train_count = texts_of("train")
    validation, validation_count = texts_of("validation")
    cases = parse_golden((ROOT / "golden" / "cases.jsonl").read_text(encoding="utf-8"))
    golden = [
        (ROOT / "golden" / case.file).read_text(encoding="utf-8")
        for case in cases
        if case.file.endswith(".txt")
    ]
    for phenomenon in sorted(train_count):
        print(
            f"{phenomenon:>16}: {train_count[phenomenon]:>3} train, "
            f"{validation_count[phenomenon]:>2} validation"
        )
    print(f"\nrepeated texts: {repeated(train)} in train, {repeated(validation)} in validation\n")
    show("train → golden", closeness(train, golden))
    show("validation → golden", closeness(validation, golden))
    show("validation → train", closeness(validation, train))
    show("golden → train", closeness(golden, train))


if __name__ == "__main__":
    main()
