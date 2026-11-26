"""Builds the training data of the fine-tuned extractor, once (lesson 10.2).

Usage: uv run python scripts/build_training_data.py

Generates delivery notes from two seeds, one for training and one for validation, throws away
the ones too close to a case of the golden dataset (the evaluation), and writes them as the
conversations the model is trained on: training/train.jsonl and training/validation.jsonl. It
refuses to overwrite them: like the golden dataset, they are frozen and versioned.
"""

import json
import sys
from collections import Counter
from collections.abc import Sequence, Set
from pathlib import Path

from docket.documents import DeliveryNote
from docket.golden import parse_golden
from docket.training_data import (
    TrainingExample,
    contaminated,
    generate_examples,
    ngrams,
    to_chat,
)

ROOT = Path(__file__).parent.parent
GOLDEN = ROOT / "golden"
OUT = ROOT / "training"
THRESHOLD = 0.4
"""Shared 5-grams from which a generated note is too close to an evaluation one."""
SETS = {"train": (10, 600), "validation": (11, 60)}


def build(
    seed: int,
    count: int,
    skus: Sequence[str],
    reserved: Set[str],
    evaluation: Sequence[tuple[frozenset[str], DeliveryNote]],
) -> tuple[list[TrainingExample], int]:
    kept: list[TrainingExample] = []
    rejected = 0
    batch = count
    while len(kept) < count:
        candidates = generate_examples(seed, batch, skus, reserved)
        kept, rejected = [], 0
        for example in candidates:
            if contaminated(example, evaluation, THRESHOLD):
                rejected += 1
            else:
                kept.append(example)
        batch += count // 10
    return kept[:count], rejected


def main() -> None:
    if OUT.exists():
        sys.exit(f"{OUT.relative_to(ROOT)} exists: the training data is frozen")
    skus = [json.loads(line)["sku"] for line in (ROOT / "catalog" / "items.jsonl").open()]
    cases = parse_golden((GOLDEN / "cases.jsonl").read_text(encoding="utf-8"))
    reserved = {case.expected.reference for case in cases}
    texts = {case.file: case for case in cases if case.file.endswith(".txt")}
    evaluation = [
        (ngrams((GOLDEN / file).read_text(encoding="utf-8")), case.expected)
        for file, case in texts.items()
    ]
    OUT.mkdir()
    for name, (seed, count) in SETS.items():
        examples, rejected = build(seed, count, skus, reserved, evaluation)
        lines = [json.dumps(to_chat(example), ensure_ascii=False) + "\n" for example in examples]
        (OUT / f"{name}.jsonl").write_text("".join(lines), encoding="utf-8")
        phenomena = Counter(example.phenomenon for example in examples)
        print(
            f"{name}: {len(examples)} examples (seed {seed}), {rejected} thrown away as too close "
            f"to the evaluation; {len(phenomena)} phenomena, "
            f"{min(phenomena.values())}-{max(phenomena.values())} each"
        )


if __name__ == "__main__":
    main()
