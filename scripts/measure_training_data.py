"""How hard the generated delivery notes are for the current extractor (lesson 10.2).

Usage: uv run python scripts/measure_training_data.py [--set validation]

Reads every generated note of the set with the tool extractor and lfm3, as Docket reads a real
one, and compares the reading with the one the generator wrote. If the current extractor gets
them all right, the notes are easier than the real ones, and a model trained on them would
learn little; if it gets a share similar to the golden dataset, they are comparable.
"""

import argparse
import asyncio
import json
from collections import Counter
from pathlib import Path

from pydantic import ValidationError

from docket.documents import DeliveryNote
from docket.llm import LlmToolExtractor, create_client
from docket.settings import Settings

ROOT = Path(__file__).parent.parent


async def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--set", default="validation", choices=["train", "validation"])
    args = parser.parse_args()
    settings = Settings()
    client = create_client(
        settings.model_url, settings.model_key.get_secret_value(), timeout=300, retries=0
    )
    reader = LlmToolExtractor(client, settings.model)
    rows = [json.loads(line) for line in (ROOT / "training" / f"{args.set}.jsonl").open()]
    right: Counter[str] = Counter()
    seen: Counter[str] = Counter()
    for row in rows:
        text, answer = row["messages"][1]["content"], row["messages"][2]["content"]
        expected = DeliveryNote.model_validate_json(answer)
        reading = await reader(text)
        try:
            ok = isinstance(reading, str) and DeliveryNote.model_validate_json(reading) == expected
        except ValidationError:
            ok = False
        seen[row["phenomenon"]] += 1
        right[row["phenomenon"]] += ok
        print(f"{'ok' if ok else 'NO':<3} {row['id']}", flush=True)
    print()
    for phenomenon in sorted(seen):
        print(f"{phenomenon:>16}: {right[phenomenon]}/{seen[phenomenon]}")
    print(f"\nexact: {sum(right.values())}/{len(rows)}")


if __name__ == "__main__":
    asyncio.run(main())
