"""Drafts claim letters with the model and checks them in code (lesson 5.4).

Usage: uv run python scripts/draft_letters.py --runs 3

For each credit note of bench/letters.json, the writer drafts a letter; the code checks say
whether it invented an amount or missed a SKU. The letter goes out to a supplier: a letter with
a problem is not sent.
"""

import argparse
import asyncio
from pathlib import Path

from docket.documents import Sku
from docket.letters import CreditNoteFacts, facts, letter_problems, parse_letters
from docket.llm import LetterWriter, Rejected, Unavailable, create_client
from docket.settings import Settings

BENCH = Path(__file__).parent.parent / "bench" / "letters.json"
CATALOG = frozenset({Sku("screw-m6"), Sku("washer-8"), Sku("nut-m6"), Sku("bracket-l")})
"""The SKUs Docket knows: those of the bench."""


async def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--runs", type=int, default=1)
    args = parser.parse_args()

    settings = Settings()
    client = create_client(
        settings.model_url, settings.model_key.get_secret_value(), timeout=300, retries=0
    )
    writer = LetterWriter(client, settings.model, think=settings.think)
    notes: dict[str, CreditNoteFacts] = {}
    for labelled in parse_letters(BENCH.read_text(encoding="utf-8")):
        notes.setdefault(labelled.credit_note.model_dump_json(), labelled.credit_note)

    clean = total = 0
    for run in range(1, args.runs + 1):
        for number, note_facts in enumerate(notes.values(), start=1):
            note = note_facts.to_credit_note()
            letter = await writer(facts(note))
            if isinstance(letter, Unavailable | Rejected):
                print(f"run {run} note {number}: call failed: {letter}")
                continue
            problems = letter_problems(letter, note, CATALOG)
            total += 1
            clean += not problems
            print(f"--- run {run}, credit note {number}: {'; '.join(problems) or 'no problems'}")
            print(letter, flush=True)
    print(f"\n{clean}/{total} letters without problems")


if __name__ == "__main__":
    asyncio.run(main())
