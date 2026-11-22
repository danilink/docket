"""Measures the letter judge against letters a person labelled (lesson 5.4).

Usage: uv run python scripts/measure_judge.py
       uv run python scripts/measure_judge.py --runs 3

Each letter of bench/letters.json goes through the code checks and the judge. The judge's
verdict is crossed with the person's: the cell that matters is "judge passes, person fails",
bad letters the judge would let out.
"""

import argparse
import asyncio
from collections import Counter
from pathlib import Path

import httpx2

from docket.documents import Sku
from docket.letters import facts, judge_quality, letter_problems, parse_letters, usable
from docket.llm import Rejected, Unavailable
from docket.ollama import OllamaLetterJudge
from docket.settings import Settings

BENCH = Path(__file__).parent.parent / "bench" / "letters.json"
CATALOG = frozenset({Sku("screw-m6"), Sku("washer-8"), Sku("nut-m6"), Sku("bracket-l")})
"""The SKUs Docket knows: those of the bench."""


async def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--runs", type=int, default=1)
    args = parser.parse_args()

    settings = Settings()
    client = httpx2.AsyncClient(base_url=settings.model_url, timeout=300)
    judge = OllamaLetterJudge(client, settings.model)
    letters = parse_letters(BENCH.read_text(encoding="utf-8"))

    table: Counter[str] = Counter()
    verdicts: list[tuple[bool, bool]] = []
    for run in range(1, args.runs + 1):
        for labelled in letters:
            note = labelled.credit_note.to_credit_note()
            problems = letter_problems(labelled.letter, note, CATALOG)
            verdict = await judge(facts(note), labelled.letter)
            if isinstance(verdict, Unavailable | Rejected):
                print(f"run {run} {labelled.name}: call failed: {verdict}")
                continue
            verdicts.append((verdict.passes, labelled.judge_passes))
            judge_word = "passes" if verdict.passes else "fails"
            person_word = "passes" if labelled.judge_passes else "fails"
            table[f"judge {judge_word}, person {person_word}"] += 1
            agreement = "" if verdict.passes == labelled.judge_passes else "  <- disagrees"
            code = "; ".join(problems) or "-"
            print(
                f"run {run} {labelled.name:>17}: code [{code}]  judge {judge_word}"
                f"{': ' + verdict.reason[:40] if verdict.reason else ''}{agreement}",
                flush=True,
            )
    print()
    for cell in (
        "judge passes, person passes",
        "judge passes, person fails",
        "judge fails, person passes",
        "judge fails, person fails",
    ):
        print(f"{cell:>28}: {table[cell]}")
    quality = judge_quality(verdicts)
    constant = max(quality.person_passes, quality.total - quality.person_passes)
    print(
        f"\nagrees {quality.agree}/{quality.total} (a constant judge: {constant}/{quality.total}); "
        f"bad letters let out {quality.false_passes}; usable: {'yes' if usable(quality) else 'no'}"
    )


if __name__ == "__main__":
    asyncio.run(main())
