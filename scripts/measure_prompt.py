"""Measures an extraction prompt against the real local model and a bench of expected answers.

Usage: uv run python scripts/measure_prompt.py                      # the prompt in llm.py
       uv run python scripts/measure_prompt.py --prompt-file new.txt --runs 5

It runs the extractor on every case of the bench (bench/delivery-notes.json), several times,
and grades each reply: correct, wrong (valid, with different data) or invalid. The documents
are data: they stay in Spanish.
"""

import argparse
import asyncio
import json
import sys
from pathlib import Path

import docket.llm as llm
from docket.batch import read_delivery_note
from docket.evaluation import (
    Correct,
    Grade,
    Invalid,
    Wrong,
    frequent_differences,
    grade,
    parse_cases,
    tally,
)
from docket.llm import Example, LlmExtractor, create_client
from docket.settings import Settings

BENCH = Path(__file__).parent.parent / "bench" / "delivery-notes.json"


def describe(item: Grade) -> str:
    match item:
        case Correct():
            return "correct"
        case Wrong():
            return "wrong: " + "; ".join(item.differences)
        case Invalid():
            return "invalid: " + "; ".join(item.errors)[:70]


async def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--prompt-file", type=Path, help="a candidate prompt instead of llm.py's")
    parser.add_argument("--runs", type=int, default=5)
    parser.add_argument("--bench", type=Path, default=BENCH)
    parser.add_argument(
        "--examples-file", type=Path, help="a JSON list of {document, reply} shown as turns"
    )
    parser.add_argument("--stop", action="append", default=[], help="a stop sequence (repeatable)")
    args = parser.parse_args()

    label = "llm.py"
    if args.prompt_file is not None:
        llm.EXTRACTION_PROMPT = args.prompt_file.read_text(encoding="utf-8").strip()
        label = str(args.prompt_file)

    cases = parse_cases(args.bench.read_text(encoding="utf-8"))
    settings = Settings()
    client = create_client(
        settings.model_url, settings.model_key.get_secret_value(), timeout=150, retries=0
    )
    examples = ()
    if args.examples_file is not None:
        raw = json.loads(args.examples_file.read_text(encoding="utf-8"))
        examples = tuple(Example(item["document"], item["reply"]) for item in raw)
        label += f" + {len(examples)} examples"
    if args.stop:
        label += f" + stop {args.stop}"
    extractor = LlmExtractor(
        client,
        settings.model,
        think=settings.think,
        examples=examples,
        stop_sequences=tuple(args.stop),
    )

    grades: list[Grade | None] = []
    for run in range(1, args.runs + 1):
        for position, case in enumerate(cases, start=1):
            reply = await extractor(case.document)
            if not isinstance(reply, str):
                grades.append(None)
                print(f"run {run} {case.name}: call failed: {reply}", flush=True)
                continue
            item = grade(case.expected, read_delivery_note(position, reply))
            grades.append(item)
            print(f"run {run} {case.name:>20}: {describe(item)}", flush=True)

    result = tally(grades)
    print(
        f"\n{label}: {result.correct}/{result.total} correct, {result.wrong} wrong, "
        f"{result.invalid} invalid, {result.failed} failed",
        file=sys.stderr,
    )
    for difference, count in frequent_differences(grades).items():
        print(f"  {count:>3}  {difference}", file=sys.stderr)


if __name__ == "__main__":
    asyncio.run(main())
