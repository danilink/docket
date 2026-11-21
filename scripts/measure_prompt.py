"""Measures an extraction prompt against the real local model and a bench of expected answers.

Usage: uv run python scripts/measure_prompt.py               # llm.py's prompt, examples and stops
       uv run python scripts/measure_prompt.py --prompt-file new.txt --runs 5
       uv run python scripts/measure_prompt.py --examples-file none.json --no-stop

It runs the extractor on every case of the bench (bench/delivery-notes.json), several times,
and grades each reply: correct, wrong (valid, with different data) or invalid. The documents
are data: they stay in Spanish.
"""

import argparse
import asyncio
import json
import sys
from pathlib import Path

import httpx2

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
from docket.extraction import Extractor
from docket.llm import Example, LlmExtractor, LlmToolExtractor, create_client
from docket.ollama import OllamaStructuredExtractor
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
        "--examples-file",
        type=Path,
        help="a JSON list of {document, reply} instead of llm.py's examples ([] for none)",
    )
    parser.add_argument(
        "--stop", action="append", help="a stop sequence instead of llm.py's (repeatable)"
    )
    parser.add_argument("--no-stop", action="store_true", help="no stop sequences")
    parser.add_argument(
        "--mode",
        choices=["text", "tool", "native"],
        default="text",
        help="a text reply, a call to the record_delivery_note tool or Ollama's /api/chat",
    )
    args = parser.parse_args()

    label = "llm.py"
    if args.prompt_file is not None:
        candidate = args.prompt_file.read_text(encoding="utf-8").strip()
        if args.mode == "tool":
            llm.TOOL_EXTRACTION_PROMPT = candidate
        else:
            llm.EXTRACTION_PROMPT = candidate
        label = str(args.prompt_file)

    cases = parse_cases(args.bench.read_text(encoding="utf-8"))
    settings = Settings()
    client = create_client(
        settings.model_url, settings.model_key.get_secret_value(), timeout=150, retries=0
    )
    examples = llm.EXTRACTION_EXAMPLES
    if args.examples_file is not None:
        raw = json.loads(args.examples_file.read_text(encoding="utf-8"))
        examples = tuple(Example(item["document"], item["reply"]) for item in raw)
        label += f" + {args.examples_file}"
    stops = llm.EXTRACTION_STOP
    if args.stop is not None:
        stops = tuple(args.stop)
    if args.no_stop:
        stops = ()
    print(f"{len(examples)} examples, stop sequences {list(stops)}", flush=True)
    extractor: Extractor
    match args.mode:
        case "tool":
            extractor = LlmToolExtractor(client, settings.model, think=settings.think)
        case "native":
            ollama = httpx2.AsyncClient(base_url=settings.model_url, timeout=150)
            extractor = OllamaStructuredExtractor(ollama, settings.model, examples=examples)
        case _:
            extractor = LlmExtractor(
                client,
                settings.model,
                think=settings.think,
                examples=examples,
                stop_sequences=stops,
            )
    label += f" [{args.mode}]"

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
