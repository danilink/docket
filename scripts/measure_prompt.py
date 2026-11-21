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
from docket.extraction import Extractor, Repairer, repair_reading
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
        "--repairs", type=int, default=0, help="repairs of an invalid reply (the tool mode only)"
    )
    parser.add_argument(
        "--no-delimit", action="store_true", help="the document without <documento> tags (tool)"
    )
    parser.add_argument(
        "--catalog", action="store_true", help="only the SKUs of the bench's answers are valid"
    )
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
            extractor = LlmToolExtractor(
                client, settings.model, think=settings.think, delimit=not args.no_delimit
            )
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
    label += f" [{args.mode}{', not delimited' if args.no_delimit else ''}]"

    catalog = None
    if args.catalog:
        catalog = frozenset(line.sku for case in cases for line in case.expected.lines)
        label += " + catalog"
    repairer = extractor if isinstance(extractor, Repairer) and args.repairs > 0 else None
    if repairer is not None:
        label += f" + {args.repairs} repairs"
    grades: list[Grade | None] = []
    repaired: list[Grade] = []
    for run in range(1, args.runs + 1):
        for position, case in enumerate(cases, start=1):
            reply = await extractor(case.document)
            if not isinstance(reply, str):
                grades.append(None)
                print(f"run {run} {case.name}: call failed: {reply}", flush=True)
                continue
            reading, used = await repair_reading(
                repairer,
                position,
                case.document,
                reply,
                repairs=args.repairs,
                timeout=150,
                catalog=catalog,
            )
            item = grade(case.expected, reading)
            grades.append(item)
            if used:
                repaired.append(item)
            after = f" (after {used} repairs)" if used else ""
            print(f"run {run} {case.name:>20}: {describe(item)}{after}", flush=True)

    result = tally(grades)
    print(
        f"\n{label}: {result.correct}/{result.total} correct, {result.wrong} wrong, "
        f"{result.invalid} invalid, {result.failed} failed",
        file=sys.stderr,
    )
    if repaired:
        fixed = tally(repaired)
        print(
            f"  repaired {fixed.total}: {fixed.correct} correct, {fixed.wrong} wrong, "
            f"{fixed.invalid} still invalid",
            file=sys.stderr,
        )
    for difference, count in frequent_differences(grades).items():
        print(f"  {count:>3}  {difference}", file=sys.stderr)


if __name__ == "__main__":
    asyncio.run(main())
