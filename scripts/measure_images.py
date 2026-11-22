"""Measures the vision model on the image bench: the text bench, rendered and degraded.

Usage: uv run python scripts/measure_images.py --variant scan
       uv run python scripts/measure_images.py --variant photo --runs 3 --max-width 450

Each case of bench/delivery-notes.json is rendered, degraded with the variant (seeded with its
position, so it is the same image every time), saved to images/<variant>/ to look at, read by
the vision model and graded against the case's answer. It also counts how often the model
called the tool instead of answering with text.
"""

import argparse
import asyncio
import sys
from collections import Counter
from pathlib import Path

import httpx2

from docket.batch import read_delivery_note
from docket.distortion import VARIANTS
from docket.evaluation import Correct, Grade, Invalid, Wrong, grade, parse_cases, tally
from docket.images import (
    fit_width,
    handwriting_font,
    render_handwritten,
    render_text,
    system_font,
)
from docket.llm import (
    DELIVERY_NOTE_TOOL,
    LlmToolExtractor,
    Rejected,
    Unavailable,
    create_client,
    tool_input_of,
)
from docket.ollama import OllamaStructuredExtractor
from docket.preprocess import PREPROCESSORS, apply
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
    parser.add_argument("--variant", choices=sorted(VARIANTS), default="clean")
    parser.add_argument(
        "--render", choices=["clean", "hand"], default="clean", help="typed or handwritten"
    )
    parser.add_argument("--runs", type=int, default=1)
    parser.add_argument("--max-width", type=int, help="scale every image down to this width")
    parser.add_argument(
        "--prep", default="", help="fixes to apply before reading, comma-separated, in order"
    )
    parser.add_argument(
        "--mode",
        choices=["tool", "native"],
        default="tool",
        help="the delivery note tool, or Ollama's schema-constrained /api/chat",
    )
    args = parser.parse_args()

    settings = Settings()
    client = create_client(
        settings.model_url, settings.model_key.get_secret_value(), timeout=300, retries=0
    )
    extractor = LlmToolExtractor(client, settings.vision_model)
    native = OllamaStructuredExtractor(
        httpx2.AsyncClient(base_url=settings.model_url, timeout=300), settings.vision_model
    )
    distort = VARIANTS[args.variant]
    prep = [name for name in args.prep.split(",") if name]
    unknown = [name for name in prep if name not in PREPROCESSORS]
    if unknown:
        parser.error(f"unknown fixes {unknown}; known: {sorted(PREPROCESSORS)}")
    font = system_font()
    hand = handwriting_font() if args.render == "hand" else font
    out = Path("images") / "-".join(
        [*(["hand"] if args.render == "hand" else []), args.variant, *prep]
    )
    out.mkdir(parents=True, exist_ok=True)

    grades: list[Grade | None] = []
    calls: Counter[str] = Counter()
    cases = parse_cases(BENCH.read_text(encoding="utf-8"))
    for run in range(1, args.runs + 1):
        for position, case in enumerate(cases, start=1):
            page = (
                render_handwritten(case.document, hand, position)
                if args.render == "hand"
                else render_text(case.document, font)
            )
            image = distort(page, position)
            image = apply(image, prep)
            if args.max_width is not None:
                image = fit_width(image, args.max_width)
            suffix = ".jpg" if image.media_type == "image/jpeg" else ".png"
            (out / f"{case.name}{suffix}").write_bytes(image.data)
            if args.mode == "native":
                reply = await native.read_image(image)
                calls["constrained"] += 1
            else:
                message = await extractor.ask_image(image)
                if isinstance(message, Unavailable | Rejected):
                    reply = message
                else:
                    called = any(block.type == "tool_use" for block in message.content)
                    calls["tool" if called else "text"] += 1
                    reply = tool_input_of(message, DELIVERY_NOTE_TOOL["name"])
            if isinstance(reply, Unavailable | Rejected):
                grades.append(None)
                print(f"run {run} {case.name}: call failed: {reply}", flush=True)
                continue
            item = grade(case.expected, read_delivery_note(position, reply))
            grades.append(item)
            print(f"run {run} {case.name:>20}: {describe(item)}", flush=True)

    result = tally(grades)
    label = (
        ("hand " if args.render == "hand" else "")
        + f"{args.variant} [{args.mode}]"
        + (f" at {args.max_width} px" if args.max_width else "")
    )
    if prep:
        label += " + " + ", ".join(prep)
    print(
        f"\n{label}: {result.correct}/{result.total} correct, {result.wrong} wrong, "
        f"{result.invalid} invalid, {result.failed} failed; "
        f"replies through the tool {calls['tool']}, as text {calls['text']}, "
        f"constrained {calls['constrained']}",
        file=sys.stderr,
    )


if __name__ == "__main__":
    asyncio.run(main())
