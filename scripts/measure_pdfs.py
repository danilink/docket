"""Measures how Docket reads the bench as PDFs: through their text, or through their pictures.

Usage: uv run python scripts/measure_pdfs.py --route text      # PDF with text, read as text
       uv run python scripts/measure_pdfs.py --route render    # the same PDF, read as an image
       uv run python scripts/measure_pdfs.py --route scanned   # a scanned PDF: only pictures

Each case of bench/delivery-notes.json becomes a PDF (bench_pdfs), goes through read_pdf and
is graded against its answer. The text goes to the text model; the pictures, to the vision one.
"""

import argparse
import asyncio
import sys
import time
from pathlib import Path

from docket.batch import read_delivery_note
from docket.bench_pdfs import scanned_pdf, text_pdf
from docket.evaluation import Correct, Grade, Invalid, Wrong, grade, parse_cases, tally
from docket.images import system_font, trim_margins
from docket.llm import LlmToolExtractor, Rejected, Unavailable, create_client
from docket.pdfs import PdfImages, PdfText, read_pdf, render_pages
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
    parser.add_argument("--route", choices=["text", "render", "scanned"], default="text")
    parser.add_argument("--trim", action="store_true", help="crop the white margins of a render")
    args = parser.parse_args()

    settings = Settings()
    client = create_client(
        settings.model_url, settings.model_key.get_secret_value(), timeout=300, retries=0
    )
    reader = LlmToolExtractor(client, settings.model)
    viewer = LlmToolExtractor(client, settings.vision_model)
    font = system_font()

    grades: list[Grade | None] = []
    seconds: list[float] = []
    for position, case in enumerate(parse_cases(BENCH.read_text(encoding="utf-8")), start=1):
        if args.route == "scanned":
            data = scanned_pdf(case.document, font, seed=position)
        else:
            data = text_pdf(case.document, font)
        content = read_pdf(data)
        if args.route == "render":
            pages = render_pages(data)
            content = PdfImages(tuple(trim_margins(page) for page in pages) if args.trim else pages)
        start = time.perf_counter()
        match content:
            case PdfText(text=text):
                reply = await reader(text)
                path = "text"
            case PdfImages(pages=pages):
                reply = await viewer.read_image(pages[0])
                path = "image"
        seconds.append(time.perf_counter() - start)
        if isinstance(reply, Unavailable | Rejected):
            grades.append(None)
            print(f"{case.name}: call failed: {reply}", flush=True)
            continue
        item = grade(case.expected, read_delivery_note(position, reply))
        grades.append(item)
        print(f"{case.name:>20} [{path}, {seconds[-1]:4.1f} s]: {describe(item)}", flush=True)

    result = tally(grades)
    average = sum(seconds) / len(seconds)
    label = args.route + (" trimmed" if args.trim else "")
    print(
        f"\n{label}: {result.correct}/{result.total} correct, {result.wrong} wrong, "
        f"{result.invalid} invalid, {result.failed} failed; {average:.1f} s per document",
        file=sys.stderr,
    )


if __name__ == "__main__":
    asyncio.run(main())
