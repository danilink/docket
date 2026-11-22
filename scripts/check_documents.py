"""Runs the complete extractor on every kind of document and checks its decisions (lesson 4.6).

Usage: uv run python scripts/check_documents.py                        # every kind
       uv run python scripts/check_documents.py --kinds photo,hand-photo

Each case of bench/delivery-notes.json becomes a document of each kind: a PDF that carries its
text, a scanned PDF, a photo and a handwritten photo. It goes through check_document with an
order made of its expected lines, and its decision is crossed with the truth. The number that
matters, per kind and in total, is "accepted, WRONG": wrong delivery notes nobody would look at.
"""

import argparse
import asyncio
from collections import Counter
from collections.abc import Callable
from pathlib import Path

from docket.bench_pdfs import scanned_pdf, text_pdf
from docket.distortion import photo
from docket.documents import PurchaseOrder
from docket.evaluation import Case, Correct, grade, parse_cases
from docket.images import handwriting_font, render_handwritten, render_text, system_font
from docket.intake import Accepted, DocumentType, Refused, ToReview, check_document
from docket.llm import LlmToolExtractor, create_client
from docket.settings import Settings

BENCH = Path(__file__).parent.parent / "bench" / "delivery-notes.json"

type Builder = Callable[[Case, int], tuple[bytes, DocumentType]]


def as_photo(text: str, seed: int, *, by_hand: bool) -> bytes:
    page = (
        render_handwritten(text, handwriting_font(), seed)
        if by_hand
        else render_text(text, system_font())
    )
    return photo(page, seed).data


KINDS: dict[str, Builder] = {
    "text-pdf": lambda case, _: (text_pdf(case.document, system_font()), "application/pdf"),
    "scanned-pdf": lambda case, seed: (
        scanned_pdf(case.document, system_font(), seed),
        "application/pdf",
    ),
    "photo": lambda case, seed: (as_photo(case.document, seed, by_hand=False), "image/jpeg"),
    "hand-photo": lambda case, seed: (as_photo(case.document, seed, by_hand=True), "image/jpeg"),
}


async def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--kinds", default=",".join(KINDS), help="comma-separated, in order")
    args = parser.parse_args()
    kinds = [kind for kind in args.kinds.split(",") if kind]

    settings = Settings()
    client = create_client(
        settings.model_url, settings.model_key.get_secret_value(), timeout=300, retries=0
    )
    reader = LlmToolExtractor(client, settings.model)
    viewer = LlmToolExtractor(client, settings.vision_model)
    cases = parse_cases(BENCH.read_text(encoding="utf-8"))

    totals: Counter[str] = Counter()
    for kind in kinds:
        counts: Counter[str] = Counter()
        for position, case in enumerate(cases, start=1):
            data, media_type = KINDS[kind](case, position)
            order = PurchaseOrder(reference=f"PED-{position}", lines=case.expected.lines)
            outcome = await check_document(
                reader, viewer, data, media_type, order, timeout=300, repairer=reader, repairs=1
            )
            match outcome:
                case Refused(errors=errors):
                    verdict, detail = "refused", errors[0][:50]
                case Accepted(delivery_note=note) | ToReview(delivery_note=note):
                    right = isinstance(grade(case.expected, note), Correct)
                    decision = "accepted" if isinstance(outcome, Accepted) else "to review"
                    verdict = f"{decision}, {'right' if right else 'WRONG'}"
                    detail = "; ".join(outcome.reasons) if isinstance(outcome, ToReview) else ""
            counts[verdict] += 1
            print(f"{kind:>11} {case.name:>20}: {verdict:<17} {detail[:60]}", flush=True)
        summary = ", ".join(f"{verdict} {count}" for verdict, count in sorted(counts.items()))
        print(f"{kind:>11}: {summary}\n", flush=True)
        totals.update(counts)

    print(f"total: accepted, WRONG {totals['accepted, WRONG']}  <- nobody would look at these")
    print(", ".join(f"{verdict} {count}" for verdict, count in sorted(totals.items())))


if __name__ == "__main__":
    asyncio.run(main())
