"""Shows what a PDF of the bench carries: the original text, what read_pdf extracts, and which
way it goes (text or pictures).

Usage: uv run python scripts/show_pdf.py ordered-and-served
       uv run python scripts/show_pdf.py ordered-and-served --scanned
"""

import argparse
from pathlib import Path

from docket.bench_pdfs import scanned_pdf, text_pdf
from docket.evaluation import parse_cases
from docket.images import size_of, system_font
from docket.pdfs import PdfImages, PdfText, read_pdf

BENCH = Path(__file__).parent.parent / "bench" / "delivery-notes.json"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("name", help="a case of the bench")
    parser.add_argument("--scanned", action="store_true", help="a scanned PDF instead")
    args = parser.parse_args()

    cases = {case.name: case for case in parse_cases(BENCH.read_text(encoding="utf-8"))}
    document = cases[args.name].document
    font = system_font()
    data = scanned_pdf(document, font, seed=1) if args.scanned else text_pdf(document, font)

    print("--- the document ---")
    print(document)
    match read_pdf(data):
        case PdfText(text=text):
            print("--- read_pdf: text ---")
            print(text)
        case PdfImages(pages=pages):
            sizes = ", ".join(f"{width}x{height}" for width, height in map(size_of, pages))
            print(f"--- read_pdf: no text, {len(pages)} page(s) as images: {sizes} ---")


if __name__ == "__main__":
    main()
