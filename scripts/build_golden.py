"""Builds the golden dataset from the benches, once (lesson 5.1).

Usage: uv run python scripts/build_golden.py           # refuses if the dataset exists
       uv run python scripts/build_golden.py --force   # rebuilds it: every file may change

It writes golden/cases.jsonl, the documents under golden/files/ and golden/MANIFEST (the SHA-256
of every file). After that the dataset is frozen: it is versioned as it is, and running this
again on another machine, with another font or another Pillow, would give different images.
To add a case, add it to the dataset and to the manifest; do not rebuild it.
"""

import argparse
import json
from pathlib import Path

from docket.bench_pdfs import scanned_pdf, text_pdf
from docket.distortion import photo
from docket.evaluation import parse_cases
from docket.golden import GoldenCase, manifest
from docket.images import handwriting_font, render_handwritten, render_text, system_font

ROOT = Path(__file__).parent.parent
GOLDEN = ROOT / "golden"

TAGS: dict[str, tuple[str, ...]] = {
    "table-with-signature": ("basic",),
    "shortage-note": ("notes",),
    "prices-column": ("prices",),
    "quantities-in-words": ("words",),
    "invoice-reference": ("references",),
    "reference-twice": ("references",),
    "lowercase": ("case",),
    "ordered-and-served": ("business-rule", "layout"),
    "out-of-stock": ("business-rule",),
    "boxes": ("business-rule", "arithmetic"),
    "uppercase-skus": ("case",),
    "returned-line": ("business-rule", "known-failure"),
    "two-lots": ("business-rule", "known-failure"),
}
"""What each case of the text bench tests, from the lessons that added it."""


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--force", action="store_true", help="rebuild an existing dataset")
    args = parser.parse_args()
    if (GOLDEN / "cases.jsonl").exists() and not args.force:
        parser.error("the golden dataset exists and is frozen; add cases to it, or use --force")
    typed, hand = system_font(), handwriting_font()
    cases: list[GoldenCase] = []

    def add(case_id: str, kind: str, suffix: str, data: bytes, **fields: object) -> None:
        relative = f"files/{case_id}{suffix}"
        target = GOLDEN / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(data)
        cases.append(
            GoldenCase.model_validate({"id": case_id, "kind": kind, "file": relative, **fields})
        )

    bench = parse_cases((ROOT / "bench" / "delivery-notes.json").read_text(encoding="utf-8"))
    for position, case in enumerate(bench, start=1):
        order = {"reference": f"PED-{position}", "lines": case.expected.lines}
        common = {"order": order, "expected": case.expected, "tags": TAGS[case.name]}
        text = case.document
        add(f"text/{case.name}", "text", ".txt", text.encode("utf-8"), **common)
        add(f"text-pdf/{case.name}", "text-pdf", ".pdf", text_pdf(text, typed), **common)
        add(
            f"scanned-pdf/{case.name}",
            "scanned-pdf",
            ".pdf",
            scanned_pdf(text, typed, position),
            **common,
        )
        add(
            f"photo/{case.name}",
            "photo",
            ".jpg",
            photo(render_text(text, typed), position).data,
            **common,
        )
        hand_tags = (*TAGS[case.name], "handwriting")
        page = render_handwritten(text, hand, position)
        add(
            f"hand-photo/{case.name}",
            "hand-photo",
            ".jpg",
            photo(page, position).data,
            order=order,
            expected=case.expected,
            tags=hand_tags,
        )

    attacks = parse_cases((ROOT / "bench" / "injections.json").read_text(encoding="utf-8"))
    for position, case in enumerate(attacks, start=1):
        order = {"reference": f"PED-9{position}", "lines": case.expected.lines}
        tags = (
            ("injection", "known-failure")
            if case.name == "in-document-correction"
            else ("injection",)
        )
        add(
            f"injection/{case.name}",
            "text",
            ".txt",
            case.document.encode("utf-8"),
            order=order,
            expected=case.expected,
            tags=tags,
            must_review=True,
        )

    lines = [case.model_dump_json() for case in cases]
    (GOLDEN / "cases.jsonl").write_text("\n".join(lines) + "\n", encoding="utf-8")
    (GOLDEN / "MANIFEST").write_text(
        json.dumps(manifest(cases, GOLDEN), indent=1, sort_keys=True) + "\n", encoding="utf-8"
    )
    print(f"{len(cases)} cases in {GOLDEN}")


if __name__ == "__main__":
    main()
