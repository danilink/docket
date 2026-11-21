"""Renders delivery notes of the bench as clean images, to read them with the vision model.

Usage: uv run python scripts/render_note.py table-with-signature        # one case
       uv run python scripts/render_note.py --all --out images/clean    # every case

The images go to `images/` (ignored by git): they are generated from the bench, not data.
"""

import argparse
from pathlib import Path

from docket.evaluation import parse_cases
from docket.images import render_text, system_font

BENCH = Path(__file__).parent.parent / "bench" / "delivery-notes.json"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("names", nargs="*", help="bench cases to render")
    parser.add_argument("--all", action="store_true")
    parser.add_argument("--out", type=Path, default=Path("images/clean"))
    parser.add_argument("--size", type=int, default=28, help="font size in pixels")
    args = parser.parse_args()

    font = system_font()
    args.out.mkdir(parents=True, exist_ok=True)
    for case in parse_cases(BENCH.read_text(encoding="utf-8")):
        if args.all or case.name in args.names:
            path = args.out / f"{case.name}.png"
            path.write_bytes(render_text(case.document, font, size=args.size).data)
            print(path)


if __name__ == "__main__":
    main()
