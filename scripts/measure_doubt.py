"""Measures two signals of doubt on the image bench: the model's own word, and two readings that
agree or not.

Usage: uv run python scripts/measure_doubt.py --render hand --variant photo

Each case is read twice (the image as it is, and upscaled) and the model is asked whether it is
sure of the first reading. Each signal gets a 2 x 2 table against the truth; the cell to watch
is "sure but wrong": wrong readings the signal would let through. "both" is sure only when the
readings agree and the model says it is sure (lesson 4.5 exercise).
"""

import argparse
import asyncio
from pathlib import Path

from docket.batch import read_delivery_note
from docket.distortion import VARIANTS
from docket.evaluation import Correct, grade, parse_cases
from docket.images import handwriting_font, render_handwritten, render_text, system_font
from docket.llm import LlmToolExtractor, Rejected, Unavailable, create_client
from docket.preprocess import upscale
from docket.settings import Settings
from docket.uncertainty import Calibration, agree, calibrate

BENCH = Path(__file__).parent.parent / "bench" / "delivery-notes.json"


def show(name: str, table: Calibration) -> None:
    print(
        f"{name:>18}: sure and right {table.sure_and_right}, sure but WRONG "
        f"{table.sure_but_wrong}, doubtful but right {table.doubtful_but_right}, "
        f"doubtful and wrong {table.doubtful_and_wrong}"
    )


async def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--variant", choices=sorted(VARIANTS), default="clean")
    parser.add_argument("--render", choices=["clean", "hand"], default="hand")
    args = parser.parse_args()

    settings = Settings()
    client = create_client(
        settings.model_url, settings.model_key.get_secret_value(), timeout=300, retries=0
    )
    viewer = LlmToolExtractor(client, settings.vision_model)
    distort = VARIANTS[args.variant]
    typed, hand = system_font(), handwriting_font()

    by_agreement: list[tuple[bool, bool]] = []
    by_its_word: list[tuple[bool, bool]] = []
    by_both: list[tuple[bool, bool]] = []
    for position, case in enumerate(parse_cases(BENCH.read_text(encoding="utf-8")), start=1):
        page = (
            render_handwritten(case.document, hand, position)
            if args.render == "hand"
            else render_text(case.document, typed)
        )
        image = distort(page, position)
        first = await viewer.read_image(image)
        second = await viewer.read_image(upscale(image))
        if isinstance(first, Unavailable | Rejected) or isinstance(second, Unavailable | Rejected):
            print(f"{case.name}: call failed")
            continue
        doubt = await viewer.ask_doubt(image, first)
        if isinstance(doubt, Unavailable | Rejected):
            print(f"{case.name}: call failed")
            continue
        reading = read_delivery_note(position, first)
        right = isinstance(grade(case.expected, reading), Correct)
        agreed = agree(reading, read_delivery_note(position, second))
        by_agreement.append((agreed, right))
        by_its_word.append((not doubt, right))
        by_both.append((agreed and not doubt, right))
        print(
            f"{case.name:>20}: {'right' if right else 'WRONG':<5}  readings "
            f"{'agree' if agreed else 'differ':<6}  model says {'doubt' if doubt else 'sure'}",
            flush=True,
        )

    print()
    show("two readings", calibrate(by_agreement))
    show("the model's word", calibrate(by_its_word))
    show("both", calibrate(by_both))


if __name__ == "__main__":
    asyncio.run(main())
