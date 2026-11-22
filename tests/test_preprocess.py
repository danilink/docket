import io

import pytest
from PIL import Image as PillowImage

from docket.images import Image, render_text, size_of, system_font
from docket.preprocess import DESKEW_ANGLES, PREPROCESSORS, apply, best_angle, contrast, upscale

NOTE = render_text(
    "ALBARÁN ALB-7731\nCant.  Artículo\n20     screw-m6\n50     washer-8\nRecibido conforme.",
    system_font(),
)


def turned(image: Image, angle: float, edge: int = 255) -> Image:
    with PillowImage.open(io.BytesIO(image.data)) as picture:
        rotated = picture.convert("L").rotate(angle, expand=True, fillcolor=edge)
        buffer = io.BytesIO()
        rotated.save(buffer, format="PNG")
    return Image(buffer.getvalue(), "image/png")


@pytest.mark.parametrize("tilt", [4.0, -3.0, 6.0], ids=["left-4", "right-3", "left-6"])
def test_best_angle_undoes_the_tilt(tilt: float) -> None:
    assert best_angle(turned(NOTE, tilt), DESKEW_ANGLES) == -tilt


def test_upscale_doubles_each_side() -> None:
    width, height = size_of(NOTE)

    assert size_of(upscale(NOTE)) == (width * 2, height * 2)


def test_contrast_turns_dim_greys_into_black_and_white() -> None:
    dim = PillowImage.new("L", (100, 100), 120)
    dim.paste(90, (20, 20, 80, 80))
    buffer = io.BytesIO()
    dim.save(buffer, format="PNG")

    stretched = contrast(Image(buffer.getvalue(), "image/png"))

    with PillowImage.open(io.BytesIO(stretched.data)) as picture:
        assert picture.getextrema() == (0, 255)


def test_apply_chains_the_fixes_in_order() -> None:
    assert apply(NOTE, ["upscale", "upscale"]) == upscale(upscale(NOTE))


def test_every_fix_returns_an_image() -> None:
    for fix in PREPROCESSORS.values():
        assert isinstance(fix(NOTE), Image)


def on_a_table(image: Image) -> Image:
    """The page on a dark table twice its size, as in a photo taken from too far."""
    with PillowImage.open(io.BytesIO(image.data)) as page:
        grey = page.convert("L")
        table = PillowImage.new("L", (grey.width * 2, grey.height * 2), 90)
        table.paste(grey, (grey.width // 2, grey.height // 2))
        buffer = io.BytesIO()
        table.save(buffer, format="PNG")
    return Image(buffer.getvalue(), "image/png")


def test_a_dark_table_around_the_page_does_not_pull_the_angle() -> None:
    photo = turned(on_a_table(NOTE), 4.0, edge=90)

    assert best_angle(photo, DESKEW_ANGLES) == -4.0
