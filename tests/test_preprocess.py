import io

import pytest
from PIL import Image as PillowImage

from docket.images import Image, render_text, size_of, system_font
from docket.preprocess import DESKEW_ANGLES, PREPROCESSORS, apply, best_angle, contrast, upscale

NOTE = render_text(
    "ALBARÁN ALB-7731\nCant.  Artículo\n20     screw-m6\n50     washer-8\nRecibido conforme.",
    system_font(),
)


def turned(image: Image, angle: float) -> Image:
    with PillowImage.open(io.BytesIO(image.data)) as picture:
        rotated = picture.convert("L").rotate(angle, expand=True, fillcolor=255)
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
