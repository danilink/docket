import io
from pathlib import Path

import pytest
from PIL import Image as PillowImage

from docket.images import (
    Image,
    MediaType,
    fit_width,
    handwriting_font,
    load_image,
    render_handwritten,
    render_text,
    size_of,
    system_font,
    to_jpeg,
    trim_margins,
)


def png(width: int, height: int) -> Image:
    buffer = io.BytesIO()
    PillowImage.new("RGB", (width, height), "white").save(buffer, format="PNG")
    return Image(buffer.getvalue(), "image/png")


@pytest.mark.parametrize(
    ("name", "media_type"),
    [("a.png", "image/png"), ("a.jpg", "image/jpeg"), ("a.JPEG", "image/jpeg")],
    ids=["png", "jpg", "jpeg-upper"],
)
def test_the_extension_says_the_media_type(
    tmp_path: Path, name: str, media_type: MediaType
) -> None:
    path = tmp_path / name
    path.write_bytes(b"bytes")

    assert load_image(path) == Image(b"bytes", media_type)


def test_other_formats_are_not_read(tmp_path: Path) -> None:
    path = tmp_path / "a.gif"
    path.write_bytes(b"bytes")

    with pytest.raises(ValueError, match="only PNG and JPEG"):
        load_image(path)


def test_fit_width_scales_down_keeping_the_proportions() -> None:
    assert size_of(fit_width(png(900, 460), 450)) == (450, 230)


def test_fit_width_never_scales_up() -> None:
    image = png(300, 150)

    assert fit_width(image, 450) is image


def test_render_text_draws_every_line() -> None:
    one = size_of(render_text("ALBARÁN ALB-1", system_font()))
    three = size_of(render_text("ALBARÁN ALB-1\n20 screw-m6\n50 washer-8", system_font()))

    assert three[1] > one[1]


def test_to_jpeg_keeps_the_pixels_and_changes_the_format() -> None:
    jpeg = to_jpeg(png(900, 460), 30)

    assert jpeg.media_type == "image/jpeg"
    assert size_of(jpeg) == (900, 460)


def page_with_ink(box: tuple[int, int, int, int]) -> Image:
    picture = PillowImage.new("RGB", (600, 800), "white")
    picture.paste((0, 0, 0), box)
    buffer = io.BytesIO()
    picture.save(buffer, format="PNG")
    return Image(buffer.getvalue(), "image/png")


def test_trim_margins_keeps_the_content_and_the_padding() -> None:
    trimmed = trim_margins(page_with_ink((100, 200, 300, 260)), padding=10)

    assert size_of(trimmed) == (220, 80)


def test_a_blank_page_is_not_trimmed() -> None:
    blank = png(600, 800)

    assert trim_margins(blank) is blank


def test_the_same_seed_gives_the_same_handwriting() -> None:
    first = render_handwritten("ALBARÁN ALB-7731\n20 screw-m6", handwriting_font(), 3)

    assert first == render_handwritten("ALBARÁN ALB-7731\n20 screw-m6", handwriting_font(), 3)
    assert first != render_handwritten("ALBARÁN ALB-7731\n20 screw-m6", handwriting_font(), 4)
