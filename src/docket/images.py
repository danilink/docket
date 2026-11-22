"""Images of documents: what the model reads when a delivery note arrives as a picture (lesson 4.1).

An image travels to the model as bytes with their media type. Its cost grows with its pixels:
doubling the side of a clean delivery note multiplied the input tokens and the time by four,
and did not read it any better.
"""

import io
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from PIL import Image as PillowImage
from PIL import ImageChops, ImageDraw, ImageFont

type MediaType = Literal["image/png", "image/jpeg"]

MEDIA_TYPES: dict[str, MediaType] = {
    ".png": "image/png",
    ".jpg": "image/jpeg",
    ".jpeg": "image/jpeg",
}


@dataclass(frozen=True, slots=True)
class Image:
    """The bytes of an image and their media type, as they travel to the model."""

    data: bytes
    media_type: MediaType


def load_image(path: Path) -> Image:
    """Reads an image file. Its extension says its media type: PNG or JPEG."""
    media_type = MEDIA_TYPES.get(path.suffix.lower())
    if media_type is None:
        raise ValueError(f"{path.name}: only PNG and JPEG images are read, not {path.suffix!r}")
    return Image(path.read_bytes(), media_type)


def size_of(image: Image) -> tuple[int, int]:
    """Width and height in pixels."""
    with PillowImage.open(io.BytesIO(image.data)) as picture:
        return picture.size


def fit_width(image: Image, max_width: int) -> Image:
    """The image scaled down to `max_width` pixels wide, keeping its proportions, as PNG.

    A narrower image is returned as it is: scaling up adds tokens and no detail.
    """
    with PillowImage.open(io.BytesIO(image.data)) as picture:
        if picture.width <= max_width:
            return image
        smaller = picture.copy()
        smaller.thumbnail((max_width, picture.height), PillowImage.Resampling.LANCZOS)
        buffer = io.BytesIO()
        smaller.save(buffer, format="PNG")
    return Image(buffer.getvalue(), "image/png")


SYSTEM_FONTS: tuple[Path, ...] = (
    Path("/System/Library/Fonts/Menlo.ttc"),
    Path("/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf"),
    Path("/usr/share/fonts/TTF/DejaVuSansMono.ttf"),
    Path("C:/Windows/Fonts/consola.ttf"),
)
"""Monospaced fonts with accents, in the usual places of macOS, Linux and Windows. Pillow's own
default font has no accents: "ALBARÁN" would come out with boxes."""


def system_font() -> Path:
    """The first of `SYSTEM_FONTS` that exists on this machine."""
    for font in SYSTEM_FONTS:
        if font.exists():
            return font
    raise FileNotFoundError("no monospaced font with accents found; pass one explicitly")


def render_text(text: str, font: Path, *, size: int = 28, margin: int = 40) -> Image:
    """A clean picture of a text document, black on white, as PNG: the best case for a reader."""
    face = ImageFont.truetype(str(font), size)
    lines = text.split("\n")
    line_height = round(size * 1.45)
    width = margin * 2 + max(round(face.getlength(line)) for line in lines)
    height = margin * 2 + line_height * len(lines)
    picture = PillowImage.new("RGB", (width, height), "white")
    draw = ImageDraw.Draw(picture)
    for position, line in enumerate(lines):
        draw.text((margin, margin + line_height * position), line, fill="black", font=face)
    buffer = io.BytesIO()
    picture.save(buffer, format="PNG")
    return Image(buffer.getvalue(), "image/png")


def to_jpeg(image: Image, quality: int) -> Image:
    """The image as JPEG with the given quality (1 to 95): fewer bytes, the same pixels."""
    with PillowImage.open(io.BytesIO(image.data)) as picture:
        buffer = io.BytesIO()
        picture.convert("RGB").save(buffer, format="JPEG", quality=quality)
    return Image(buffer.getvalue(), "image/jpeg")


def trim_margins(image: Image, padding: int = 20) -> Image:
    """The image cropped to its content, plus `padding` pixels: a rendered page is mostly white
    margin, and every pixel of it costs tokens (lesson 4.3 exercise). It looks for anything that
    is not pure white, which suits a rendered page, not a scan on grey paper. A blank image is
    returned as it is."""
    with PillowImage.open(io.BytesIO(image.data)) as picture:
        grey = picture.convert("L")
        white = PillowImage.new("L", grey.size, 255)
        box = ImageChops.difference(grey, white).getbbox()
        if box is None:
            return image
        left, top, right, bottom = box
        cropped = picture.crop(
            (
                max(left - padding, 0),
                max(top - padding, 0),
                min(right + padding, picture.width),
                min(bottom + padding, picture.height),
            )
        )
        buffer = io.BytesIO()
        cropped.save(buffer, format="PNG")
    return Image(buffer.getvalue(), "image/png")
