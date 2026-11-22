"""Turning a clean picture of a delivery note into a worse one, with the same content (lesson 4.2).

The image bench is not a folder of files: it is the text bench, rendered and then degraded by
these functions. Their answer is the text case's answer, because the content does not change;
only how hard it is to read. Each one takes a seed, so the same case gives the same image.
"""

import io
import random
from collections.abc import Callable

from PIL import Image as PillowImage
from PIL import ImageChops, ImageFilter

from docket.images import Image


def _open(image: Image) -> PillowImage.Image:
    with PillowImage.open(io.BytesIO(image.data)) as picture:
        return picture.convert("L")


def _jpeg(picture: PillowImage.Image, quality: int) -> Image:
    buffer = io.BytesIO()
    picture.convert("RGB").save(buffer, format="JPEG", quality=quality)
    return Image(buffer.getvalue(), "image/jpeg")


def _noise(picture: PillowImage.Image, amplitude: int, rng: random.Random) -> PillowImage.Image:
    """Grain: random values around mid grey, added to the picture. It comes from `rng`, so the
    same seed gives the same grain (Pillow's own noise has a generator a seed does not reach)."""
    table = bytes(128 + (value - 128) * amplitude // 128 for value in range(256))
    grain_bytes = rng.randbytes(picture.width * picture.height).translate(table)
    grain = PillowImage.frombytes("L", picture.size, grain_bytes)
    return ImageChops.add(picture, grain, scale=1.0, offset=-128)


def _shade(width: int, height: int, *, horizontal: bool, reverse: bool) -> PillowImage.Image:
    """Uneven light: a ramp from 150 (shadow) to 255 (full light) across the picture."""
    span = width if horizontal else height
    levels = [150 + position * 105 // max(span - 1, 1) for position in range(span)]
    if reverse:
        levels.reverse()
    if horizontal:
        data = bytes(levels) * height
    else:
        data = b"".join(bytes([level]) * width for level in levels)
    return PillowImage.frombytes("L", (width, height), data)


def scan(image: Image, seed: int) -> Image:
    """A scanned page: grey paper, a slight tilt, grain, a soft focus and JPEG compression."""
    rng = random.Random(seed)
    picture = _open(image)
    paper = PillowImage.new("L", picture.size, 225)
    picture = ImageChops.darker(picture, paper)
    picture = picture.rotate(
        rng.uniform(-2.0, 2.0), resample=PillowImage.Resampling.BICUBIC, expand=True, fillcolor=225
    )
    picture = _noise(picture, 40, rng)
    picture = picture.filter(ImageFilter.GaussianBlur(0.7))
    return _jpeg(picture, 60)


def photo(image: Image, seed: int) -> Image:
    """A phone photo on the dock: perspective, uneven light, fewer pixels, blur and JPEG."""
    rng = random.Random(seed)
    picture = _open(image)
    width, height = picture.size
    pull = rng.uniform(0.04, 0.08)
    # Corners of the source quad for each corner of the output: the top edge looks farther away.
    quad = (
        -width * pull,
        0,
        -width * pull * 0.2,
        height,
        width * (1 + pull * 0.2),
        height,
        width * (1 + pull),
        0,
    )
    picture = picture.transform(
        (width, height),
        PillowImage.Transform.QUAD,
        quad,
        resample=PillowImage.Resampling.BICUBIC,
        fillcolor=200,
    )
    shade = _shade(width, height, horizontal=rng.random() < 0.5, reverse=rng.random() < 0.5)
    picture = ImageChops.multiply(picture, shade)
    picture = picture.rotate(
        rng.uniform(-4.0, 4.0), resample=PillowImage.Resampling.BICUBIC, expand=True, fillcolor=180
    )
    smaller = picture.copy()
    smaller.thumbnail((round(picture.width * 0.7), picture.height), PillowImage.Resampling.LANCZOS)
    smaller = _noise(smaller, 24, rng).filter(ImageFilter.GaussianBlur(1.0))
    return _jpeg(smaller, 50)


def dock(image: Image, seed: int) -> Image:
    """A bad photo on the dock: half the pixels, dim light, a stronger tilt and more blur. The
    photo of lesson 4.2 left a single reading error to measure; this one leaves more (4.4)."""
    rng = random.Random(seed)
    picture = _open(image)
    width, height = picture.size
    shade = _shade(width, height, horizontal=rng.random() < 0.5, reverse=rng.random() < 0.5)
    dim = PillowImage.new("L", picture.size, 170)
    picture = ImageChops.multiply(ImageChops.multiply(picture, shade), dim)
    picture = picture.rotate(
        rng.uniform(-6.0, 6.0), resample=PillowImage.Resampling.BICUBIC, expand=True, fillcolor=110
    )
    smaller = picture.copy()
    smaller.thumbnail((round(picture.width * 0.45), picture.height), PillowImage.Resampling.LANCZOS)
    smaller = _noise(smaller, 30, rng).filter(ImageFilter.GaussianBlur(1.2))
    return _jpeg(smaller, 40)


def clean(image: Image, _seed: int) -> Image:
    """The picture as it was rendered: the easy case."""
    return image


VARIANTS: dict[str, Callable[[Image, int], Image]] = {
    "clean": clean,
    "scan": scan,
    "photo": photo,
    "dock": dock,
}
"""Every way the bench renders a case, from easiest to hardest."""
