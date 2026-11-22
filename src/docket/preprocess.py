"""Fixing a photo before the model reads it (lesson 4.4).

Each function takes an image and returns another with the same content, easier to read, or so
it seems to a person. Whether it helps the model is a different question, and only the image
bench answers it: a fix that makes a photo look better can make it read worse.
"""

import io
from collections.abc import Callable, Sequence

from PIL import Image as PillowImage
from PIL import ImageFilter, ImageOps

from docket.images import Image


def _open(image: Image) -> PillowImage.Image:
    with PillowImage.open(io.BytesIO(image.data)) as picture:
        return picture.convert("L")


def _png(picture: PillowImage.Image) -> Image:
    buffer = io.BytesIO()
    picture.save(buffer, format="PNG")
    return Image(buffer.getvalue(), "image/png")


def contrast(image: Image) -> Image:
    """Stretches the greys so the darkest becomes black and the lightest white: dim light out."""
    return _png(ImageOps.autocontrast(_open(image), cutoff=1))


def sharpen(image: Image) -> Image:
    """Sharpens the edges of the letters: what a soft focus blurred."""
    return _png(_open(image).filter(ImageFilter.UnsharpMask(radius=2, percent=150, threshold=3)))


def upscale(image: Image) -> Image:
    """Twice the pixels on each side. It adds no detail, and four times the tokens (lesson 4.1);
    it is here to measure whether the model reads small letters better anyway."""
    return _png(ImageOps.scale(_open(image), 2.0, resample=PillowImage.Resampling.LANCZOS))


def _ink_profile_spread(picture: PillowImage.Image) -> float:
    """How sharply the text lines stand out: the variance of the ink in each row. Straight lines
    of text give rows full of ink next to empty ones; tilted text smears them together."""
    width, height = picture.size
    data = ImageOps.invert(picture).tobytes()
    rows = [sum(data[row * width : (row + 1) * width]) for row in range(height)]
    mean = sum(rows) / height
    return sum((value - mean) ** 2 for value in rows) / height


CENTRE_MARGIN = 0.2
"""The share of each side left out when measuring the text lines (lesson 4.4 exercise)."""


def _centre(picture: PillowImage.Image) -> PillowImage.Image:
    """The middle of the picture, where the text is. A photo's dark edges, the table or the
    shadow around the paper, count as ink and pull the angle towards them."""
    width, height = picture.size
    left, top = round(width * CENTRE_MARGIN), round(height * CENTRE_MARGIN)
    return picture.crop((left, top, width - left, height - top))


def best_angle(image: Image, angles: Sequence[float]) -> float:
    """The rotation, among `angles`, that leaves the text lines most horizontal."""
    picture = _open(image)
    small = picture.copy()
    small.thumbnail((400, 400))
    best, best_spread = 0.0, -1.0
    for angle in angles:
        turned = small.rotate(angle, resample=PillowImage.Resampling.BICUBIC, fillcolor=255)
        spread = _ink_profile_spread(_centre(turned))
        if spread > best_spread:
            best, best_spread = angle, spread
    return best


DESKEW_ANGLES: tuple[float, ...] = tuple(step / 2 for step in range(-16, 17))
"""From -8 to 8 degrees, every half degree: enough for a phone photo taken by hand."""


def deskew(image: Image) -> Image:
    """Turns the photo so its text lines are horizontal."""
    angle = best_angle(image, DESKEW_ANGLES)
    picture = _open(image)
    turned = picture.rotate(
        angle, resample=PillowImage.Resampling.BICUBIC, expand=True, fillcolor=255
    )
    return _png(turned)


PREPROCESSORS: dict[str, Callable[[Image], Image]] = {
    "contrast": contrast,
    "sharpen": sharpen,
    "upscale": upscale,
    "deskew": deskew,
}
"""Every fix the bench can try, by name; `apply` chains several in the order given."""


def apply(image: Image, names: Sequence[str]) -> Image:
    """The image after each named fix, in order."""
    for name in names:
        image = PREPROCESSORS[name](image)
    return image
