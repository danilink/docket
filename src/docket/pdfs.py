# pypdfium2 ships no type information (no py.typed): every value it returns is unknown to
# pyright. This module is its only boundary, like llm.py for the SDK: it turns those values into
# concrete types with cast, and the rest of Docket never sees an unknown type.
# pyright: reportMissingTypeStubs=false, reportUnknownMemberType=false
# pyright: reportUnknownVariableType=false, reportUnknownArgumentType=false

"""Reading PDFs: the text a PDF carries, or the pictures of its pages (lesson 4.3).

A PDF made by the supplier's software carries the text of the document: reading it is exact,
fast and free of letter mix-ups. A scanned PDF carries only an image of each page: then the
vision model has to read it. `read_pdf` tells one from the other by the text it can extract.
"""

import io
from dataclasses import dataclass
from itertools import pairwise
from typing import cast

import pypdfium2 as pdfium
from PIL import Image as PillowImage

from docket.images import Image

MIN_TEXT_CHARACTERS = 20
"""Fewer letters and digits than this, and a PDF counts as scanned: a page number or a stray
label is not a delivery note."""


@dataclass(frozen=True, slots=True)
class PdfText:
    """A PDF that carries its text."""

    text: str


@dataclass(frozen=True, slots=True)
class PdfImages:
    """A PDF that carries only pictures: one image per page."""

    pages: tuple[Image, ...]


type PdfContent = PdfText | PdfImages


def _layout_page(textpage: pdfium.PdfTextPage) -> str:
    """The text of a page with its columns: every character at the column its position says.

    Plain extraction joins the gaps between columns into a single space, and "30   24" under
    "Pedido Servido" becomes "30 24" (lesson 4.3). With a monospaced font, the horizontal centre
    of each character divided by the width of one character gives its column back.
    """
    characters: list[tuple[str, float]] = []
    for index in range(textpage.count_chars()):
        character = textpage.get_text_range(index, 1)
        if character == "\r":
            continue
        if character == "\n":
            characters.append(("\n", 0.0))
            continue
        left, _, right, _ = textpage.get_charbox(index)
        characters.append((character, (left + right) / 2))
    centres = [centre for character, centre in characters if character != "\n"]
    if not centres:
        return ""
    steps = sorted(
        after - before
        for (first, before), (second, after) in pairwise(characters)
        if "\n" not in (first, second) and after > before
    )
    pitch = steps[len(steps) // 2] if steps else 1.0
    origin = min(centres)
    lines: list[dict[int, str]] = [{}]
    for character, centre in characters:
        if character == "\n":
            lines.append({})
        else:
            lines[-1][round((centre - origin) / pitch)] = character
    rows = [
        "".join(line.get(column, " ") for column in range(max(line) + 1)).rstrip() if line else ""
        for line in lines
    ]
    return "\n".join(rows)


def pdf_text(data: bytes) -> str:
    """The text of every page, in order, with its columns rebuilt (lesson 4.6 exercise)."""
    document = pdfium.PdfDocument(data)
    try:
        pages = [_layout_page(page.get_textpage()) for page in document]
    finally:
        document.close()
    return "\n".join(pages).strip()


def render_pages(data: bytes, scale: int = 2) -> tuple[Image, ...]:
    """Every page as a PNG image. `scale` 1 is 72 dots per inch: an A4 page is 596 x 842."""
    document = pdfium.PdfDocument(data)
    images: list[Image] = []
    try:
        for page in document:
            picture = cast(PillowImage.Image, page.render(scale=scale).to_pil())
            buffer = io.BytesIO()
            picture.save(buffer, format="PNG")
            images.append(Image(buffer.getvalue(), "image/png"))
    finally:
        document.close()
    return tuple(images)


def has_text(text: str) -> bool:
    """Whether a PDF's text is enough to be a document and not a scan with a stray label."""
    return sum(character.isalnum() for character in text) >= MIN_TEXT_CHARACTERS


def read_pdf(data: bytes, scale: int = 2) -> PdfContent:
    """The PDF's text if it carries enough of it; the pictures of its pages otherwise."""
    text = pdf_text(data)
    if has_text(text):
        return PdfText(text)
    return PdfImages(render_pages(data, scale))
