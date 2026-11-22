"""Building the PDFs of the bench: one made by software, one scanned (lesson 4.3).

Development only: it uses fpdf2, a development dependency the application never imports. The
bench needs PDFs whose content it knows, like the images of lesson 4.2.
"""

import io
from datetime import UTC, datetime
from pathlib import Path

from fpdf import FPDF
from PIL import Image as PillowImage

from docket.distortion import scan
from docket.images import render_text

CREATED = datetime(2026, 1, 1, tzinfo=UTC)
"""A fixed creation date: otherwise every PDF carries the second it was made, and rebuilding the
same text gives different bytes (lesson 5.1 exercise)."""


def text_pdf(text: str, font: Path) -> bytes:
    """A PDF that carries the text, as the supplier's software would write it: an A4 page."""
    pdf = FPDF()
    pdf.set_creation_date(CREATED)
    pdf.add_page()
    pdf.add_font("document", fname=str(font))
    pdf.set_font("document", size=11)
    for line in text.split("\n"):
        pdf.cell(0, 6, line, new_x="LMARGIN", new_y="NEXT")
    return bytes(pdf.output())


def scanned_pdf(text: str, font: Path, seed: int) -> bytes:
    """A PDF that carries only a picture of the page: the scan of lesson 4.2, wrapped in a PDF."""
    page = scan(render_text(text, font), seed)
    buffer = io.BytesIO()
    with PillowImage.open(io.BytesIO(page.data)) as picture:
        picture.save(buffer, format="PDF", resolution=150)
    return buffer.getvalue()
