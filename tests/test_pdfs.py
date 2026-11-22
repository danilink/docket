import pytest

from docket.bench_pdfs import scanned_pdf, text_pdf
from docket.images import size_of, system_font
from docket.pdfs import PdfImages, PdfText, has_text, pdf_text, read_pdf, render_pages

NOTE = "DELIVERY NOTE / ALBARÁN\nN.º: ALB-512        Pedido: PED-77\nwasher-8     100     0,12 €"


def test_a_pdf_made_by_software_gives_its_text() -> None:
    content = read_pdf(text_pdf(NOTE, system_font()))

    assert isinstance(content, PdfText)
    assert "ALB-512" in content.text
    assert "0,12 €" in content.text


def test_the_text_has_plain_line_breaks() -> None:
    text = pdf_text(text_pdf(NOTE, system_font()))

    assert "\r" not in text
    assert text.split("\n")[0] == "DELIVERY NOTE / ALBARÁN"


def test_a_scanned_pdf_gives_the_pictures_of_its_pages() -> None:
    content = read_pdf(scanned_pdf(NOTE, system_font(), seed=1))

    assert isinstance(content, PdfImages)
    assert len(content.pages) == 1
    assert content.pages[0].media_type == "image/png"


@pytest.mark.parametrize(
    ("text", "expected"),
    [("", False), ("Página 1 de 1", False), ("ALBARÁN ALB-512 washer-8 100", True)],
    ids=["empty", "stray-label", "document"],
)
def test_has_text_needs_more_than_a_stray_label(text: str, expected: bool) -> None:
    assert has_text(text) is expected


def test_an_a4_page_renders_at_72_dots_per_inch_times_the_scale() -> None:
    (page,) = render_pages(text_pdf(NOTE, system_font()), scale=1)

    # A4 is 595.28 x 841.89 points; pdfium rounds the width up.
    assert size_of(page) == (596, 842)


def test_the_text_keeps_its_columns() -> None:
    table = "Artículo     Pedido   Servido\nscrew-m6        30        24"

    assert pdf_text(text_pdf(table, system_font())) == table


def test_a_pdf_carries_a_fixed_creation_date_so_it_can_be_rebuilt() -> None:
    assert b"/CreationDate (D:20260101000000Z" in text_pdf(NOTE, system_font())
