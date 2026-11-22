from collections.abc import Callable

import pytest

from docket.distortion import VARIANTS, clean, photo, scan
from docket.images import Image, render_text, size_of, system_font

NOTE = render_text("ALBARÁN ALB-7731\n20     screw-m6\n50     washer-8", system_font())


@pytest.mark.parametrize("distort", [scan, photo], ids=["scan", "photo"])
def test_the_same_seed_gives_the_same_image(distort: Callable[[Image, int], Image]) -> None:
    assert distort(NOTE, 7) == distort(NOTE, 7)


def test_another_seed_gives_another_photo() -> None:
    assert photo(NOTE, 1) != photo(NOTE, 2)


def test_scan_and_photo_travel_as_jpeg() -> None:
    assert scan(NOTE, 1).media_type == "image/jpeg"
    assert photo(NOTE, 1).media_type == "image/jpeg"


def test_a_photo_has_fewer_pixels_than_the_page() -> None:
    page_width, _ = size_of(NOTE)
    photo_width, _ = size_of(photo(NOTE, 1))

    assert photo_width < page_width


def test_clean_is_the_image_as_it_was() -> None:
    assert clean(NOTE, 1) is NOTE


def test_the_variants_go_from_easiest_to_hardest() -> None:
    assert list(VARIANTS) == ["clean", "scan", "photo", "dock"]


def test_every_variant_returns_an_image() -> None:
    for distort in VARIANTS.values():
        assert isinstance(distort(NOTE, 3), Image)
