"""Comparing texts letter by letter, for SKUs read almost right (lesson 7.4).

An embedding blurs `washer-b` among its neighbours; a plain edit distance ties it with two real
SKUs, `washer-6` and `washer-8`, one change away from each. What tells them apart is how the
vision model gets letters wrong: it reads characters that look alike, `b` for `8`, `1` for `l`
(chapter 4). The distance here charges less for those. The table comes from the misreadings the
course has seen; it is a fact about the reader, not about Spanish or about SKUs.
"""

import re
from collections.abc import Iterable, Sequence

from docket.documents import Sku

LOOKALIKES = frozenset({frozenset("8b"), frozenset("1l"), frozenset("0o"), frozenset("5s")})
"""Characters the vision model reads one for the other."""

CONFUSABLE_COST = 0.25
MAX_DISTANCE = 0.5
"""A lexical match is at most this far: two lookalikes, or less than one plain change."""
MIN_GAP = 0.5
"""And this much closer than the next SKU: the lexical margin."""

SKU_SHAPE = re.compile(r"^[a-z0-9]+(?:-[a-z0-9]+)+$")


SEPARATORS = re.compile(r"[\s_.\-]+")


def normalize(text: str) -> str:
    """A text written as the catalog writes SKUs (lesson 7.4 exercise): lowercase, with blanks,
    underscores, dots and repeated hyphens turned into one hyphen, and none at the ends."""
    return SEPARATORS.sub("-", text.strip().lower()).strip("-")


def looks_like_sku(text: str) -> bool:
    """Whether a text has the shape of a SKU: words of letters and digits joined by hyphens."""
    return SKU_SHAPE.fullmatch(text) is not None


def _substitution(first: str, second: str) -> float:
    if first == second:
        return 0.0
    return CONFUSABLE_COST if frozenset((first, second)) in LOOKALIKES else 1.0


def distance(first: str, second: str) -> float:
    """The cheapest way to turn one text into the other, one character at a time: inserting or
    deleting costs 1, replacing costs 1, or less for characters that look alike."""
    previous = [float(position) for position in range(len(second) + 1)]
    for row, one in enumerate(first, start=1):
        current = [float(row)]
        for column, other in enumerate(second, start=1):
            current.append(
                min(
                    previous[column] + 1,
                    current[column - 1] + 1,
                    previous[column - 1] + _substitution(one, other),
                )
            )
        previous = current
    return previous[-1]


def lexical_ranking(text: str, skus: Iterable[Sku]) -> list[tuple[Sku, float]]:
    """Every SKU with its distance to the text, the closest first."""
    return sorted(((sku, distance(text, sku)) for sku in skus), key=lambda pair: pair[1])


def decide_lexical(ranked: Sequence[tuple[Sku, float]]) -> Sku | None:
    """The closest SKU if it is close enough and clearly closer than the next; None otherwise."""
    if not ranked or ranked[0][1] > MAX_DISTANCE:
        return None
    if len(ranked) > 1 and ranked[1][1] - ranked[0][1] < MIN_GAP:
        return None
    return ranked[0][0]
