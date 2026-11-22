"""Knowing when a reading is doubtful (lesson 4.5).

Two signals. The model can be asked whether it is sure; or the document can be read twice, from
two views of the same image, and the readings compared. The first depends on what the model
says about itself; the second, on what it does. The bench says which one to believe.
"""

from dataclasses import dataclass

from docket.batch import Reading
from docket.documents import DeliveryNote
from docket.evaluation import differences


def agree(first: Reading, second: Reading) -> bool:
    """Whether two readings are the same delivery note. Two invalid readings do not agree:
    there is nothing in them to agree on."""
    if not isinstance(first, DeliveryNote) or not isinstance(second, DeliveryNote):
        return False
    return differences(first, second) == ()


@dataclass(frozen=True, slots=True)
class Calibration:
    """How a doubt signal lines up with the truth, over a bench: a 2 x 2 table.

    A good signal is sure when the reading is right and doubtful when it is wrong. The cell
    that matters is `sure_but_wrong`: wrong readings the signal would let through.
    """

    sure_and_right: int
    sure_but_wrong: int
    doubtful_but_right: int
    doubtful_and_wrong: int


def calibrate(outcomes: list[tuple[bool, bool]]) -> Calibration:
    """The table for a list of (signal says sure, reading is right) pairs."""
    cells = {(sure, right): 0 for sure in (True, False) for right in (True, False)}
    for outcome in outcomes:
        cells[outcome] += 1
    return Calibration(
        sure_and_right=cells[True, True],
        sure_but_wrong=cells[True, False],
        doubtful_but_right=cells[False, True],
        doubtful_and_wrong=cells[False, False],
    )
