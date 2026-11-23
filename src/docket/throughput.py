"""How many calls at once a model's server can take, measured instead of guessed (lesson 6.5)."""

from collections.abc import Sequence
from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class Measurement:
    """A batch read with a concurrency: how fast, and how many notes were lost on the way."""

    concurrency: int
    notes_per_hour: float
    failed: int


def capacity(measured: Sequence[Measurement], tolerance: float = 0.1) -> int:
    """The smallest concurrency within `tolerance` of the best throughput, among those that lost
    no more notes than the one that lost fewest: some notes the model cannot read at any
    concurrency, but a batch that gives up on more looks fast because it stops working. More
    than this only lengthens the queue in the server. With nothing measured, 1."""
    if not measured:
        return 1
    fewest = min(measurement.failed for measurement in measured)
    whole = [measurement for measurement in measured if measurement.failed == fewest]
    best = max(measurement.notes_per_hour for measurement in whole)
    return min(
        measurement.concurrency
        for measurement in whole
        if measurement.notes_per_hour >= (1 - tolerance) * best
    )
