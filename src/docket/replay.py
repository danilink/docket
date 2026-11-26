"""Readings made somewhere else, replayed through Docket's own checks (lesson 10.4).

The fine-tuned model runs in its training container, not behind Docket's client. To judge it
with the same scorecard and the same gate as the extractor, its readings of the golden dataset
are recorded there and replayed here: Docket gets them as if a model had just answered, and
everything after the reading (the screening of suspicious text, the decision, the comparison
with the order) runs as in production. Only the reading is borrowed.
"""

from collections.abc import Mapping
from dataclasses import dataclass

from pydantic import BaseModel, TypeAdapter

from docket.llm import CallFailure, Rejected


class Recorded(BaseModel, frozen=True, extra="forbid"):
    """A reading as the container saves it."""

    id: str
    text: str
    reading: str


def parse_recorded(text: str) -> tuple[Recorded, ...]:
    adapter = TypeAdapter(Recorded)
    return tuple(adapter.validate_json(line) for line in text.splitlines() if line.strip())


@dataclass(frozen=True, slots=True)
class ReplayedExtractor:
    """An `Extractor` that answers with the reading recorded for each document's text."""

    readings: Mapping[str, str]

    async def __call__(self, text: str) -> str | CallFailure:
        reading = self.readings.get(text)
        if reading is None:
            return Rejected("no reading was recorded for this document")
        return reading
