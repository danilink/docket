"""A budget of model calls for each document (lesson 6.6).

The cost of the earlier lessons are averages over a dataset. A single delivery note can still
cost much more: a call that fails is retried, a reply that does not validate is repaired, an
image is read twice. The budget caps the calls one document may make. When it is spent, the
next call is `Rejected` without reaching the model, and the document goes to a person, the way
any document Docket could not resolve does. `Rejected` is not retried, so the budget also stops
the retries.
"""

from collections.abc import Sequence
from dataclasses import dataclass

from docket.extraction import Extractor, Repairer
from docket.images import Image
from docket.intake import ImageReader
from docket.llm import CallFailure, Rejected


@dataclass
class Allowance:
    """The calls one document may still make. One for each document, never shared."""

    calls: int
    used: int = 0

    def take(self) -> bool:
        """Whether one more call is allowed, counting it if it is."""
        if self.used >= self.calls:
            return False
        self.used += 1
        return True

    def refusal(self) -> Rejected:
        return Rejected(f"budget of {self.calls} calls per document spent")


@dataclass
class BudgetedExtractor:
    inner: Extractor
    allowance: Allowance

    async def __call__(self, text: str) -> str | CallFailure:
        if not self.allowance.take():
            return self.allowance.refusal()
        return await self.inner(text)


@dataclass
class BudgetedImageReader:
    inner: ImageReader
    allowance: Allowance

    async def read_image(self, image: Image) -> str | CallFailure:
        if not self.allowance.take():
            return self.allowance.refusal()
        return await self.inner.read_image(image)


@dataclass
class BudgetedRepairer:
    inner: Repairer
    allowance: Allowance

    async def repair(self, text: str, reply: str, errors: Sequence[str]) -> str | CallFailure:
        if not self.allowance.take():
            return self.allowance.refusal()
        return await self.inner.repair(text, reply, errors)


@dataclass(frozen=True, slots=True)
class Budgeted:
    """The extractor, the image reader and the repairer of one document, sharing its budget."""

    extractor: BudgetedExtractor
    viewer: BudgetedImageReader
    repairer: BudgetedRepairer | None


def within_budget(
    calls: int, extractor: Extractor, viewer: ImageReader, repairer: Repairer | None
) -> Budgeted:
    """What reads one document, with `calls` model calls between all of them."""
    allowance = Allowance(calls)
    return Budgeted(
        BudgetedExtractor(extractor, allowance),
        BudgetedImageReader(viewer, allowance),
        None if repairer is None else BudgetedRepairer(repairer, allowance),
    )
