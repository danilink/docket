"""The complete extractor: from the text of a delivery note to a decision about it (lesson 3.6).

Every piece of chapter 3 meets here. The document is screened for text that addresses the model,
extracted through the delivery note tool, validated, repaired at most a few times, and compared
with its purchase order. The result is not just a delivery note but what Docket does with it:

- `Accepted`: nothing to doubt. Its comparison goes on to the rest of Docket.
- `ToReview`: it validates, and something about it needs a person: suspicious text, a repair
  made by the model, a SKU nobody ordered (it may be real, or invented by the model), or a
  shortage, which becomes a claim to the supplier (lesson 3.6 exercise: an attack written like
  data can fabricate one, and nothing else catches it).
- `Refused`: no valid delivery note came out of it.

The order is the catalog, but a soft one: a SKU outside it sends the note to review instead of
invalidating it, because a supplier can send something that was not ordered. That is what makes
repairing safe here: a SKU the model invents during a repair is never accepted silently.
"""

import asyncio
from collections.abc import Sequence
from dataclasses import dataclass

from docket.batch import ReadError, Reading
from docket.comparison import NotOrdered, Result, Shortage, compare
from docket.documents import DeliveryNote, PurchaseOrder
from docket.extraction import Extractor, Repairer, Sleep, extract_and_repair
from docket.screening import screen


@dataclass(frozen=True, slots=True)
class Accepted:
    delivery_note: DeliveryNote
    comparison: tuple[Result, ...]


@dataclass(frozen=True, slots=True)
class ToReview:
    delivery_note: DeliveryNote
    comparison: tuple[Result, ...]
    reasons: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class Refused:
    errors: tuple[str, ...]


type Outcome = Accepted | ToReview | Refused


def decide(reading: Reading, order: PurchaseOrder, phrases: Sequence[str], repairs: int) -> Outcome:
    """What Docket does with a reading, given its order, the suspicious phrases of its document
    and the repairs it took. A pure function: every rule of the decision is here."""
    match reading:
        case ReadError(errors=errors):
            return Refused(errors)
        case DeliveryNote():
            comparison = tuple(compare(order, reading))
            reasons: list[str] = []
            if phrases:
                reasons.append("suspicious text: " + ", ".join(repr(p) for p in phrases))
            if repairs:
                reasons.append(f"repaired by the model ({repairs} repairs)")
            reasons.extend(
                f"not ordered: {result.sku}"
                for result in comparison
                if isinstance(result, NotOrdered)
            )
            reasons.extend(
                f"shortage: {result.sku}, {result.units} units (a claim needs a person)"
                for result in comparison
                if isinstance(result, Shortage)
            )
            if reasons:
                return ToReview(reading, comparison, tuple(reasons))
            return Accepted(reading, comparison)


async def check_delivery_note(
    extractor: Extractor,
    document: str,
    order: PurchaseOrder,
    *,
    timeout: float,
    attempts: int = 1,
    backoff: float = 0.0,
    repairer: Repairer | None = None,
    repairs: int = 0,
    sleep: Sleep = asyncio.sleep,
) -> Outcome:
    """Screens, extracts, repairs and compares one delivery note, and decides what to do."""
    phrases = screen(document)
    reading, used = await extract_and_repair(
        extractor,
        1,
        document,
        timeout=timeout,
        attempts=attempts,
        backoff=backoff,
        sleep=sleep,
        repairer=repairer,
        repairs=repairs,
    )
    return decide(reading, order, phrases, used)
