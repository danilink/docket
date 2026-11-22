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
from typing import Literal, Protocol

from docket.batch import ReadError, Reading, read_delivery_note
from docket.comparison import NotOrdered, Result, Shortage, compare
from docket.documents import DeliveryNote, PurchaseOrder
from docket.extraction import Extractor, Repairer, Sleep, extract_and_repair
from docket.images import Image
from docket.llm import CallFailure, Rejected, Unavailable
from docket.pdfs import PdfImages, PdfText, read_pdf
from docket.preprocess import upscale
from docket.screening import screen
from docket.uncertainty import agree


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


def decide(
    reading: Reading,
    order: PurchaseOrder,
    phrases: Sequence[str],
    repairs: int,
    *,
    doubtful: bool = False,
) -> Outcome:
    """What Docket does with a reading, given its order, the suspicious phrases of its document,
    the repairs it took and whether two readings of its image disagreed (lesson 4.6). A pure
    function: every rule of the decision is here."""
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
            if doubtful:
                reasons.append("two readings of the image differ")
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


type DocumentType = Literal["application/pdf", "image/png", "image/jpeg"]


class ImageReader(Protocol):
    """Something that reads a delivery note from an image: with Ollama, the vision model."""

    async def read_image(self, image: Image) -> str | CallFailure: ...


async def _read(viewer: ImageReader, image: Image, timeout: float) -> Reading:
    """One reading of an image; a failed or late call is a reading error, not an exception."""
    try:
        async with asyncio.timeout(timeout):
            reply = await viewer.read_image(image)
    except TimeoutError:
        return ReadError(1, (f"document: no reply in {timeout:g} s",))
    match reply:
        case str():
            return read_delivery_note(1, reply)
        case Unavailable(reason=reason) | Rejected(reason=reason):
            return ReadError(1, (f"document: {reason}",))


async def read_twice(viewer: ImageReader, image: Image, *, timeout: float) -> tuple[Reading, bool]:
    """The reading of the upscaled image, which reads small letters better (lesson 4.4), and
    whether the image as it is gives the same delivery note (lesson 4.5)."""
    reading = await _read(viewer, upscale(image), timeout)
    second = await _read(viewer, image, timeout)
    return reading, agree(reading, second)


async def check_document(
    reader: Extractor,
    viewer: ImageReader,
    data: bytes,
    media_type: DocumentType,
    order: PurchaseOrder,
    *,
    timeout: float,
    attempts: int = 1,
    backoff: float = 0.0,
    repairer: Repairer | None = None,
    repairs: int = 0,
) -> Outcome:
    """The complete extractor for a file: a PDF that carries its text goes the text way, the
    cheapest and the one with exact letters; a scanned PDF or a photo goes the image way, read
    twice. Only the first page of a scanned PDF is read."""
    if media_type == "application/pdf":
        match read_pdf(data):
            case PdfText(text=text):
                return await check_delivery_note(
                    reader,
                    text,
                    order,
                    timeout=timeout,
                    attempts=attempts,
                    backoff=backoff,
                    repairer=repairer,
                    repairs=repairs,
                )
            case PdfImages(pages=pages):
                image = pages[0]
    else:
        image = Image(data, media_type)
    reading, agreed = await read_twice(viewer, image, timeout=timeout)
    return decide(reading, order, (), 0, doubtful=not agreed)
