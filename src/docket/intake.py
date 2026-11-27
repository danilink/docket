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
from docket.images import Image, fit_width
from docket.llm import CallFailure, Rejected, Unavailable
from docket.matching import SkuMatcher, resolve_skus
from docket.pdfs import PdfImages, PdfText, read_pdf
from docket.preprocess import upscale
from docket.screening import corrections, screen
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
    retryable: bool = False
    """Refused because the model did not answer, not because of the note (lesson 11.4)."""


type Outcome = Accepted | ToReview | Refused


def decide(
    reading: Reading,
    order: PurchaseOrder,
    phrases: Sequence[str],
    repairs: int,
    *,
    doubtful: bool = False,
    catalog_reasons: Sequence[str] = (),
    corrected: Sequence[str] = (),
) -> Outcome:
    """What Docket does with a reading, given its order, the suspicious phrases of its document,
    the repairs it took and whether two readings of its image disagreed (lesson 4.6). A pure
    function: every rule of the decision is here."""
    match reading:
        case ReadError(errors=errors, retryable=retryable):
            return Refused(errors, retryable)
        case DeliveryNote():
            comparison = tuple(compare(order, reading))
            reasons: list[str] = []
            if phrases:
                reasons.append("suspicious text: " + ", ".join(repr(p) for p in phrases))
            if repairs:
                reasons.append(f"repaired by the model ({repairs} repairs)")
            if doubtful:
                reasons.append("two readings of the image differ")
            if corrected:
                reasons.append("the note corrects itself: " + ", ".join(repr(p) for p in corrected))
            reasons.extend(catalog_reasons)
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
    matcher: SkuMatcher | None = None,
) -> Outcome:
    """Screens, extracts, repairs and compares one delivery note, and decides what to do; with a
    matcher, its SKUs are resolved against the catalog first (lesson 7.6)."""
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
    reading, catalog_reasons = await resolve_skus(reading, matcher)
    return decide(
        reading,
        order,
        phrases,
        used,
        catalog_reasons=catalog_reasons,
        corrected=corrections(document),
    )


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


@dataclass(frozen=True, slots=True)
class ImageOptions:
    """How an image goes to the model (lesson 6.2). The defaults are what lessons 4.4 and 4.5
    adopted; each one has its price in the cost profile of lesson 6.1."""

    enlarge: bool = True
    """Read the image upscaled, which reads small letters better (4.4) for four times the pixels."""
    second_reading: bool = True
    """Read it again as it is, to tell a doubtful reading (4.5): twice the calls."""
    max_width: int | None = 640
    """No image goes wider than this, enlarged or not; None, no limit. 640 since lesson 6.2: half
    the tokens of the images, the same exact readings, three cases lost and three won."""
    escalate: bool = True
    """Read the image as it is first, and enlarged only if the first reading would be accepted
    (lesson 6.4): the second reading is there not to accept a doubtful one, so a document that
    goes to a person anyway does not need it. It accepts exactly what reading twice accepts.
    Adopted in lesson 6.4: the same documents accepted, 17 % fewer input tokens. It needs
    `second_reading`: without it there is nothing to escalate to."""


AS_ADOPTED = ImageOptions()
"""The options adopted: enlarged and read twice (4.4, 4.5), at most 640 pixels wide (6.2), the
enlarged reading only to confirm an acceptance (6.4)."""


def _sized(options: ImageOptions, image: Image) -> Image:
    return image if options.max_width is None else fit_width(image, options.max_width)


async def escalate_image(
    viewer: ImageReader,
    image: Image,
    order: PurchaseOrder,
    options: ImageOptions,
    *,
    timeout: float,
    matcher: SkuMatcher | None = None,
) -> Outcome:
    """The cheap reading first; the expensive one only to confirm a reading that would be
    accepted. Two readings that agree are the same delivery note, so they decide the same: the
    documents accepted are those that reading twice would accept. A confirmation that could not
    be read (a failed call, a spent budget) leaves the cheap reading, doubtful, for a person."""

    first, catalog_reasons = await resolve_skus(
        await _read(viewer, _sized(options, image), timeout), matcher
    )
    cheap = decide(first, order, (), 0, catalog_reasons=catalog_reasons)
    if not isinstance(cheap, Accepted):
        return cheap
    second = await _read(
        viewer, _sized(options, upscale(image) if options.enlarge else image), timeout
    )
    if isinstance(second, ReadError):
        return decide(first, order, (), 0, doubtful=True)
    second, catalog_reasons = await resolve_skus(second, matcher)
    return decide(
        second, order, (), 0, doubtful=not agree(first, second), catalog_reasons=catalog_reasons
    )


async def read_image_as(
    viewer: ImageReader, image: Image, options: ImageOptions, *, timeout: float
) -> tuple[Reading, bool]:
    """The reading of an image as the options say, and whether a second reading agrees with it;
    without a second reading there is nothing to disagree with."""

    reading = await _read(
        viewer, _sized(options, upscale(image) if options.enlarge else image), timeout
    )
    if not options.second_reading:
        return reading, True
    second = await _read(viewer, _sized(options, image), timeout)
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
    images: ImageOptions = AS_ADOPTED,
    matcher: SkuMatcher | None = None,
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
                    matcher=matcher,
                )
            case PdfImages(pages=pages):
                image = pages[0]
    else:
        image = Image(data, media_type)
    if images.escalate and images.second_reading:
        return await escalate_image(viewer, image, order, images, timeout=timeout, matcher=matcher)
    reading, agreed = await read_image_as(viewer, image, images, timeout=timeout)
    reading, catalog_reasons = await resolve_skus(reading, matcher)
    return decide(reading, order, (), 0, doubtful=not agreed, catalog_reasons=catalog_reasons)
