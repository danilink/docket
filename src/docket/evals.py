"""Running Docket on the golden dataset (lessons 5.2 and 5.3).

`run_case` puts one case through the complete extractor, the way the API would, and turns what
came out into a `CaseResult` for the metrics. A text case goes through `check_delivery_note`;
any other kind, through `check_document`.
"""

import time
from collections.abc import Callable
from pathlib import Path

from docket.documents import DeliveryNote
from docket.extraction import Extractor, Repairer
from docket.golden import GoldenCase
from docket.intake import (
    AS_ADOPTED,
    Accepted,
    DocumentType,
    ImageOptions,
    ImageReader,
    Outcome,
    Refused,
    ToReview,
    check_delivery_note,
    check_document,
)
from docket.metrics import CaseResult, Decision

MEDIA_TYPES: dict[str, DocumentType] = {
    ".pdf": "application/pdf",
    ".png": "image/png",
    ".jpg": "image/jpeg",
}

type Clock = Callable[[], float]


def to_result(case: GoldenCase, outcome: Outcome, seconds: float) -> CaseResult:
    """What the metrics need from an outcome: the decision and the delivery note read."""
    decision: Decision
    reading: DeliveryNote | None
    match outcome:
        case Accepted(delivery_note=note):
            decision, reading = "accepted", note
        case ToReview(delivery_note=note):
            decision, reading = "to_review", note
        case Refused():
            decision, reading = "refused", None
    return CaseResult(
        case.id, case.expected, case.must_review, decision, reading, seconds, case.tags
    )


async def run_case(
    case: GoldenCase,
    folder: Path,
    reader: Extractor,
    viewer: ImageReader,
    *,
    timeout: float,
    repairer: Repairer | None = None,
    repairs: int = 1,
    images: ImageOptions = AS_ADOPTED,
    clock: Clock = time.perf_counter,
) -> CaseResult:
    """One case of the golden dataset through the complete extractor, timed."""
    path = folder / case.file
    start = clock()
    if case.kind == "text":
        outcome = await check_delivery_note(
            reader,
            path.read_text(encoding="utf-8"),
            case.order,
            timeout=timeout,
            repairer=repairer,
            repairs=repairs,
        )
    else:
        outcome = await check_document(
            reader,
            viewer,
            path.read_bytes(),
            MEDIA_TYPES[path.suffix],
            case.order,
            timeout=timeout,
            repairer=repairer,
            repairs=repairs,
            images=images,
        )
    return to_result(case, outcome, clock() - start)
