"""Running Docket on the golden dataset (lessons 5.2 and 5.3).

`run_case` puts one case through the complete extractor, the way the API would, and turns what
came out into a `CaseResult` for the metrics. A text case goes through `check_delivery_note`;
any other kind, through `check_document`.
"""

import time
from collections.abc import Callable
from pathlib import Path

from docket.budget import within_budget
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
from docket.matching import SkuMatcher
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
    max_calls: int | None = None,
    matcher: SkuMatcher | None = None,
    clock: Clock = time.perf_counter,
) -> CaseResult:
    """One case of the golden dataset through the complete extractor, timed; with `max_calls`,
    within that budget of model calls (lesson 6.6)."""
    path = folder / case.file
    if max_calls is not None:
        budgeted = within_budget(max_calls, reader, viewer, repairer)
        reader, viewer, repairer = budgeted.extractor, budgeted.viewer, budgeted.repairer
    start = clock()
    if case.kind == "text":
        outcome = await check_delivery_note(
            reader,
            path.read_text(encoding="utf-8"),
            case.order,
            timeout=timeout,
            repairer=repairer,
            repairs=repairs,
            matcher=matcher,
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
            matcher=matcher,
        )
    return to_result(case, outcome, clock() - start)
