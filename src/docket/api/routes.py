"""The endpoints. They translate HTTP into domain calls and back; they decide nothing."""

from fastapi import APIRouter, HTTPException, Request

from docket.api.dependencies import ExtractorDep, SettingsDep
from docket.api.schemas import (
    ComparisonRequest,
    ExtractionRequest,
    ExtractionResponse,
    FailedDocument,
    Health,
    MatchedLine,
    to_matched_line,
)
from docket.batch import ReadError
from docket.comparison import compare
from docket.documents import DeliveryNote
from docket.extraction import extract_batch

router = APIRouter()


@router.get("/health")
def health(request: Request) -> Health:
    """Says that the service is up and which version it is."""
    version: str = request.app.version
    return Health(status="ok", version=version)


@router.post("/comparisons")
def compare_documents(body: ComparisonRequest) -> list[MatchedLine]:
    """Compares a purchase order with its delivery note, SKU by SKU."""
    return [to_matched_line(result) for result in compare(body.order, body.delivery_note)]


@router.post("/delivery-notes/extraction")
async def extract_delivery_notes(
    body: ExtractionRequest, settings: SettingsDep, extractor: ExtractorDep
) -> ExtractionResponse:
    """Extracts a delivery note from each document. Failures do not stop the rest."""
    if len(body.documents) > settings.max_documents:
        raise HTTPException(
            status_code=422,
            detail=f"At most {settings.max_documents} documents are accepted per request.",
        )

    delivery_notes: list[DeliveryNote] = []
    failed: list[FailedDocument] = []

    readings = extract_batch(
        extractor,
        body.documents,
        concurrency=settings.concurrency,
        timeout=settings.timeout,
        attempts=settings.attempts,
        backoff=settings.backoff,
    )
    async for reading in readings:
        match reading:
            case DeliveryNote():
                delivery_notes.append(reading)
            case ReadError(line_number=position, errors=errors):
                failed.append(FailedDocument(position=position, errors=errors))

    return ExtractionResponse(delivery_notes=tuple(delivery_notes), failed=tuple(failed))
