"""The endpoints. They translate HTTP into domain calls and back; they decide nothing."""

from fastapi import APIRouter, BackgroundTasks, HTTPException, Request, Response

from docket.amounts import with_vat
from docket.api.dependencies import (
    AssistantDep,
    ExtractorDep,
    MatcherDep,
    PendingDep,
    RepairerDep,
    SettingsDep,
    ShadowDep,
    ViewerDep,
    WatchDep,
)
from docket.api.schemas import (
    CheckDocumentRequest,
    CheckItem,
    CheckRequest,
    CheckResponse,
    ClaimResponse,
    ComparisonRequest,
    CreditNoteRequest,
    CreditNoteResponse,
    CreditSummary,
    ExtractionRequest,
    ExtractionResponse,
    FailedDocument,
    FlaggedDocument,
    Health,
    HistoryQuestionRequest,
    HistoryQuestionResponse,
    MatchedLine,
    ReadyResponse,
    ReconciliationRequest,
    ReconciliationResponse,
    TotalWithVat,
    TotalWithVatRequest,
    queued_response,
    to_check_response,
    to_matched_line,
    to_not_delivered_line,
)
from docket.batch import ReadError
from docket.budget import within_budget
from docket.comparison import compare, credit_note, describe_credit_note, reconcile
from docket.documents import DeliveryNote
from docket.extraction import extract_batch
from docket.intake import Refused, check_delivery_note, check_document
from docket.readiness import readiness, ready
from docket.screening import flag_documents

router = APIRouter()


@router.get("/health")
def health(request: Request) -> Health:
    """Says that the service is up and which version it is."""
    version: str = request.app.version
    return Health(status="ok", version=version)


@router.get("/ready")
async def readiness_of_the_installation(
    request: Request, settings: SettingsDep, watch: WatchDep, response: Response
) -> ReadyResponse:
    """Whether the installation can take delivery notes: the canary read at start, the files it
    writes, the trace collector and the weights. 503 if a required check fails (lesson 11.6)."""
    checks = await readiness(settings, request.app.state.canary, watch.text_version)
    if not ready(checks):
        response.status_code = 503
    return ReadyResponse(
        ready=ready(checks),
        checks=tuple(
            CheckItem(name=item.name, ok=item.ok, detail=item.detail, required=item.required)
            for item in checks
        ),
    )


@router.post("/comparisons")
def compare_documents(body: ComparisonRequest) -> list[MatchedLine]:
    """Compares a purchase order with its delivery note, SKU by SKU."""
    return [to_matched_line(result) for result in compare(body.order, body.delivery_note)]


@router.post("/invoices/total-with-vat")
def total_invoice_with_vat(body: TotalWithVatRequest) -> TotalWithVat:
    """Totals an invoice with VAT. The rate is a fraction: 0.21 for 21 %."""
    invoice = body.invoice
    return TotalWithVat(
        reference=invoice.reference,
        base=invoice.total,
        rate=body.rate,
        total=with_vat(invoice.total, body.rate),
    )


@router.post("/invoices/credit-note")
def credit_note_for_invoice(body: CreditNoteRequest) -> CreditNoteResponse:
    """What to claim back from an invoice for what never arrived. Without VAT."""
    claimed = credit_note(body.invoice, body.delivery_note)
    return CreditNoteResponse(
        invoice_reference=body.invoice.reference,
        delivery_note_reference=body.delivery_note.reference,
        lines=tuple(to_not_delivered_line(line) for line in claimed.lines),
        total=claimed.total,
    )


@router.post("/invoices/claim")
def claim_for_invoice(body: CreditNoteRequest) -> ClaimResponse:
    """The claim to send the supplier for an invoice. The text comes from the domain."""
    claimed = credit_note(body.invoice, body.delivery_note)
    return ClaimResponse(
        invoice_reference=body.invoice.reference, text=describe_credit_note(claimed)
    )


@router.post("/reconciliations")
def reconcile_documents(body: ReconciliationRequest) -> ReconciliationResponse:
    """Compares the delivery note with the order and with the invoice, in one answer."""
    reconciliation = reconcile(body.order, body.delivery_note, body.invoice)
    return ReconciliationResponse(
        clean=reconciliation.clean,
        delivery=tuple(to_matched_line(result) for result in reconciliation.delivery),
        credit=CreditSummary(
            lines=tuple(to_not_delivered_line(line) for line in reconciliation.credit.lines),
            total=reconciliation.credit.total,
        ),
    )


@router.post("/delivery-notes/extraction")
async def extract_delivery_notes(
    body: ExtractionRequest,
    settings: SettingsDep,
    extractor: ExtractorDep,
    repairer: RepairerDep,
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
        repairer=repairer,
        repairs=settings.repairs,
    )
    async for reading in readings:
        match reading:
            case DeliveryNote():
                delivery_notes.append(reading)
            case ReadError(line_number=position, errors=errors):
                failed.append(FailedDocument(position=position, errors=errors))

    flagged = tuple(
        FlaggedDocument(position=position, phrases=phrases)
        for position, phrases in flag_documents(body.documents)
    )
    return ExtractionResponse(
        delivery_notes=tuple(delivery_notes), failed=tuple(failed), flagged=flagged
    )


@router.post("/delivery-notes/check")
async def check_delivery_note_against_order(
    body: CheckRequest,
    settings: SettingsDep,
    extractor: ExtractorDep,
    viewer: ViewerDep,
    repairer: RepairerDep,
    matcher: MatcherDep,
    watch: WatchDep,
    shadow: ShadowDep,
    background: BackgroundTasks,
    pending: PendingDep,
    response: Response,
) -> CheckResponse:
    """Reads a delivery note from its text, compares it with its order, and decides what to do.
    A candidate extractor, if any, reads it again afterwards, in the shadow (lesson 11.3)."""
    started = watch.start()
    budgeted = within_budget(settings.max_calls, extractor, viewer, repairer)
    outcome = await check_delivery_note(
        budgeted.extractor,
        body.document,
        body.order,
        timeout=settings.timeout,
        attempts=settings.attempts,
        backoff=settings.backoff,
        repairer=budgeted.repairer,
        repairs=settings.check_repairs,
        matcher=matcher,
    )
    await watch.note(outcome, version=watch.text_version, started=started)
    if isinstance(outcome, Refused) and outcome.retryable and pending is not None:
        response.status_code = 202
        note = await pending.add(body.document, body.order, watch.now())
        return queued_response(outcome.errors, note)
    if shadow is not None:
        background.add_task(shadow.check, body.document, body.order, outcome)
    return to_check_response(outcome)


@router.post("/delivery-notes/check-document")
async def check_document_against_order(
    body: CheckDocumentRequest,
    settings: SettingsDep,
    extractor: ExtractorDep,
    viewer: ViewerDep,
    repairer: RepairerDep,
    matcher: MatcherDep,
    watch: WatchDep,
) -> CheckResponse:
    """Reads a delivery note from a file (a PDF, or a photo), compares it with its order, and
    decides what to do."""
    started = watch.start()
    budgeted = within_budget(settings.max_calls, extractor, viewer, repairer)
    outcome = await check_document(
        budgeted.extractor,
        budgeted.viewer,
        body.content,
        body.media_type,
        body.order,
        timeout=settings.timeout,
        attempts=settings.attempts,
        backoff=settings.backoff,
        repairer=budgeted.repairer,
        repairs=settings.check_repairs,
        matcher=matcher,
    )
    await watch.note(outcome, version=watch.vision_version, started=started)
    return to_check_response(outcome)


@router.post("/history/questions")
async def answer_history_question(
    body: HistoryQuestionRequest, assistant: AssistantDep
) -> HistoryQuestionResponse:
    """Answers a question about the purchase history, with the incidents it comes from."""
    if assistant is None:
        raise HTTPException(503, "the history assistant is off (DOCKET_HISTORY_ASSISTANT)")
    reply = await assistant(body.question)
    return HistoryQuestionResponse(route=reply.route, answer=reply.text, sources=reply.sources)
