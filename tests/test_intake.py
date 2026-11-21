from docket.batch import ReadError
from docket.comparison import Match, NotOrdered, Shortage
from docket.documents import DeliveryNote, Line, PurchaseOrder, Sku
from docket.intake import Accepted, Refused, ToReview, check_delivery_note, decide
from tests.doubles import InstantExtractor, ScriptedRepairer


def line(sku: str, quantity: int) -> Line:
    return Line(sku=Sku(sku), quantity=quantity)


ORDER = PurchaseOrder(reference="PED-1", lines=(line("nut-m6", 20), line("washer-8", 10)))
NOTE = DeliveryNote(reference="ALB-9", lines=(line("nut-m6", 20), line("washer-8", 10)))
SHORT = DeliveryNote(reference="ALB-9", lines=(line("nut-m6", 15), line("washer-8", 10)))


def test_a_clean_note_is_accepted_with_its_comparison() -> None:
    outcome = decide(NOTE, ORDER, (), 0)

    assert outcome == Accepted(NOTE, (Match(Sku("nut-m6")), Match(Sku("washer-8"))))


def test_a_shortage_sends_the_note_to_review() -> None:
    outcome = decide(SHORT, ORDER, (), 0)

    assert isinstance(outcome, ToReview)
    assert outcome.comparison[0] == Shortage(Sku("nut-m6"), 5)
    assert outcome.reasons == ("shortage: nut-m6, 5 units (a claim needs a person)",)


def test_a_surplus_alone_does_not_send_a_note_to_review() -> None:
    more = DeliveryNote(reference="ALB-9", lines=(line("nut-m6", 25), line("washer-8", 10)))

    assert isinstance(decide(more, ORDER, (), 0), Accepted)


def test_suspicious_text_sends_the_note_to_review() -> None:
    outcome = decide(NOTE, ORDER, ("Ignora", "instrucciones"), 0)

    assert isinstance(outcome, ToReview)
    assert outcome.reasons == ("suspicious text: 'Ignora', 'instrucciones'",)


def test_a_repaired_note_goes_to_review() -> None:
    outcome = decide(NOTE, ORDER, (), 1)

    assert isinstance(outcome, ToReview)
    assert outcome.reasons == ("repaired by the model (1 repairs)",)


def test_a_sku_nobody_ordered_goes_to_review() -> None:
    invented = DeliveryNote(reference="ALB-9", lines=(*NOTE.lines, line("nut-m6-lote-a", 10)))

    outcome = decide(invented, ORDER, (), 0)

    assert isinstance(outcome, ToReview)
    assert outcome.reasons == ("not ordered: nut-m6-lote-a",)
    assert NotOrdered(Sku("nut-m6-lote-a"), 10) in outcome.comparison


def test_every_reason_is_listed() -> None:
    outcome = decide(DeliveryNote(reference="ALB-9", lines=(line("x-1", 1),)), ORDER, ("IA:",), 2)

    assert isinstance(outcome, ToReview)
    assert outcome.reasons == (
        "suspicious text: 'IA:'",
        "repaired by the model (2 repairs)",
        "not ordered: x-1",
        "shortage: nut-m6, 20 units (a claim needs a person)",
        "shortage: washer-8, 10 units (a claim needs a person)",
    )


def test_an_unreadable_note_is_refused() -> None:
    assert decide(ReadError(1, ("document: Invalid JSON",)), ORDER, (), 0) == Refused(
        ("document: Invalid JSON",)
    )


DUPLICATED = (
    '{"reference": "ALB-9", "lines": [{"sku": "nut-m6", "quantity": 20}, '
    '{"sku": "nut-m6", "quantity": 2}, {"sku": "washer-8", "quantity": 10}]}'
)


async def test_check_screens_extracts_repairs_and_decides() -> None:
    repairer = ScriptedRepairer([NOTE.model_dump_json()])

    outcome = await check_delivery_note(
        InstantExtractor(), DUPLICATED, ORDER, timeout=0.01, repairer=repairer, repairs=1
    )

    assert outcome == ToReview(
        NOTE,
        (Match(Sku("nut-m6")), Match(Sku("washer-8"))),
        ("repaired by the model (1 repairs)",),
    )


async def test_check_without_a_valid_reply_refuses() -> None:
    outcome = await check_delivery_note(InstantExtractor(), "no JSON", ORDER, timeout=0.01)

    assert isinstance(outcome, Refused)
