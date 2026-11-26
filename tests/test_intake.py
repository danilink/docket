import pytest

from docket.batch import ReadError
from docket.bench_pdfs import scanned_pdf, text_pdf
from docket.comparison import Match, NotOrdered, Shortage
from docket.documents import DeliveryNote, Line, PurchaseOrder, Sku
from docket.images import Image, render_text, size_of, system_font
from docket.intake import (
    AS_ADOPTED,
    Accepted,
    DocumentType,
    ImageOptions,
    Refused,
    ToReview,
    check_delivery_note,
    check_document,
    decide,
)
from docket.llm import Unavailable
from tests.doubles import FixedExtractor, InstantExtractor, ScriptedRepairer, ScriptedViewer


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


def test_a_note_that_corrects_itself_goes_to_review_even_if_read_right() -> None:
    outcome = decide(NOTE, ORDER, (), 0, corrected=("donde dice", "debe decir"))

    assert isinstance(outcome, ToReview)
    assert outcome.reasons == ("the note corrects itself: 'donde dice', 'debe decir'",)


async def test_checking_a_note_notices_that_it_corrects_itself() -> None:
    document = "ALBARÁN ALB-9\nnut-m6 20\nwasher-8 10\nDonde dice 20 nut-m6, debe decir 2."
    reader = FixedExtractor(NOTE.model_dump_json())

    outcome = await check_delivery_note(reader, document, ORDER, timeout=1)

    assert isinstance(outcome, ToReview)
    assert "corrects itself" in outcome.reasons[0]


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


NOTE_JSON = NOTE.model_dump_json()
OTHER_JSON = SHORT.model_dump_json()


def png() -> bytes:
    return render_text("ALBARÁN ALB-9", system_font()).data


async def check(
    viewer: ScriptedViewer,
    data: bytes,
    media_type: DocumentType,
    options: ImageOptions = AS_ADOPTED,
) -> object:
    return await check_document(
        FixedExtractor(NOTE_JSON), viewer, data, media_type, ORDER, timeout=1.0, images=options
    )


async def test_a_pdf_with_text_goes_the_text_way() -> None:
    viewer = ScriptedViewer([])
    reader = FixedExtractor(NOTE_JSON)

    outcome = await check_document(
        reader,
        viewer,
        text_pdf("ALBARÁN ALB-9\n20 nut-m6\n10 washer-8", system_font()),
        "application/pdf",
        ORDER,
        timeout=1.0,
    )

    assert isinstance(outcome, Accepted)
    assert "ALB-9" in reader.calls[0]
    assert viewer.calls == 0


async def test_a_photo_read_twice_the_same_is_accepted() -> None:
    viewer = ScriptedViewer([NOTE_JSON, NOTE_JSON])

    assert isinstance(await check(viewer, png(), "image/png"), Accepted)
    assert viewer.calls == 2


async def test_two_readings_that_differ_send_the_photo_to_review() -> None:
    outcome = await check(ScriptedViewer([NOTE_JSON, OTHER_JSON]), png(), "image/png")

    assert isinstance(outcome, ToReview)
    assert "two readings of the image differ" in outcome.reasons


async def test_a_scanned_pdf_goes_the_image_way() -> None:
    viewer = ScriptedViewer([NOTE_JSON, NOTE_JSON])

    outcome = await check(viewer, scanned_pdf("ALBARÁN ALB-9", system_font(), 1), "application/pdf")

    assert isinstance(outcome, Accepted)
    assert viewer.calls == 2


async def test_a_viewer_that_fails_refuses_the_document() -> None:
    outcome = await check(
        ScriptedViewer([Unavailable("529: Overloaded"), NOTE_JSON]), png(), "image/png"
    )

    assert outcome == Refused(("document: 529: Overloaded",))


def test_doubt_is_a_reason_for_review() -> None:
    outcome = decide(NOTE, ORDER, (), 0, doubtful=True)

    assert isinstance(outcome, ToReview)
    assert outcome.reasons == ("two readings of the image differ",)


async def test_by_default_the_first_reading_is_of_the_image_enlarged() -> None:
    viewer = ScriptedViewer([NOTE_JSON, NOTE_JSON])
    image = Image(png(), "image/png")

    await check(viewer, image.data, "image/png", ImageOptions(escalate=False))

    (width, _), (enlarged, _) = size_of(image), size_of(viewer.images[0])
    assert enlarged == 2 * width


async def test_a_single_reading_cannot_tell_a_doubtful_photo() -> None:
    viewer = ScriptedViewer([NOTE_JSON])

    outcome = await check(viewer, png(), "image/png", ImageOptions(second_reading=False))

    assert isinstance(outcome, Accepted)
    assert viewer.calls == 1


async def test_without_enlarging_the_image_goes_as_it_is() -> None:
    viewer = ScriptedViewer([NOTE_JSON, NOTE_JSON])
    image = Image(png(), "image/png")

    await check(viewer, image.data, "image/png", ImageOptions(enlarge=False))

    assert [size_of(seen) for seen in viewer.images] == [size_of(image), size_of(image)]


async def test_no_image_goes_wider_than_the_maximum_even_enlarged() -> None:
    viewer = ScriptedViewer([NOTE_JSON, NOTE_JSON])

    await check(viewer, png(), "image/png", ImageOptions(max_width=200))

    assert [size_of(seen)[0] for seen in viewer.images] == [200, 200]


async def test_as_adopted_no_image_goes_wider_than_640() -> None:
    viewer = ScriptedViewer([NOTE_JSON, NOTE_JSON])
    wide = render_text("ALBARÁN ALB-9 " * 6, system_font())

    await check(viewer, wide.data, "image/png")

    assert size_of(wide)[0] > 640
    assert [size_of(seen)[0] for seen in viewer.images] == [640, 640]


READINGS = {"right": NOTE_JSON, "short": OTHER_JSON, "broken": "not json"}


@pytest.mark.parametrize("plain", READINGS)
@pytest.mark.parametrize("enlarged", READINGS)
async def test_escalating_accepts_exactly_what_reading_twice_accepts(
    plain: str, enlarged: str
) -> None:
    twice = await check(
        ScriptedViewer([READINGS[enlarged], READINGS[plain]]),
        png(),
        "image/png",
        ImageOptions(escalate=False),
    )
    escalated = await check(
        ScriptedViewer([READINGS[plain], READINGS[enlarged]]),
        png(),
        "image/png",
        ImageOptions(escalate=True),
    )

    assert isinstance(escalated, Accepted) == isinstance(twice, Accepted)


async def test_a_first_reading_that_would_not_be_accepted_is_not_read_again() -> None:
    viewer = ScriptedViewer([OTHER_JSON])

    outcome = await check(viewer, png(), "image/png", ImageOptions(escalate=True))

    assert isinstance(outcome, ToReview)
    assert viewer.calls == 1


async def test_a_first_reading_that_would_be_accepted_is_confirmed_enlarged() -> None:
    viewer = ScriptedViewer([NOTE_JSON, NOTE_JSON])
    image = Image(png(), "image/png")

    outcome = await check(viewer, image.data, "image/png", ImageOptions(escalate=True))

    assert isinstance(outcome, Accepted)
    widths = [size_of(seen)[0] for seen in viewer.images]
    assert widths == [size_of(image)[0], 2 * size_of(image)[0]]


async def test_as_adopted_a_reading_that_would_not_be_accepted_is_read_once() -> None:
    viewer = ScriptedViewer([OTHER_JSON])

    outcome = await check(viewer, png(), "image/png")

    assert isinstance(outcome, ToReview)
    assert viewer.calls == 1
