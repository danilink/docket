from docket.documents import DeliveryNote, Line, PurchaseOrder, Sku
from docket.images import render_text, system_font
from docket.intake import ImageOptions, ToReview, check_delivery_note, check_document
from docket.llm import Unavailable
from docket.matching import Matched, Unsure, resolve_skus
from tests.doubles import FixedExtractor, ScriptedViewer, TableMatcher

CATALOG = frozenset({"washer-8", "nut-m6", "washer-6"})
MATCHER = TableMatcher(
    CATALOG,
    {
        "washer-b": Matched(Sku("washer-8"), 0.75, method="lexical"),
        "nut-m6-lote-a": Matched(Sku("nut-m6"), 0.8),
        "nut-m6-lote-b": Matched(Sku("nut-m6"), 0.8),
        "washer-9": Unsure(((Sku("washer-8"), 0.7), (Sku("washer-6"), 0.69))),
        "desoyume": Unavailable("connection: refused"),
    },
)


def note(*lines: tuple[str, int]) -> DeliveryNote:
    return DeliveryNote(
        reference="ALB-1", lines=tuple(Line(sku=Sku(sku), quantity=units) for sku, units in lines)
    )


async def test_a_sku_of_the_catalog_is_left_as_it_is() -> None:
    matcher = TableMatcher(CATALOG, {})

    assert await resolve_skus(note(("washer-8", 10)), matcher) == (note(("washer-8", 10)), ())
    assert matcher.asked == []


async def test_a_sku_matched_with_confidence_is_corrected_and_says_so() -> None:
    resolved, reasons = await resolve_skus(note(("washer-b", 10)), MATCHER)

    assert resolved == note(("washer-8", 10))
    assert reasons == ("SKU corrected: washer-b -> washer-8 (lexical)",)


async def test_two_lines_that_become_the_same_sku_add_up() -> None:
    resolved, _ = await resolve_skus(note(("nut-m6-lote-a", 10), ("nut-m6-lote-b", 5)), MATCHER)

    assert resolved == note(("nut-m6", 15))


async def test_an_unsure_sku_stays_and_says_its_candidates() -> None:
    resolved, unmatched = await resolve_skus(note(("washer-9", 10)), MATCHER)

    assert resolved == note(("washer-9", 10))
    assert unmatched == ("unknown SKU washer-9; candidates: washer-8, washer-6",)


async def test_a_matcher_that_fails_leaves_the_sku_unknown() -> None:
    _, unmatched = await resolve_skus(note(("desoyume", 4)), MATCHER)

    assert unmatched == ("unknown SKU desoyume; matcher failed: connection: refused",)


async def test_a_line_with_no_units_is_not_matched() -> None:
    matcher = TableMatcher(CATALOG, {})

    await resolve_skus(note(("washer-8", 10), ("bracket-1", 0)), matcher)

    assert matcher.asked == []


async def test_a_corrected_note_goes_to_a_person_with_its_correction() -> None:
    order = PurchaseOrder(reference="PED-1", lines=(Line(sku=Sku("washer-8"), quantity=10),))
    reader = FixedExtractor(note(("washer-b", 10)).model_dump_json())

    outcome = await check_delivery_note(reader, "ALB-1", order, timeout=1.0, matcher=MATCHER)

    assert isinstance(outcome, ToReview)
    assert outcome.delivery_note == note(("washer-8", 10))
    assert outcome.reasons == ("SKU corrected: washer-b -> washer-8 (lexical)",)


async def test_an_unsure_sku_sends_the_note_to_a_person() -> None:
    order = PurchaseOrder(reference="PED-1", lines=(Line(sku=Sku("washer-8"), quantity=10),))
    reader = FixedExtractor(note(("washer-9", 10)).model_dump_json())

    outcome = await check_delivery_note(reader, "ALB-1", order, timeout=1.0, matcher=MATCHER)

    assert isinstance(outcome, ToReview)
    assert "unknown SKU washer-9; candidates: washer-8, washer-6" in outcome.reasons


async def test_a_photo_with_a_misread_sku_is_corrected_in_both_readings() -> None:
    order = PurchaseOrder(reference="PED-1", lines=(Line(sku=Sku("washer-8"), quantity=10),))
    misread = note(("washer-b", 10)).model_dump_json()
    viewer = ScriptedViewer([misread, misread])
    photo = render_text("ALBARÁN ALB-1", system_font()).data

    outcome = await check_document(
        FixedExtractor("{}"), viewer, photo, "image/png", order, timeout=1.0, matcher=MATCHER
    )

    assert isinstance(outcome, ToReview)
    assert outcome.delivery_note == note(("washer-8", 10))


async def test_reading_twice_resolves_the_skus_too() -> None:
    order = PurchaseOrder(reference="PED-1", lines=(Line(sku=Sku("washer-8"), quantity=10),))
    viewer = ScriptedViewer([note(("washer-b", 10)).model_dump_json()] * 2)
    photo = render_text("ALBARÁN ALB-1", system_font()).data

    outcome = await check_document(
        FixedExtractor("{}"),
        viewer,
        photo,
        "image/png",
        order,
        timeout=1.0,
        images=ImageOptions(escalate=False),
        matcher=MATCHER,
    )

    assert isinstance(outcome, ToReview)
