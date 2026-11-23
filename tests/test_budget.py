from docket.budget import Allowance, BudgetedExtractor, within_budget
from docket.documents import DeliveryNote, Line, PurchaseOrder, Sku
from docket.images import render_text, system_font
from docket.intake import Refused, ToReview, check_delivery_note, check_document
from docket.llm import Rejected, Unavailable
from tests.doubles import (
    FailingExtractor,
    FixedExtractor,
    InstantExtractor,
    ScriptedRepairer,
    ScriptedViewer,
)

ORDER = PurchaseOrder(reference="PED-1", lines=(Line(sku=Sku("nut-m6"), quantity=20),))
NOTE_JSON = DeliveryNote(reference="ALB-1", lines=ORDER.lines).model_dump_json()


def test_an_allowance_lets_through_its_calls_and_no_more() -> None:
    allowance = Allowance(2)

    assert [allowance.take() for _ in range(3)] == [True, True, False]


async def test_a_call_over_the_budget_never_reaches_the_model() -> None:
    inner = InstantExtractor()
    extractor = BudgetedExtractor(inner, Allowance(1))

    assert await extractor("ALB-1") == "ALB-1"
    assert await extractor("ALB-2") == Rejected("budget of 1 calls per document spent")
    assert inner.calls == ["ALB-1"]


async def test_the_budget_stops_the_retries_and_refuses_the_note() -> None:
    inner = FailingExtractor([Unavailable("529: Overloaded")] * 3)
    budgeted = within_budget(2, inner, ScriptedViewer([]), None)

    outcome = await check_delivery_note(
        budgeted.extractor, NOTE_JSON, ORDER, timeout=1.0, attempts=3
    )

    assert isinstance(outcome, Refused)
    assert inner.calls == 2


async def test_an_image_out_of_budget_for_its_confirmation_goes_to_a_person() -> None:
    viewer = ScriptedViewer([NOTE_JSON, NOTE_JSON])
    budgeted = within_budget(1, InstantExtractor(), viewer, None)
    photo = render_text("ALBARÁN ALB-1", system_font()).data

    outcome = await check_document(
        budgeted.extractor, budgeted.viewer, photo, "image/png", ORDER, timeout=1.0
    )

    assert isinstance(outcome, ToReview)
    assert viewer.calls == 1


async def test_a_repair_over_the_budget_never_reaches_the_model() -> None:
    repairer = ScriptedRepairer([NOTE_JSON])
    budgeted = within_budget(1, FixedExtractor("not json"), ScriptedViewer([]), repairer)

    outcome = await check_delivery_note(
        budgeted.extractor,
        "ALBARÁN ALB-1",
        ORDER,
        timeout=1.0,
        repairer=budgeted.repairer,
        repairs=1,
    )

    assert isinstance(outcome, Refused)
    assert repairer.calls == []
