from docket.comparison import (
    Match,
    NotOrdered,
    Shortage,
    Surplus,
    compare,
    compare_line,
    describe,
    pending_skus,
)
from docket.documents import DeliveryNote, Line, PurchaseOrder, Sku

SCREW = Sku("screw-m6")
WASHER = Sku("washer-8")
NUT = Sku("nut-m6")

ORDER = PurchaseOrder(
    reference="PED-1042",
    lines=(Line(sku=SCREW, quantity=20), Line(sku=WASHER, quantity=50)),
)


def test_compare_line_gives_one_result_per_case() -> None:
    assert compare_line(WASHER, 50, 50) == Match(WASHER)
    assert compare_line(WASHER, 50, 48) == Shortage(WASHER, 2)
    assert compare_line(WASHER, 50, 55) == Surplus(WASHER, 5)


def test_describe_covers_every_result() -> None:
    assert describe(Match(WASHER)) == "washer-8: matches"
    assert describe(Shortage(WASHER, 2)) == "washer-8: 2 short"
    assert describe(Surplus(WASHER, 5)) == "washer-8: 5 over"
    assert describe(NotOrdered(NUT, 30)) == "nut-m6: 30 not ordered"


def test_pending_skus_counts_missing_as_zero() -> None:
    delivery_note = DeliveryNote(reference="ALB-7731", lines=(Line(sku=SCREW, quantity=20),))

    assert pending_skus(ORDER, delivery_note) == [WASHER]


def test_compare_includes_what_is_missing_and_what_nobody_ordered() -> None:
    delivery_note = DeliveryNote(
        reference="ALB-7731",
        lines=(Line(sku=SCREW, quantity=20), Line(sku=NUT, quantity=30)),
    )

    assert compare(ORDER, delivery_note) == [
        Match(SCREW),
        Shortage(WASHER, 50),
        NotOrdered(NUT, 30),
    ]
