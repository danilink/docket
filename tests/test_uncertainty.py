from docket.batch import ReadError
from docket.documents import DeliveryNote, Line, Sku
from docket.uncertainty import Calibration, agree, calibrate


def note(*lines: tuple[str, int]) -> DeliveryNote:
    return DeliveryNote(
        reference="ALB-9",
        lines=tuple(Line(sku=Sku(sku), quantity=quantity) for sku, quantity in lines),
    )


def test_the_same_note_in_another_order_agrees() -> None:
    assert agree(note(("nut-m6", 20), ("washer-8", 10)), note(("washer-8", 10), ("nut-m6", 20)))


def test_a_different_quantity_does_not_agree() -> None:
    assert not agree(note(("washer-8", 8)), note(("washer-8", 6)))


def test_two_invalid_readings_never_agree() -> None:
    invalid = ReadError(1, ("document: Invalid JSON",))

    assert not agree(invalid, invalid)


def test_calibrate_counts_each_cell() -> None:
    outcomes = [(True, True), (True, True), (True, False), (False, True), (False, False)]

    assert calibrate(outcomes) == Calibration(
        sure_and_right=2, sure_but_wrong=1, doubtful_but_right=1, doubtful_and_wrong=1
    )
