from docket.lines import (
    delivery_status,
    merge_delivery_notes,
    pending_skus,
    record_discrepancy,
    register_delivery,
)


def test_register_delivery_subtracts_what_was_received() -> None:
    order = {"screw-m6": 20, "washer-8": 50}

    pending = register_delivery(order, "washer-8", 48)

    assert pending == {"screw-m6": 20, "washer-8": 2}


def test_register_delivery_does_not_modify_the_order() -> None:
    order = {"screw-m6": 20, "washer-8": 50}

    register_delivery(order, "washer-8", 48)

    assert order == {"screw-m6": 20, "washer-8": 50}


def test_record_discrepancy_starts_from_scratch_on_each_call() -> None:
    assert record_discrepancy("washer-8") == ["washer-8"]
    assert record_discrepancy("nut-m6") == ["nut-m6"]


def test_record_discrepancy_does_not_modify_the_given_list() -> None:
    previous = ["washer-8"]

    all_skus = record_discrepancy("nut-m6", previous)

    assert all_skus == ["washer-8", "nut-m6"]
    assert previous == ["washer-8"]


def test_delivery_status_tells_zero_from_missing() -> None:
    delivery_note = {"screw-m6": 20, "nut-m6": 0}

    assert delivery_status(delivery_note, "screw-m6") == "received 20 units"
    assert delivery_status(delivery_note, "nut-m6") == "received 0 units"
    assert delivery_status(delivery_note, "washer-8") == "not in the delivery note"


def test_merge_delivery_notes_adds_up_and_keeps_the_skus_of_both() -> None:
    first = {"screw-m6": 10, "washer-8": 48}
    second = {"screw-m6": 10, "nut-m6": 30}

    total = merge_delivery_notes(first, second)

    assert total == {"screw-m6": 20, "washer-8": 48, "nut-m6": 30}
    assert first == {"screw-m6": 10, "washer-8": 48}
    assert second == {"screw-m6": 10, "nut-m6": 30}


def test_pending_skus_counts_what_is_missing_as_zero() -> None:
    order = {"screw-m6": 20, "washer-8": 50, "nut-m6": 30}
    delivery_note = {"screw-m6": 20, "washer-8": 48}

    assert pending_skus(order, delivery_note) == ["washer-8", "nut-m6"]
    assert order == {"screw-m6": 20, "washer-8": 50, "nut-m6": 30}
    assert delivery_note == {"screw-m6": 20, "washer-8": 48}
