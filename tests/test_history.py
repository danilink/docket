from datetime import date
from pathlib import Path

from docket.history import History, generate_history, problems

SKUS = ("screw-m6", "nut-m6", "washer-8", "bracket-l")


def test_the_same_seed_gives_the_same_history() -> None:
    assert generate_history(7, 2026, SKUS) == generate_history(7, 2026, SKUS)


def test_another_seed_gives_another_history() -> None:
    assert generate_history(7, 2026, SKUS) != generate_history(8, 2026, SKUS)


def test_a_generated_history_has_no_problems() -> None:
    assert problems(generate_history(7, 2026, SKUS)) == ()


def test_every_order_and_delivery_falls_in_the_year() -> None:
    history = generate_history(7, 2026, SKUS)

    days = [order.day for order in history.orders] + [note.day for note in history.deliveries]
    assert all(date(2026, 1, 1) <= day <= date(2026, 12, 31) for day in days)


def test_a_delivery_that_differs_from_its_order_has_an_incident() -> None:
    history = generate_history(7, 2026, SKUS)
    orders = {order.id: order for order in history.orders}
    reported = {incident.delivery for incident in history.incidents}

    for note in history.deliveries:
        ordered = {line.sku: line.quantity for line in orders[note.order].lines}
        served = {line.sku: line.quantity for line in note.lines}
        if ordered != served:
            assert note.id in reported


def test_the_frozen_history_has_no_problems() -> None:
    frozen = Path(__file__).parent.parent / "history" / "history.json"

    history = History.model_validate_json(frozen.read_text(encoding="utf-8"))

    assert problems(history) == ()
    assert len(history.incidents) > 0
