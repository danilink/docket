from decimal import Decimal

from docket.cost import PRICES
from docket.estimate import (
    Load,
    Profile,
    in_flight,
    monthly_cost,
    peak_notes_per_second,
    servers_needed,
)

TEXT = Profile(calls=Decimal("1.1"), input_tokens=Decimal(504), output_tokens=Decimal(80))
MILLION = Load(1_000_000)


def test_a_month_of_notes_costs_its_tokens_at_the_prices() -> None:
    haiku = monthly_cost(TEXT, MILLION, PRICES["claude-haiku-5-5"])

    assert haiku == Decimal("90.4")
    assert monthly_cost(TEXT, MILLION, PRICES["lfm3:1.7b-q4_K_M"]) == 0


def test_the_peak_is_the_working_hours_average_times_the_factor() -> None:
    peak = peak_notes_per_second(MILLION)

    assert round(peak, 2) == Decimal("4.73")
    assert peak_notes_per_second(Load(1_000_000, peak_factor=Decimal(1))) * 3 == peak


def test_calls_in_flight_follow_littles_law() -> None:
    assert in_flight(Decimal(5), Decimal(2)) == 10


def test_servers_are_rounded_up() -> None:
    assert servers_needed(Decimal("5.2"), Decimal("12.4")) == 65
    assert servers_needed(Decimal("5.2"), Decimal("12.4"), calls_at_once=4) == 17
