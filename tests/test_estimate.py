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


def test_cached_input_costs_its_own_price_and_output_does_not_change() -> None:
    sonnet = PRICES["claude-sonnet-5-5"]

    plain = monthly_cost(TEXT, MILLION, sonnet)
    cached = monthly_cost(TEXT, MILLION, sonnet, cached_share=Decimal("0.91"))

    assert plain == Decimal("1808")
    assert round(cached, 2) == Decimal("936.58")
    assert monthly_cost(TEXT, MILLION, sonnet, cached_share=Decimal(1)) == Decimal("850.4")
