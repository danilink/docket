from decimal import Decimal

from hypothesis import given
from hypothesis import strategies as st

from docket.cost import PRICES, Pricing, Usage, cost, pricing_for, total

OPUS = PRICES["claude-opus-5-5"]


def test_cost_adds_input_and_output_at_their_price() -> None:
    # 113 x 4 $ + 87 x 20 $ = 2,192 $ per million tokens
    assert cost(Usage(113, 87), OPUS) == Decimal("0.002192")


def test_a_local_model_costs_no_money() -> None:
    assert cost(Usage(113, 87), PRICES["lfm3:1.7b-q4_K_M"]) == 0


def test_pricing_for_a_known_model() -> None:
    assert pricing_for("claude-opus-5-5") == OPUS


def test_pricing_for_an_unknown_model_is_none() -> None:
    assert pricing_for("a-model-that-does-not-exist") is None


def test_total_adds_up_the_usages() -> None:
    assert total([Usage(48, 40), Usage(113, 40), Usage(178, 38)]) == Usage(339, 118)


def test_total_of_nothing_is_zero() -> None:
    assert total([]) == Usage(0, 0)


tokens = st.integers(min_value=0, max_value=1_000_000)
usages = st.builds(Usage, tokens, tokens, tokens)
prices = st.decimals(min_value=0, max_value=100, places=2)
prices = st.builds(Pricing, prices, prices, prices)


@given(first=usages, second=usages, pricing=prices)
def test_the_cost_of_two_calls_is_the_sum_of_their_costs(
    first: Usage, second: Usage, pricing: Pricing
) -> None:
    assert cost(first + second, pricing) == cost(first, pricing) + cost(second, pricing)


@given(usage=usages, pricing=prices)
def test_the_cost_is_never_negative(usage: Usage, pricing: Pricing) -> None:
    assert cost(usage, pricing) >= 0


def test_cached_tokens_add_up_too() -> None:
    assert Usage(10, 2, cached=100) + Usage(5, 1, cached=50) == Usage(15, 3, cached=150)


def test_input_read_from_the_cache_costs_its_own_price() -> None:
    # a text delivery note: 486 processed, 220 read from the cache, 60 written
    # 486 x 4 $ + 220 x 0.20 $ + 60 x 20 $ = 3,188 $ per million tokens
    assert cost(Usage(486, 60, cached=220), OPUS) == Decimal("0.003188")


def test_every_paid_model_reads_the_cache_for_less_than_it_processes() -> None:
    paid = [pricing for pricing in PRICES.values() if pricing.input > 0]

    assert paid
    assert all(pricing.cached < pricing.input for pricing in paid)
