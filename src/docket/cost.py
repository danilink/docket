"""What a call to a language model costs.

Paid providers charge per input token and per output token, at different prices.
This module computes that cost with Decimal, like any other amount.
It knows nothing about the SDK: it receives the usage already translated.
"""

from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from decimal import Decimal

ONE_MILLION = Decimal(1_000_000)


@dataclass(frozen=True, slots=True)
class Usage:
    """Tokens spent by a call. `input` are the input tokens processed in full; `cached`, the ones
    read from the server's cache of a previous request (lesson 10.1). The Messages API reports
    them apart, and they are billed apart: a cache read costs a fraction of an input token."""

    input: int
    output: int
    cached: int = 0

    def __add__(self, other: "Usage") -> "Usage":
        return Usage(
            self.input + other.input, self.output + other.output, self.cached + other.cached
        )


@dataclass(frozen=True, slots=True)
class Pricing:
    """Price in dollars per million tokens, as providers publish it. `cached` is the price of an
    input token read from the cache (lesson 10.1 exercise): a fraction of `input`."""

    input: Decimal
    output: Decimal
    cached: Decimal


# Prices published by Anthropic, in dollars per million tokens, as of 2026-11-26. Cache reads
# cost 0.05 times the input price on Opus 5.5 and Sonnet 5.5, and 0.1 times on Haiku 5.5. They
# change: check them on the provider's pricing page before using them.
PRICES: Mapping[str, Pricing] = {
    "lfm3:1.7b-q4_K_M": Pricing(Decimal("0"), Decimal("0"), Decimal("0")),
    "claude-haiku-5-5": Pricing(Decimal("0.10"), Decimal("0.50"), Decimal("0.01")),
    "claude-sonnet-5-5": Pricing(Decimal("2"), Decimal("10"), Decimal("0.10")),
    "claude-opus-5-5": Pricing(Decimal("4"), Decimal("20"), Decimal("0.20")),
}


@dataclass(frozen=True, slots=True)
class Spend:
    """Calls made and tokens spent: what a delivery note costs, whatever the price (lesson 6.1)."""

    calls: int
    usage: Usage

    def __add__(self, other: "Spend") -> "Spend":
        return Spend(self.calls + other.calls, self.usage + other.usage)


NOTHING = Spend(0, Usage(0, 0))


def pricing_for(model: str) -> Pricing | None:
    """The pricing of a model, or None if it is not in the table."""
    return PRICES.get(model)


def cost(usage: Usage, pricing: Pricing) -> Decimal:
    """Dollars that a usage costs, without rounding: the cached input at its own price."""
    paid = (
        usage.input * pricing.input + usage.cached * pricing.cached + usage.output * pricing.output
    )
    return paid / ONE_MILLION


def total(usages: Iterable[Usage]) -> Usage:
    """The sum of several usages, for example the turns of a conversation."""
    accumulated = Usage(0, 0)
    for usage in usages:
        accumulated += usage
    return accumulated
