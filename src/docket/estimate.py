"""Back-of-the-envelope numbers for a design interview: cost, load and capacity (lesson 12.3).

Three measured inputs and three assumptions are enough. Measured, from a versioned run: the calls
and tokens a delivery note takes (lesson 6.1), and how long a call takes on the course's model.
Assumed, and said out loud as assumptions: the volume, when it arrives (working hours, a peak
over the average) and how long a paid provider takes per call, which the course never measured.

The arithmetic is the one of any service: cost is tokens times price; the peak rate is the
volume over the working seconds, times the peak factor; and the calls in flight at once are the
rate times the seconds per call (Little's law). With money in Decimal, as always.
"""

from dataclasses import dataclass
from decimal import ROUND_CEILING, Decimal

from docket.cost import ONE_MILLION, Pricing


@dataclass(frozen=True, slots=True)
class Profile:
    """What one delivery note takes, on average, as a run measured it."""

    calls: Decimal
    input_tokens: Decimal
    output_tokens: Decimal


@dataclass(frozen=True, slots=True)
class Load:
    """When the notes arrive: an assumption, said as one."""

    notes_per_month: int
    working_days: int = 22
    working_hours: int = 8
    peak_factor: Decimal = Decimal(3)
    """How much busier the busiest hour is than the average working hour."""


def monthly_cost(
    profile: Profile, load: Load, pricing: Pricing, cached_share: Decimal = Decimal(0)
) -> Decimal:
    """Dollars a month: every note's tokens at the provider's prices. `cached_share` is the part
    of the input read from the provider's prompt cache, at its own price (lesson 12.3 exercise):
    lesson 10.1 measured that 91 % of every reading is the same text."""
    cached = profile.input_tokens * cached_share
    fresh = profile.input_tokens - cached
    per_note = (
        fresh * pricing.input + cached * pricing.cached + profile.output_tokens * pricing.output
    ) / ONE_MILLION
    return per_note * load.notes_per_month


def peak_notes_per_second(load: Load) -> Decimal:
    """Notes a second in the busiest hour: the working-hours average times the peak factor."""
    working_seconds = Decimal(load.working_days * load.working_hours * 3600)
    return Decimal(load.notes_per_month) / working_seconds * load.peak_factor


def in_flight(calls_per_second: Decimal, seconds_per_call: Decimal) -> Decimal:
    """Calls waiting for the model at the same time (Little's law: L = λ·W)."""
    return calls_per_second * seconds_per_call


def servers_needed(
    calls_per_second: Decimal, seconds_per_call: Decimal, calls_at_once: int = 1
) -> int:
    """Model servers for a rate, if each serves `calls_at_once` calls at a time: the course's
    Ollama serves one (lesson 6.5)."""
    needed = in_flight(calls_per_second, seconds_per_call) / calls_at_once
    return int(needed.to_integral_value(rounding=ROUND_CEILING))
