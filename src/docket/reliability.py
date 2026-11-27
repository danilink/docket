"""What Docket does when the model does not answer (lesson 11.4).

A model that is down answers at once with an error, and Docket's retries cost little. A model
that hangs is worse: every note waits its full timeout on every attempt, and while it waits,
the notes behind it wait too. A circuit breaker counts the failures in a row; past a threshold
it opens, and for a while the calls fail at once, without reaching the model. Then it lets one
call through to try: if the model answers, it closes again.

A failure here is the model not answering: a timeout or an `Unavailable`. A model that answers
badly (`Rejected`, or a reply that does not validate) has answered, and closes the breaker.
"""

import asyncio
from collections.abc import Callable
from dataclasses import dataclass
from typing import Literal

from docket.extraction import Extractor
from docket.llm import CallFailure, Unavailable

type BreakerState = Literal["closed", "open", "half_open"]


class Breaker:
    """A circuit breaker. Its state is shared by every request, as the model is."""

    def __init__(self, failures_to_open: int, cooldown: float, clock: Callable[[], float]) -> None:
        self.failures_to_open = failures_to_open
        self.cooldown = cooldown
        self._clock = clock
        self._failures = 0
        self._opened_at: float | None = None

    @property
    def state(self) -> BreakerState:
        if self._opened_at is None:
            return "closed"
        if self._clock() - self._opened_at >= self.cooldown:
            return "half_open"
        return "open"

    def allows(self) -> bool:
        """Whether a call may go to the model now: always when closed, once the cooldown is over
        to try it, never while open."""
        return self.state != "open"

    def succeeded(self) -> None:
        self._failures = 0
        self._opened_at = None

    def failed(self) -> None:
        self._failures += 1
        if self.state == "half_open" or self._failures >= self.failures_to_open:
            self._opened_at = self._clock()


@dataclass(frozen=True, slots=True)
class GuardedExtractor:
    """An `Extractor` that only calls the model while the breaker allows it. A call cut short by
    its timeout counts as a failure, and its cancellation goes on: it is never swallowed."""

    inner: Extractor
    breaker: Breaker

    async def __call__(self, text: str) -> str | CallFailure:
        if not self.breaker.allows():
            reason = "circuit open: the model failed too many times in a row"
            return Unavailable(reason, retry_now=False)
        try:
            reply = await self.inner(text)
        except asyncio.CancelledError:
            self.breaker.failed()
            raise
        if isinstance(reply, Unavailable):
            self.breaker.failed()
        else:
            self.breaker.succeeded()
        return reply
