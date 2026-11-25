"""What every call to the model spends, counted at the HTTP edge (lesson 6.1).

A delivery note can take several calls: a repair, a second reading of a handwritten note, a
question about a doubtful one. Counting in each extractor would miss the one nobody remembered.
The meter hooks to the HTTP client instead, so every reply that goes through it counts: its
call, and the tokens the Messages API reports in its `usage`.

The tokens are the ones the serving model reports, with its own tokenizer: with another model,
the same text is another number of tokens, and an image much more so.
"""

import json

import httpx2

from docket.cost import NOTHING, Spend, Usage


def usage_in(body: object) -> Usage | None:
    """The usage of a Messages API reply; None if the body has none, like an error."""
    match body:
        case {
            "usage": {
                "input_tokens": int(read),
                "output_tokens": int(written),
                "cache_read_input_tokens": int(cached),
            }
        }:
            return Usage(read, written, cached)
        case {"usage": {"input_tokens": int(read), "output_tokens": int(written)}}:
            return Usage(read, written)
        case _:
            return None


class Meter:
    """Adds up the spend of every reply that goes through the clients it builds."""

    def __init__(self) -> None:
        self._spent = NOTHING

    async def on_response(self, response: httpx2.Response) -> None:
        await response.aread()
        try:
            body: object = response.json()
        except json.JSONDecodeError:
            body = None
        usage = usage_in(body)
        self._spent += Spend(1, usage if usage is not None else Usage(0, 0))

    def take(self) -> Spend:
        """What was spent since the last time, and start again from nothing."""
        spent, self._spent = self._spent, NOTHING
        return spent

    def client(
        self, *, timeout: float = 300, transport: httpx2.AsyncBaseTransport | None = None
    ) -> httpx2.AsyncClient:
        """An HTTP client whose replies this meter counts; give it to the SDK."""
        return httpx2.AsyncClient(
            timeout=timeout, transport=transport, event_hooks={"response": [self.on_response]}
        )
