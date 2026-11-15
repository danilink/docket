"""Access to the language model.

Docket talks to the model through the Anthropic SDK. By default it points to
a local model served with Ollama, which understands the same request format;
changing the URL, the model name and the key, it points to Claude.
"""

import time
from collections.abc import AsyncIterable, Callable, Sequence
from dataclasses import dataclass
from itertools import pairwise

from anthropic import AsyncAnthropic, omit
from anthropic.lib.streaming import ParsedMessageStreamEvent
from anthropic.types import Message, MessageParam, ThinkingConfigParam

from docket.cost import Usage


def create_client(url: str, key: str, *, timeout: float) -> AsyncAnthropic:
    """Builds the client. It is created once, at the edge, and reused."""
    return AsyncAnthropic(base_url=url, api_key=key, timeout=timeout)


def thinking_config(think: bool) -> ThinkingConfigParam:
    """The `thinking` parameter of a request, depending on whether the model should think."""
    return {"type": "adaptive"} if think else {"type": "disabled"}


def check_turns(history: Sequence[MessageParam]) -> None:
    """Enforces the shape every provider requires: the user starts and ends, and turns alternate.

    Ollama silently accepts other shapes; Claude rejects them. Checking here makes
    Docket behave the same with both. An invalid shape is a programming error,
    not an expected failure: that is why it raises.
    """
    if not history:
        raise ValueError("the conversation is empty")
    if history[0]["role"] != "user":
        raise ValueError("the conversation must start with a user message")
    for previous, following in pairwise(history):
        if previous["role"] == following["role"]:
            raise ValueError(f"there are two consecutive messages with role {following['role']!r}")
    if history[-1]["role"] != "user":
        raise ValueError("the last message must be from the user")


async def converse(
    client: AsyncAnthropic,
    model: str,
    history: Sequence[MessageParam],
    *,
    max_tokens: int,
    system_prompt: str | None = None,
    think: bool = False,
    stop_sequences: Sequence[str] = (),
) -> Message:
    """Sends the whole conversation and returns the model's next reply.

    The model remembers nothing: every call carries the full history.
    """
    check_turns(history)
    return await client.messages.create(
        model=model,
        max_tokens=max_tokens,
        system=system_prompt if system_prompt is not None else omit,
        thinking=thinking_config(think),
        stop_sequences=list(stop_sequences) if stop_sequences else omit,
        messages=list(history),
    )


async def ask(
    client: AsyncAnthropic,
    model: str,
    text: str,
    *,
    max_tokens: int,
    think: bool = False,
) -> Message:
    """Sends a single user message and returns the model's full reply."""
    return await converse(
        client,
        model,
        [{"role": "user", "content": text}],
        max_tokens=max_tokens,
        think=think,
    )


def continue_conversation(
    history: Sequence[MessageParam], reply: Message, following: str
) -> list[MessageParam]:
    """A new conversation: the previous one, the model's reply and the next message."""
    return [
        *history,
        {"role": "assistant", "content": reply.content},
        {"role": "user", "content": following},
    ]


def trim(history: Sequence[MessageParam], turns: int) -> list[MessageParam]:
    """The last `turns` user messages, with the replies between them.

    The result still starts and ends with the user.
    """
    if turns < 1:
        raise ValueError("at least one turn must be kept")
    from_user = [position for position, message in enumerate(history) if message["role"] == "user"]
    if len(from_user) <= turns:
        return list(history)
    return list(history[from_user[-turns] :])


def text_of(message: Message) -> str:
    """The text of a reply: its text blocks joined together."""
    return "".join(block.text for block in message.content if block.type == "text")


def truncated(message: Message) -> bool:
    """Whether the reply stopped at the output limit, rather than because the model finished."""
    return message.stop_reason == "max_tokens"


def usage_of(message: Message) -> Usage:
    """The usage of a reply, translated into a Docket type that does not depend on the SDK."""
    return Usage(message.usage.input_tokens, message.usage.output_tokens)


type Clock = Callable[[], float]
"""A function that returns seconds. In production, `time.perf_counter`."""


@dataclass(frozen=True, slots=True)
class Timings:
    """How long a call took, in seconds since it was sent."""

    first_token: float | None
    """Until the first generated chunk, text or thinking."""

    first_text: float | None
    """Until the first visible text chunk. When thinking, it arrives after the first token."""

    total: float
    """Until the whole reply has arrived."""


def output_speed(usage: Usage, timings: Timings) -> float | None:
    """Output tokens per second while they were generated, or None if it cannot be known."""
    if timings.first_token is None or timings.total <= timings.first_token:
        return None
    return usage.output / (timings.total - timings.first_token)


class Stopwatch:
    """Times a call: when the first token, the first text and the end arrive."""

    def __init__(self, clock: Clock = time.perf_counter) -> None:
        self._clock = clock
        self._start = clock()
        self._first_token: float | None = None
        self._first_text: float | None = None

    def chunk_received(self, *, is_text: bool) -> None:
        if self._first_token is not None and (self._first_text is not None or not is_text):
            return
        instant = self._clock() - self._start
        if self._first_token is None:
            self._first_token = instant
        if is_text and self._first_text is None:
            self._first_text = instant

    def stop(self) -> Timings:
        return Timings(self._first_token, self._first_text, self._clock() - self._start)


type StreamEvent = ParsedMessageStreamEvent[None]
"""A stream event, as the SDK delivers it."""


async def consume(
    events: AsyncIterable[StreamEvent],
    stopwatch: Stopwatch,
    on_text: Callable[[str], None],
) -> None:
    """Walks the events of a stream: records the timings and delivers each text chunk."""
    async for event in events:
        if event.type != "content_block_delta":
            continue
        if event.delta.type == "text_delta":
            stopwatch.chunk_received(is_text=True)
            on_text(event.delta.text)
        else:
            stopwatch.chunk_received(is_text=False)


async def converse_streaming(
    client: AsyncAnthropic,
    model: str,
    history: Sequence[MessageParam],
    *,
    max_tokens: int,
    system_prompt: str | None = None,
    think: bool = False,
    on_text: Callable[[str], None] = lambda _: None,
    clock: Clock = time.perf_counter,
) -> tuple[Message, Timings]:
    """Like `converse`, but receives the reply in chunks as it is generated.

    Each text chunk is handed to `on_text` as soon as it arrives. It returns the
    whole reply, just like `converse`, and how long it took.
    """
    check_turns(history)
    stopwatch = Stopwatch(clock)
    async with client.messages.stream(
        model=model,
        max_tokens=max_tokens,
        system=system_prompt if system_prompt is not None else omit,
        thinking=thinking_config(think),
        messages=list(history),
    ) as stream:
        await consume(stream, stopwatch, on_text)
        message = await stream.get_final_message()
    return message, stopwatch.stop()
