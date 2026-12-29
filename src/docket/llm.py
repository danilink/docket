"""Access to the language model.

Docket talks to the model through the Anthropic SDK. By default it points to
a local model served with Ollama, which understands the same request format;
changing the URL, the model name and the key, it points to Claude.
"""

from collections.abc import Sequence
from itertools import pairwise

from anthropic import AsyncAnthropic, omit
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
