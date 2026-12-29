"""Access to the language model.

Docket talks to the model through the Anthropic SDK. By default it points to
a local model served with Ollama, which understands the same request format;
changing the URL, the model name and the key, it points to Claude.
"""

from anthropic import AsyncAnthropic
from anthropic.types import Message, ThinkingConfigParam


def create_client(url: str, key: str, *, timeout: float) -> AsyncAnthropic:
    """Builds the client. It is created once, at the edge, and reused."""
    return AsyncAnthropic(base_url=url, api_key=key, timeout=timeout)


def thinking_config(think: bool) -> ThinkingConfigParam:
    """The `thinking` parameter of a request, depending on whether the model should think."""
    return {"type": "adaptive"} if think else {"type": "disabled"}


async def ask(
    client: AsyncAnthropic,
    model: str,
    text: str,
    *,
    max_tokens: int,
    think: bool = False,
) -> Message:
    """Sends a single user message and returns the model's full reply."""
    return await client.messages.create(
        model=model,
        max_tokens=max_tokens,
        thinking=thinking_config(think),
        messages=[{"role": "user", "content": text}],
    )


def text_of(message: Message) -> str:
    """The text of a reply: its text blocks joined together."""
    return "".join(block.text for block in message.content if block.type == "text")


def truncated(message: Message) -> bool:
    """Whether the reply stopped at the output limit, rather than because the model finished."""
    return message.stop_reason == "max_tokens"
