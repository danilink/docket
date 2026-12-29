import pytest
from anthropic.types import Message

from docket.llm import ask, create_client, text_of, thinking_config, truncated
from docket.settings import Settings


def test_create_client_points_to_the_given_url() -> None:
    client = create_client("http://localhost:11434", "ollama", timeout=5)

    assert str(client.base_url) == "http://localhost:11434"
    assert client.timeout == 5


@pytest.mark.parametrize(
    ("think", "rate"),
    [
        pytest.param(False, "disabled", id="not thinking"),
        pytest.param(True, "adaptive", id="thinking"),
    ],
)
def test_thinking_config(think: bool, rate: str) -> None:
    assert thinking_config(think) == {"type": rate}


def test_text_of_joins_text_blocks_and_skips_thinking() -> None:
    message = Message.model_validate(
        {
            "id": "msg_1",
            "type": "message",
            "role": "assistant",
            "model": "some-model",
            "content": [
                {"type": "thinking", "thinking": "50 menos 48 son 2.", "signature": ""},
                {"type": "text", "text": "Faltan 2 "},
                {"type": "text", "text": "arandelas."},
            ],
            "stop_reason": "end_turn",
            "usage": {"input_tokens": 40, "output_tokens": 21},
        }
    )

    assert text_of(message) == "Faltan 2 arandelas."


def message_stopping_for(reason: str) -> Message:
    return Message.model_validate(
        {
            "id": "msg_1",
            "type": "message",
            "role": "assistant",
            "model": "some-model",
            "content": [{"type": "text", "text": "Un pedido de compra es"}],
            "stop_reason": reason,
            "usage": {"input_tokens": 20, "output_tokens": 5},
        }
    )


@pytest.mark.parametrize(
    ("reason", "expected"),
    [
        pytest.param("end_turn", False, id="finishes"),
        pytest.param("max_tokens", True, id="runs out of limit"),
    ],
)
def test_truncated(reason: str, expected: bool) -> None:
    assert truncated(message_stopping_for(reason)) is expected


@pytest.mark.llm
async def test_the_model_answers_a_question(settings: Settings) -> None:
    client = create_client(settings.model_url, settings.model_key.get_secret_value(), timeout=60)

    message = await ask(client, settings.model, "Di hola en una frase.", max_tokens=40)

    assert message.stop_reason == "end_turn"
    assert text_of(message) != ""
    assert message.usage.input_tokens > 0
    assert message.usage.output_tokens > 0


@pytest.mark.llm
async def test_with_a_short_limit_the_reply_is_truncated(settings: Settings) -> None:
    client = create_client(settings.model_url, settings.model_key.get_secret_value(), timeout=60)

    message = await ask(client, settings.model, "Explica qué es un pedido de compra.", max_tokens=5)

    assert truncated(message)
    assert message.usage.output_tokens == 5
