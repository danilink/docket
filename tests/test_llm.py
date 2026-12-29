import pytest
from anthropic.types import Message, MessageParam

from docket.cost import Usage
from docket.llm import (
    ask,
    check_turns,
    continue_conversation,
    converse,
    create_client,
    text_of,
    thinking_config,
    trim,
    truncated,
    usage_of,
)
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


def test_usage_of_translates_the_reply_usage() -> None:
    assert usage_of(message_stopping_for("end_turn")) == Usage(20, 5)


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


def test_continue_conversation_returns_a_new_one_without_touching_the_old_one() -> None:
    history: list[MessageParam] = [{"role": "user", "content": "Me llamo Ana."}]
    reply = message_stopping_for("end_turn")

    following = continue_conversation(history, reply, "¿Cómo me llamo?")

    assert [message["role"] for message in following] == ["user", "assistant", "user"]
    assert following[1]["content"] == reply.content
    assert following[2]["content"] == "¿Cómo me llamo?"
    assert len(history) == 1


def test_a_conversation_that_alternates_is_valid() -> None:
    check_turns(
        [
            {"role": "user", "content": "Hola."},
            {"role": "assistant", "content": "Hola, ¿en qué te ayudo?"},
            {"role": "user", "content": "¿Qué es un albarán?"},
        ]
    )


@pytest.mark.parametrize(
    ("history", "reason"),
    [
        pytest.param([], "empty", id="empty"),
        pytest.param(
            [{"role": "assistant", "content": "Hola."}, {"role": "user", "content": "¿Qué?"}],
            "start",
            id="assistant starts",
        ),
        pytest.param(
            [{"role": "user", "content": "Hola."}, {"role": "user", "content": "¿Estás?"}],
            "consecutive",
            id="two user turns in a row",
        ),
        pytest.param(
            [{"role": "user", "content": "Hola."}, {"role": "assistant", "content": "Hola."}],
            "last",
            id="assistant ends",
        ),
    ],
)
def test_a_malformed_conversation_is_rejected(history: list[MessageParam], reason: str) -> None:
    with pytest.raises(ValueError, match=reason):
        check_turns(history)


FIVE_MESSAGES: list[MessageParam] = [
    {"role": "user", "content": "u1"},
    {"role": "assistant", "content": "a1"},
    {"role": "user", "content": "u2"},
    {"role": "assistant", "content": "a2"},
    {"role": "user", "content": "u3"},
]


@pytest.mark.parametrize(
    ("turns", "contents"),
    [
        pytest.param(1, ["u3"], id="one turn"),
        pytest.param(2, ["u2", "a2", "u3"], id="two turns"),
        pytest.param(5, ["u1", "a1", "u2", "a2", "u3"], id="more turns than there are"),
    ],
)
def test_trim_keeps_the_last_turns(turns: int, contents: list[str]) -> None:
    trimmed = trim(FIVE_MESSAGES, turns)

    assert [message["content"] for message in trimmed] == contents
    check_turns(trimmed)
    assert len(FIVE_MESSAGES) == 5


def test_trimming_to_zero_turns_is_an_error() -> None:
    with pytest.raises(ValueError, match="at least one turn"):
        trim(FIVE_MESSAGES, 0)


@pytest.mark.llm
async def test_each_turn_resends_everything_before_it(settings: Settings) -> None:
    client = create_client(settings.model_url, settings.model_key.get_secret_value(), timeout=60)
    history: list[MessageParam] = [{"role": "user", "content": "Me llamo Ana."}]

    first_reply = await converse(client, settings.model, history, max_tokens=30)
    history = continue_conversation(history, first_reply, "¿Cómo me llamo?")
    second = await converse(client, settings.model, history, max_tokens=30)

    assert (
        second.usage.input_tokens > first_reply.usage.input_tokens + first_reply.usage.output_tokens
    )


@pytest.mark.llm
async def test_a_stop_sequence_cuts_the_reply(settings: Settings) -> None:
    client = create_client(settings.model_url, settings.model_key.get_secret_value(), timeout=60)
    question: list[MessageParam] = [
        {"role": "user", "content": "Enumera cinco artículos de ferretería en una lista numerada."}
    ]

    message = await converse(
        client, settings.model, question, max_tokens=120, stop_sequences=["3."]
    )

    assert "3." not in text_of(message)
