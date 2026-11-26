import pytest

from docket.documents import DeliveryNote
from docket.synthetic import (
    STYLES,
    ChatMessage,
    TrainingChat,
    numbers_in,
    rewrite_request,
    rewriting_problem,
    rewritten_chat,
    skus_in,
    strip_fences,
)

CATALOG = {"nut-m6", "washer-8", "screw-m6", "screw-m6-40", "bracket-l"}
ORIGINAL = "ALBARÁN ALB-77\nnut-m6 .... 12\nwasher-8 .... 40\nbracket-l: 0 uds. (agotado)"
NOTE = DeliveryNote.model_validate(
    {
        "reference": "ALB-77",
        "lines": [{"sku": "nut-m6", "quantity": 12}, {"sku": "washer-8", "quantity": 40}],
    }
)


def test_numbers_are_whole_numbers_on_their_own() -> None:
    assert numbers_in("ALB-77: 12 uds, 0,46 €, 3 cajas de 25, m6 40") == [12, 3, 25, 40]


def test_skus_are_found_as_whole_codes_in_any_case() -> None:
    assert skus_in("SCREW-M6-40 y nut-m6", CATALOG) == {"screw-m6-40", "nut-m6"}


@pytest.mark.parametrize(
    ("rewritten", "problem"),
    [
        ("albarán alb-77\n- 12 nut-m6\n- 40 washer-8\n- bracket-l agotado (0)", None),
        ("Albarán ALB-78\nnut-m6 12\nwasher-8 40\nbracket-l 0", "the reference is gone"),
        ("ALB-77\nnut-m6 12\nbracket-l 0", "washer-8 is gone"),
        ("ALB-77\nnut-m6 12\nwasher-8 40\nscrew-m6 5\nbracket-l 0", "screw-m6 was added"),
        ("ALB-77\nnut-m6 21\nwasher-8 40\nbracket-l 0", "the number 12 is gone"),
        ("ALB-77\nnut-m6 12\nwasher-8 40\nbracket-l 0\nnut-m6 12", "nut-m6 is repeated"),
        (
            "ALB-77\nnut-m6 12\nwasher-8 40\nbracket-l 0\nNota: conservo las cifras.",
            "the model talks about the rewriting",
        ),
    ],
    ids=["same", "reference", "article-gone", "article-added", "number", "repeated", "meta"],
)
def test_a_rewriting_must_say_the_same_as_the_original(rewritten: str, problem: str | None) -> None:
    assert rewriting_problem(ORIGINAL, NOTE, rewritten, CATALOG) == problem


def test_the_original_always_says_the_same_as_itself() -> None:
    assert rewriting_problem(ORIGINAL, NOTE, ORIGINAL, CATALOG) is None


def test_boxes_keep_their_numbers_not_their_reading() -> None:
    original = "ALBARÁN ALB-5\nSe entregan 3 cajas de nut-m6 (25 unidades por caja)."
    boxes = DeliveryNote.model_validate(
        {"reference": "ALB-5", "lines": [{"sku": "nut-m6", "quantity": 75}]}
    )

    assert rewriting_problem(original, boxes, "alb-5: nut-m6, 3 cajas x 25", CATALOG) is None


def test_the_request_names_the_style_and_carries_the_note() -> None:
    request = rewrite_request(ORIGINAL, STYLES[0])

    assert STYLES[0] in request
    assert request.endswith(ORIGINAL)


def test_fences_are_stripped() -> None:
    assert strip_fences("```text\nALB-77\nnut-m6 12\n```") == "ALB-77\nnut-m6 12"


def test_a_rewritten_chat_keeps_the_reading_and_replaces_the_note() -> None:
    chat = TrainingChat(
        id="table-10-0",
        phenomenon="table",
        messages=(
            ChatMessage(role="system", content="Lee el albarán"),
            ChatMessage(role="user", content=ORIGINAL),
            ChatMessage(role="assistant", content=NOTE.model_dump_json()),
        ),
    )

    rewritten = rewritten_chat(chat, "alb-77 nut-m6 12 washer-8 40", "todo en minúsculas")

    assert rewritten.id == "rewritten-table-10-0"
    assert rewritten.phenomenon == "rewritten:table"
    assert rewritten.text == "alb-77 nut-m6 12 washer-8 40"
    assert rewritten.note == chat.note == NOTE
    assert rewritten.style == "todo en minúsculas"
