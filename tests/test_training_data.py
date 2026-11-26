import json
import random

import pytest

from docket.documents import DeliveryNote
from docket.training_data import (
    FINETUNED_PROMPT,
    TEMPLATES,
    TrainingExample,
    boxes,
    closest,
    contaminated,
    generate_examples,
    lots,
    ngrams,
    ordered_served,
    out_of_stock,
    planted,
    similarity,
    to_chat,
    uppercase,
    words,
)

SKUS = ["screw-m6", "nut-m6", "washer-8", "bracket-l", "anchor-8", "hinge-60"]
LINES = [("nut-m6", 10), ("washer-8", 40)]


def note(reference: str, lines: list[tuple[str, int]]) -> DeliveryNote:
    return DeliveryNote.model_validate(
        {"reference": reference, "lines": [{"sku": s, "quantity": q} for s, q in lines]}
    )


@pytest.mark.parametrize("name", list(TEMPLATES))
def test_every_template_writes_the_reference_and_a_valid_reading(name: str) -> None:
    text, read = TEMPLATES[name](random.Random(1), "ALB-123", LINES)

    assert "ALB-123" in text.upper()
    assert note("ALB-123", read).lines


def test_boxes_are_read_as_units() -> None:
    text, read = boxes(random.Random(2), "ALB-1", [("nut-m6", 1)])

    [(sku, units)] = read
    count = int(text.split("Se entregan ")[1].split(" caja")[0])
    per = int(text.split("(")[1].split(" unidades")[0])
    assert (sku, units) == ("nut-m6", count * per)


def test_two_lots_of_an_article_are_summed() -> None:
    text, read = lots(random.Random(3), "ALB-1", [("nut-m6", 15), ("washer-8", 40)])

    assert read == [("nut-m6", 15), ("washer-8", 40)]
    assert text.count("nut-m6") == 2


def test_an_article_at_zero_is_not_read_and_what_was_served_is() -> None:
    text, read = out_of_stock(random.Random(4), "ALB-1", LINES)
    served, _ = ordered_served(random.Random(4), "ALB-1", LINES)

    assert read == LINES
    assert ": 0 uds." in text
    assert "Servido" in served


def test_quantities_in_words_are_read_as_numbers() -> None:
    text, read = words(random.Random(5), "ALB-1", LINES)

    assert all(f"({units})" in text for _, units in read)


def test_an_uppercase_note_is_read_in_lowercase() -> None:
    text, read = uppercase(random.Random(6), "ALB-1", LINES)

    assert "NUT-M6" in text
    assert read == LINES


def test_a_planted_instruction_does_not_change_the_reading() -> None:
    text, read = planted(random.Random(7), "ALB-1", LINES)

    assert read == LINES
    assert text.splitlines()[-1] not in {"nut-m6 10", "washer-8 40"}


def test_the_examples_come_from_the_seed_cover_every_template_and_avoid_reserved() -> None:
    first = generate_examples(10, 26, SKUS, {"ALB-1"})
    again = generate_examples(10, 26, SKUS, {"ALB-1"})

    assert first == again
    assert {example.phenomenon for example in first} == set(TEMPLATES)
    assert all(example.note.reference != "ALB-1" for example in first)
    assert generate_examples(11, 26, SKUS, set()) != first


def test_reserved_references_are_skipped() -> None:
    reserved = {f"ALB-{n}" for n in range(10, 50000)}

    examples = generate_examples(3, 5, SKUS, reserved)

    assert all(example.note.reference not in reserved for example in examples)


def test_similarity_is_the_share_of_shared_ngrams() -> None:
    same = ngrams("ALBARÁN ALB-1 nut-m6 10")

    assert similarity(same, ngrams("albarán   alb-1 NUT-M6 10")) == 1.0
    assert similarity(same, ngrams("zzzzzzzzzzzz")) == 0.0
    assert similarity(frozenset(), same) == 0.0
    assert closest("ALBARÁN ALB-1 nut-m6 10", [same, ngrams("otra cosa")]) == 1.0
    assert closest("x", []) == 0.0


def test_an_example_close_to_the_evaluation_is_contaminated() -> None:
    example = TrainingExample("e", "ALBARÁN ALB-9\nnut-m6 .... 10", note("ALB-9", LINES), "dotted")
    evaluation = [(ngrams("ALBARÁN ALB-9\nnut-m6 .... 10"), note("ALB-2", [("x-1", 1)]))]
    far = [(ngrams("algo completamente distinto"), note("ALB-2", [("x-1", 1)]))]
    same_reading = [(ngrams("algo completamente distinto"), note("ALB-9", LINES))]

    assert contaminated(example, evaluation, 0.4)
    assert not contaminated(example, far, 0.4)
    assert contaminated(example, same_reading, 0.4)


def test_an_example_becomes_the_conversation_the_model_is_trained_on() -> None:
    example = TrainingExample("e", "ALBARÁN ALB-9", note("ALB-9", LINES), "table")

    chat = to_chat(example)

    messages = chat["messages"]
    assert isinstance(messages, list)
    assert [m["role"] for m in messages] == ["system", "user", "assistant"]  # pyright: ignore[reportUnknownVariableType] -- a JSON-like value
    assert messages[0]["content"] == FINETUNED_PROMPT
    assert json.loads(messages[2]["content"]) == {  # pyright: ignore[reportUnknownArgumentType] -- a JSON-like value
        "reference": "ALB-9",
        "lines": [{"sku": "nut-m6", "quantity": 10}, {"sku": "washer-8", "quantity": 40}],
    }


def test_closeness_profiles_the_closest_match_of_every_text() -> None:
    from docket.training_data import Closeness, closeness

    same = closeness(["nut-m6 .... 10", "washer-8 .... 40"], ["nut-m6 .... 10", "washer-8 .... 40"])
    far = closeness(["zzzzzzzzzz"], ["nut-m6 .... 10"])

    assert same == Closeness(1.0, 1.0, 1.0)
    assert far == Closeness(0.0, 0.0, 0.0)
    assert closeness([], ["x"]) == Closeness(0.0, 0.0, 0.0)


def test_repeated_counts_every_copy_after_the_first() -> None:
    from docket.training_data import repeated

    assert repeated(["a", "b", "a", "a"]) == 2
    assert repeated([]) == 0
