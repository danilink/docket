from datetime import date
from pathlib import Path

from docket.history import History, Incident
from docket.retrieval import (
    HistoryQuestion,
    RetrievalQuality,
    index_incidents,
    keyword_hits,
    keywords,
    merge_hits,
    parse_questions,
    retrieval_quality,
    retrieve,
)
from tests.doubles import MemoryIncidents, TableEmbedder


def incident(id_: str, text: str) -> Incident:
    return Incident(
        id=id_, day=date(2026, 3, 1), supplier="SUP-1", order="PED-1", delivery="ALB-1", text=text
    )


PALLET = incident("INC-1", "El palé llegó con el embalaje roto.")
SHORT = incident("INC-2", "Faltaron 12 unidades de arandela plana de 8 mm.")
TABLE = {
    PALLET.text: (1.0, 0.0),
    SHORT.text: (0.0, 1.0),
    "¿Algún palé llegó dañado?": (0.9, 0.1),
}


async def test_indexing_embeds_only_the_incidents_whose_text_is_new() -> None:
    embedder = TableEmbedder(TABLE)
    index = MemoryIncidents()

    assert await index_incidents([PALLET], embedder, index, model="m") == 1
    assert await index_incidents([PALLET, SHORT], embedder, index, model="m") == 1
    assert embedder.calls[-1] == (SHORT.text,)


async def test_a_question_retrieves_the_nearest_incidents() -> None:
    embedder = TableEmbedder(TABLE)
    index = MemoryIncidents()
    await index_incidents([PALLET, SHORT], embedder, index, model="m")

    found = await retrieve("¿Algún palé llegó dañado?", embedder, index, model="m", k=1)

    assert isinstance(found, list)
    assert [incident_id for incident_id, _ in found] == ["INC-1"]


def test_the_quality_counts_what_was_found_of_what_was_relevant() -> None:
    questions = [
        HistoryQuestion(text="a", relevant=("INC-1", "INC-2")),
        HistoryQuestion(text="b", relevant=("INC-3",)),
        HistoryQuestion(text="c", relevant=()),
    ]
    retrieved = [["INC-1", "INC-9"], ["INC-8", "INC-7"], ["INC-1", "INC-2"]]

    assert retrieval_quality(questions, retrieved) == RetrievalQuality(
        found=1, relevant=3, retrieved=4
    )


def test_the_labelled_questions_point_at_incidents_of_the_frozen_history() -> None:
    root = Path(__file__).parent.parent / "history"
    history = History.model_validate_json((root / "history.json").read_text(encoding="utf-8"))
    questions = parse_questions((root / "questions.jsonl").read_text(encoding="utf-8"))

    ids = {incident.id for incident in history.incidents}
    assert all(set(question.relevant) <= ids for question in questions)
    assert sum(not question.relevant for question in questions) == 2


def test_the_keywords_of_a_question_are_its_content_words_in_singular() -> None:
    assert keywords("¿Qué problemas hemos tenido con las tuercas?") == frozenset({"tuerca"})


def test_an_incident_that_says_a_keyword_is_a_hit() -> None:
    nut = incident("INC-3", "En lugar de tuerca hexagonal M6 mandaron tornillos.")

    assert keyword_hits("¿Problemas con las tuercas?", [PALLET, nut, SHORT]) == ["INC-3"]


def test_the_hybrid_keeps_the_meaning_first_and_adds_the_keyword_hits() -> None:
    assert merge_hits(["INC-1", "INC-2"], ["INC-2", "INC-3"]) == ["INC-1", "INC-2", "INC-3"]
