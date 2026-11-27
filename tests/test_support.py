from pathlib import Path

from docket.support import (
    Retrieved,
    Spike,
    SupportQuestion,
    chunk_markdown,
    citation_problems,
    is_refusal,
    parse_support_questions,
    render_support,
    summarize_spike,
    support_quality,
)

ROOT = Path(__file__).parent.parent


def test_a_document_is_cut_at_its_headings_but_not_inside_code() -> None:
    text = "# Title\nIntro.\n\n## Usage\n```bash\n# not a heading\nrun\n```\nMore."

    chunks = chunk_markdown(text, "README.md")

    assert [chunk.section for chunk in chunks] == ["README.md#Title", "README.md#Usage"]
    assert "# not a heading" in chunks[1].text


def test_a_long_section_is_cut_by_paragraphs() -> None:
    text = "## Long\n" + "\n\n".join("word " * 60 for _ in range(4))

    assert len(chunk_markdown(text, "doc.md", max_words=150)) == 2


def test_every_section_a_question_names_exists() -> None:
    files = ["README.md", "CLAUDE.md", "docs/design.md", *map(str, Path("docs/plans").glob("*.md"))]
    sections = {
        chunk.section
        for name in files
        for chunk in chunk_markdown((ROOT / name).read_text(encoding="utf-8"), name)
    }
    questions = parse_support_questions((ROOT / "support" / "questions.jsonl").read_text())

    assert {section for question in questions for section in question.sections} <= sections


def test_a_hit_is_a_piece_of_an_answering_section_among_the_first() -> None:
    question = SupportQuestion(question="q", sections=("a.md#One",))
    found = Retrieved(question, (("b.md#Two", 0.8), ("a.md#One", 0.7)))
    missed = Retrieved(question, (("b.md#Two", 0.8),))
    unanswerable = Retrieved(SupportQuestion(question="q", sections=()), (("b.md#Two", 0.6),))

    quality = support_quality([found, missed, unanswerable])

    assert (quality.found, quality.answerable) == (1, 2)
    assert quality.best_unanswerable == (0.6,)


def test_a_refusal_is_recognised_in_its_usual_wordings() -> None:
    assert is_refusal("No tengo información en los fragmentos sobre eso.")
    assert is_refusal("No tengo esa información en los fragmentos proporcionados.")
    assert not is_refusal("La variable es DOCKET_MAX_CALLS.")


def test_the_design_of_the_assistant_gets_every_number_of_the_prototype() -> None:
    spike = Spike.model_validate_json((ROOT / "support" / "spike.json").read_text())
    template = (ROOT / "docs" / "support-assistant.template.md").read_text()

    document = render_support(template, spike, "haiku unos 13 $")

    assert "{{" not in document
    assert f"{summarize_spike(spike).found} de {summarize_spike(spike).answerable}" in document


GIVEN = (("README.md#Configuration", 0.7), ("CLAUDE.md#Commands", 0.6))


def test_an_answer_cites_only_what_it_was_given() -> None:
    assert citation_problems("Es DOCKET_MAX_CALLS. [README.md#Configuration]", GIVEN) == ()
    assert citation_problems("Es DOCKET_MAX_CALLS. [`README.md#Configuration`]", GIVEN) == ()
    assert citation_problems("Es DOCKET_MAX_CALLS.", GIVEN) == ("no section cited",)
    assert citation_problems("Es 3. [docs/design.md#Las cifras]", GIVEN) == (
        "cites docs/design.md#Las cifras, which it was not given",
    )


def test_a_refusal_needs_no_citation() -> None:
    assert citation_problems("No tengo información en los fragmentos.", GIVEN) == ()
