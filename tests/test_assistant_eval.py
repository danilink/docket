from docket.assistant_eval import (
    AssistantEvaluation,
    QuestionScore,
    ScoreChanges,
    compare_scores,
    grade_figure,
    grade_incidents,
    overall,
    unstable,
)
from docket.llm import ToolAnswer, Unavailable
from docket.rag import Answer


def test_saying_nothing_when_nothing_is_relevant_is_right() -> None:
    assert grade_incidents(Answer(found=False, text="", citations=()), (), ())


def test_answering_when_nothing_is_relevant_is_wrong() -> None:
    assert not grade_incidents(Answer(found=True, text="Sí.", citations=("INC-9",)), (), ())


def test_an_answer_citing_only_relevant_incidents_is_right() -> None:
    answer = Answer(found=True, text="Hubo palés rotos.", citations=("INC-2", "INC-3"))

    assert grade_incidents(answer, ("INC-2", "INC-3", "INC-12"), ())


def test_an_answer_citing_something_irrelevant_is_wrong() -> None:
    answer = Answer(found=True, text="Hubo palés rotos.", citations=("INC-2", "INC-14"))

    assert not grade_incidents(answer, ("INC-2", "INC-3"), ())


def test_an_answer_with_problems_is_wrong() -> None:
    answer = Answer(found=True, text="Faltaron 15.", citations=("INC-1",))

    assert not grade_incidents(answer, ("INC-1",), ("figure 15 is not in the cited incidents",))


def test_saying_nothing_when_something_is_relevant_is_wrong() -> None:
    assert not grade_incidents(Answer(found=False, text="", citations=()), ("INC-1",), ())


def test_a_failed_call_is_wrong() -> None:
    assert not grade_incidents(Unavailable("timeout"), (), ())
    assert not grade_figure(Unavailable("timeout"), 516, ())


def test_a_figure_answer_is_right_with_the_figure_and_no_problems() -> None:
    answer = ToolAnswer("Nos han servido 516.", ('{"total": 516}',))

    assert grade_figure(answer, 516, ())
    assert not grade_figure(answer, 600, ())
    assert not grade_figure(answer, 516, ("figure 9 is not in the tool results",))


def test_the_overall_score_counts_every_run_of_every_question() -> None:
    scores = [
        QuestionScore(question="a", passes=3, runs=3),
        QuestionScore(question="b", passes=1, runs=3),
    ]

    proportion = overall(scores)

    assert (proportion.hits, proportion.total) == (4, 6)


def test_a_question_right_some_times_and_wrong_others_is_unstable() -> None:
    scores = [
        QuestionScore(question="always", passes=3, runs=3),
        QuestionScore(question="never", passes=0, runs=3),
        QuestionScore(question="sometimes", passes=1, runs=3),
    ]

    assert unstable(scores) == ("sometimes",)


def test_an_evaluation_survives_a_trip_through_json() -> None:
    evaluation = AssistantEvaluation(
        model="lfm3", runs=3, scores=(QuestionScore(question="a", passes=2, runs=3),)
    )

    assert AssistantEvaluation.model_validate_json(evaluation.model_dump_json()) == evaluation


def test_two_evaluations_compare_question_by_question() -> None:
    before = [
        QuestionScore(question="steady", passes=3, runs=3),
        QuestionScore(question="better", passes=0, runs=3),
        QuestionScore(question="worse", passes=3, runs=3),
        QuestionScore(question="gone", passes=1, runs=3),
    ]
    after = [
        QuestionScore(question="steady", passes=3, runs=3),
        QuestionScore(question="better", passes=2, runs=3),
        QuestionScore(question="worse", passes=1, runs=3),
        QuestionScore(question="new", passes=3, runs=3),
    ]

    changes = compare_scores(before, after)

    assert changes == ScoreChanges(
        better=(("better", 0, 2),), worse=(("worse", 3, 1),), missing=("gone",)
    )
