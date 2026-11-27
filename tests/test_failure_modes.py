from pathlib import Path

from docket.failure_modes import FAILURE_MODES, FailureMode, missing_tests

ROOT = Path(__file__).parent.parent


def mode(*tests: str) -> FailureMode:
    return FailureMode(failure="f", guard="g", lessons="x", tests=tests)


def test_every_test_the_catalog_names_exists() -> None:
    modes = FAILURE_MODES.validate_json((ROOT / "docs" / "failure-modes.json").read_text())

    assert missing_tests(modes, ROOT) == ()


def test_a_renamed_or_removed_test_is_missing() -> None:
    renamed = "tests/test_intake.py::test_a_shortage_sends_the_note_away"
    gone = "tests/test_nothing.py::test_x"

    assert missing_tests([mode(renamed, gone)], ROOT) == (renamed, gone)


def test_a_failure_mode_without_tests_is_missing_one() -> None:
    assert missing_tests([mode()], ROOT) == ("f: no test",)


def test_a_known_gap_needs_a_test_that_shows_it() -> None:
    gap = FailureMode(failure="f", guard="g", lessons="x", tests=(), known_gap="it leaks")
    shown = gap.model_copy(
        update={
            "tests": ("tests/test_intake.py::test_a_shortage_sends_the_note_to_review",),
            "gap_tests": (
                "tests/test_intake.py::test_a_surplus_alone_does_not_send_a_note_to_review",
            ),
        }
    )

    assert "f: a known gap with no test that shows it" in missing_tests([gap], ROOT)
    assert missing_tests([shown], ROOT) == ()
