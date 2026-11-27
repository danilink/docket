"""How Docket fails, what stops each failure, and the test that shows it (lesson 12.5).

"What happens if the model gets it wrong?" has as many answers as ways of getting it wrong. The
catalog in docs/failure-modes.json lists them, each with its guard, the lessons that built it
and the tests that prove the guard works. An answer in an interview that points to a test is a
fact; one that does not is a hope. And a catalog that names a test nobody kept would be a hope
written down, so a test checks that every test it names still exists.
"""

import re
from collections.abc import Sequence
from pathlib import Path

from pydantic import BaseModel, TypeAdapter


class FailureMode(BaseModel, frozen=True, extra="forbid"):
    failure: str
    guard: str
    lessons: str
    tests: tuple[str, ...]
    """Each as `tests/<file>.py::<test name>`, like pytest names them."""
    known_gap: str | None = None
    """What the guard does not cover, said before anyone asks (lesson 12.5 exercise)."""
    gap_tests: tuple[str, ...] = ()
    """The tests that show the gap: a gap is measured, not assumed."""


FAILURE_MODES: TypeAdapter[list[FailureMode]] = TypeAdapter(list[FailureMode])


def missing_tests(modes: Sequence[FailureMode], root: Path) -> tuple[str, ...]:
    """The tests the catalog names that do not exist: no file, or no function with that name.
    A failure mode with no test at all is missing one too."""
    missing: list[str] = []
    for mode in modes:
        if not mode.tests:
            missing.append(f"{mode.failure}: no test")
        if mode.known_gap is not None and not mode.gap_tests:
            missing.append(f"{mode.failure}: a known gap with no test that shows it")
        for test in (*mode.tests, *mode.gap_tests):
            path, _, name = test.partition("::")
            file = root / path
            found = file.exists() and re.search(
                rf"^(async )?def {re.escape(name)}\(", file.read_text(encoding="utf-8"), re.M
            )
            if not found:
                missing.append(test)
    return tuple(missing)
