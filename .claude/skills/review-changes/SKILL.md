---
name: review-changes
description: Reviews a change in Docket (uncommitted work, a commit or a range of commits) in the order that catches the costly problems first - changed existing tests, then new tests, then code, then the quality gate - and reports without modifying anything. Use it when asked to review a diff, a commit or the work of another session.
---

# Review a change

What to review is in `$ARGUMENTS`: a commit (`3835d47`), a range (`cap-2.2-fin..HEAD`) or nothing,
which means the uncommitted changes. Do not modify any file.

1. **The diff.** Get it with `git diff`, `git show` or `git log -p` and list the files it touches.
2. **Existing tests that changed.** Look at every removed or modified line under `tests/`, other
   than imports. For each one, say whether the task justified it. A test weakened to make the code
   pass is the most serious finding there is.
3. **New tests.** Do they check what the plan or the task asks for? Which case is missing? Does any
   test against the real model assert exact content (forbidden by `CLAUDE.md`)?
4. **Code.** Check the rules in `CLAUDE.md`: layers, failures as values, `Decimal`, endpoints that
   decide nothing, edge models.
5. **Gate.** Run `uv run ruff format --check .`, `uv run ruff check .`, `uv run pyright` and
   `uv run pytest`, on the checked-out code.
6. **Report.** Start with a verdict: approve, or changes needed. Then the findings, most serious
   first, each with `file:line` and one sentence on why it matters. If there is nothing to report
   in a step, say so in one line.
