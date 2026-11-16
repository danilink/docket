---
name: implement-piece
description: Implements one piece of a plan in docs/plans/ and nothing else, with tests first when the piece fixes a business rule, and finishes with the checks the plan gives. Use it when asked to do "piece N" of a plan, for example "/implement-piece credit-note 3".
---

# Implement one piece of a plan

The arguments name the plan and the piece: `$ARGUMENTS` (for example `credit-note 3` means
`docs/plans/credit-note.md`, piece 3).

1. Read the plan and `CLAUDE.md`. Do that piece and only that piece. If it depends on a piece that
   is not done yet, stop and say so instead of doing both.
2. If the piece fixes a business rule (anything in the domain layer), write its tests first and run
   them to see them fail. Then write the implementation without changing those tests.
3. Do not change an existing test unless the piece asks for it. If one has to change, say which one
   and why.
4. Follow the plan. If you need to deviate from it, do the smallest thing that works and explain the
   deviation; never take a product decision the plan leaves open.
5. Run the check the plan gives for the piece, and then the gate: `uv run ruff format --check .`,
   `uv run ruff check .`, `uv run pyright`, `uv run pytest`.
6. Do not commit. Finish with four short sections: what you did; deviations from the plan and why;
   decisions the human has to take; the result line of each check.
