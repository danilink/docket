"""The options for reading delivery notes, side by side, with what each lacks (lesson 12.4).

uv run python scripts/options.py
"""

from pathlib import Path

from docket.golden import parse_golden
from docket.metrics import score
from docket.options import DECISIONS, Option, decision_problems, reference_of, shortfalls
from docket.runs import RunRecord, results_of

ROOT = Path(__file__).parent.parent
CANDIDATES = ROOT / "evals" / "candidates"


def options() -> list[Option]:
    cases = parse_golden((ROOT / "golden" / "cases.jsonl").read_text(encoding="utf-8"))
    records = DECISIONS.validate_json((CANDIDATES / "decisions.json").read_text(encoding="utf-8"))
    found: list[Option] = []
    for record in records:
        run = RunRecord.model_validate_json((CANDIDATES / record.run).read_text(encoding="utf-8"))
        found.append(Option(record, score(results_of(run, cases))))
    return found


def main() -> None:
    every = options()
    problems = decision_problems(every)
    if problems:
        raise SystemExit("the decisions contradict their evidence: " + "; ".join(problems))
    reference = reference_of(every)
    for option in every:
        card = option.card
        print(f"{option.record.option}: {option.record.verdict.upper()} ({option.record.lesson})")
        print(
            f"    exact {card.exact.hits}/{card.exact.total}, silent errors "
            f"{card.silent_errors.hits}, {card.seconds_per_document:.1f} s and "
            f"{card.input_tokens_per_document:.0f} tokens in per note"
        )
        print(f"    why: {option.record.reason}")
        for problem in shortfalls(option, reference):
            print(f"    lacks: {problem}")
        if option.record.outside_the_bar is not None:
            print(f"    outside the bar: {option.record.outside_the_bar}")


if __name__ == "__main__":
    main()
