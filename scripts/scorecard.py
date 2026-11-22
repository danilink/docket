"""Runs Docket on the golden dataset and prints its scorecard, with 95 % intervals (lesson 5.2).

Usage: uv run python scripts/scorecard.py --kinds text
       uv run python scripts/scorecard.py --kinds text --by-tag
       uv run python scripts/scorecard.py --kinds photo,hand-photo --repairs 0
"""

import argparse
import asyncio
from pathlib import Path

from docket.evals import run_case
from docket.golden import parse_golden
from docket.llm import LlmToolExtractor, create_client
from docket.metrics import CaseResult, Proportion, Scorecard, score, score_by_tag
from docket.settings import Settings

GOLDEN = Path(__file__).parent.parent / "golden"


def show(name: str, proportion: Proportion) -> None:
    print(
        f"{name:>22}: {proportion.hits:>3}/{proportion.total:<3} {proportion.rate:5.0%}"
        f"   [{proportion.low:4.0%}, {proportion.high:4.0%}]"
    )


def report(card: Scorecard) -> None:
    print("guardrail")
    show("silent errors", card.silent_errors)
    print("to improve")
    show("exact", card.exact)
    show("reference", card.reference)
    show("line precision", card.line_precision)
    show("line recall", card.line_recall)
    print(f"{'seconds per document':>22}: {card.seconds_per_document:.1f}")
    print(f"{'calls per document':>22}: {card.calls_per_document:.1f}")
    print(
        f"{'tokens per document':>22}: {card.input_tokens_per_document:.0f} in, "
        f"{card.output_tokens_per_document:.0f} out"
    )
    print("to watch")
    show("sent to review", card.reviewed)
    show("refused", card.refused)


async def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--kinds", default="text", help="comma-separated kinds of the dataset")
    parser.add_argument("--repairs", type=int, default=1)
    parser.add_argument("--by-tag", action="store_true", help="exact and silent errors per tag")
    args = parser.parse_args()
    kinds = set(args.kinds.split(","))

    settings = Settings()
    client = create_client(
        settings.model_url, settings.model_key.get_secret_value(), timeout=300, retries=0
    )
    reader = LlmToolExtractor(client, settings.model)
    viewer = LlmToolExtractor(client, settings.vision_model)
    cases = parse_golden((GOLDEN / "cases.jsonl").read_text(encoding="utf-8"))

    results: list[CaseResult] = []
    for case in cases:
        if case.kind not in kinds:
            continue
        result = await run_case(
            case, GOLDEN, reader, viewer, timeout=300, repairer=reader, repairs=args.repairs
        )
        results.append(result)
        print(f"{case.id:>36}: {result.decision}", flush=True)
    print()
    report(score(results))
    if args.by_tag:
        print("by tag (exact, silent errors)")
        for tag, card in score_by_tag(results).items():
            print(
                f"{tag:>22}: exact {card.exact.hits}/{card.exact.total}, "
                f"silent {card.silent_errors.hits}"
            )


if __name__ == "__main__":
    asyncio.run(main())
