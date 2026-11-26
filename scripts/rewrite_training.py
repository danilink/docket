"""More varied training data: lfm3 rewrites generated delivery notes, code checks them, once
(lesson 10.5).

Usage: uv run python scripts/rewrite_training.py [--count 300]

Picks `--count` examples of training/train.jsonl at random (seed 12), asks the model to rewrite
each one in a style chosen at random, and keeps the rewriting only if it still says the same
(`rewriting_problem`) and is not too close to the golden dataset. The reading stays the
generator's. Writes training/rewritten.jsonl and refuses to overwrite it: it is frozen too.
"""

import argparse
import asyncio
import json
import random
from collections import Counter
from pathlib import Path

from docket.golden import parse_golden
from docket.llm import create_client, try_ask
from docket.settings import Settings
from docket.synthetic import (
    STYLES,
    TrainingChat,
    rewrite_request,
    rewriting_problem,
    rewritten_chat,
    strip_fences,
)
from docket.training_data import closest, ngrams

ROOT = Path(__file__).parent.parent
OUT = ROOT / "training" / "rewritten.jsonl"
THRESHOLD = 0.4
"""The same closeness to the evaluation that lesson 10.2 threw away."""


async def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--count", type=int, default=300)
    args = parser.parse_args()
    if OUT.exists():
        raise SystemExit(f"{OUT.relative_to(ROOT)} exists: the rewritten data is frozen")
    settings = Settings()
    client = create_client(
        settings.model_url, settings.model_key.get_secret_value(), timeout=300, retries=0
    )
    catalog = {json.loads(line)["sku"] for line in (ROOT / "catalog" / "items.jsonl").open()}
    cases = parse_golden((ROOT / "golden" / "cases.jsonl").read_text(encoding="utf-8"))
    golden = [
        ngrams((ROOT / "golden" / case.file).read_text(encoding="utf-8"))
        for case in cases
        if case.file.endswith(".txt")
    ]
    train = (ROOT / "training" / "train.jsonl").read_text(encoding="utf-8").splitlines()
    rows = [TrainingChat.model_validate_json(line) for line in train]
    rng = random.Random(12)
    kept: list[TrainingChat] = []
    rejected: Counter[str] = Counter()
    for chat in rng.sample(rows, args.count):
        style = rng.choice(STYLES)
        reply = await try_ask(
            client, settings.model, rewrite_request(chat.text, style), max_tokens=400
        )
        if not isinstance(reply, str):
            rejected["call failed"] += 1
            continue
        text = strip_fences(reply)
        problem = rewriting_problem(chat.text, chat.note, text, catalog)
        if problem is None and closest(text, golden) >= THRESHOLD:
            problem = "too close to the evaluation"
        if problem is not None:
            rejected[_reason(problem)] += 1
            print(f"NO  {chat.id} ({style}): {problem}", flush=True)
            continue
        kept.append(rewritten_chat(chat, text, style))
        print(f"ok  {chat.id} ({style})", flush=True)
    OUT.write_text("".join(chat.model_dump_json() + "\n" for chat in kept), encoding="utf-8")
    print(f"\n{len(kept)} of {args.count} rewritings kept in {OUT.relative_to(ROOT)}")
    for reason, count in rejected.most_common():
        print(f"{count:>4} thrown away: {reason}")


def _reason(problem: str) -> str:
    """A problem without its particulars, to count them: "the number 12 is gone" → "a number is
    gone"."""
    if problem.startswith("the number"):
        return "a number is gone"
    if problem.endswith("was added"):
        return "an article was added"
    if problem.endswith("is repeated"):
        return "an article is repeated"
    if problem.endswith("is gone"):
        return "the reference or an article is gone"
    return problem


if __name__ == "__main__":
    asyncio.run(main())
