"""A batch where every delivery note comes twice, with and without the reply cache (lesson 6.3).

Usage: uv run python scripts/repeated_batch.py

The 19 text cases of the golden dataset, each twice, in a shuffled order: a supplier who sends
the same note again, a client that retries. It prints the calls, the seconds and whether the
decisions are the same with the cache.
"""

import asyncio
import json
import random
import time
from pathlib import Path

from docket.caching import CachingExtractor
from docket.extraction import Extractor
from docket.golden import GoldenCase, parse_golden
from docket.intake import check_delivery_note
from docket.llm import DELIVERY_NOTE_TOOL, TOOL_EXTRACTION_PROMPT, LlmToolExtractor, create_client
from docket.metering import Meter
from docket.runs import text_digest
from docket.settings import Settings

GOLDEN = Path(__file__).parent.parent / "golden"


async def read_all(extractor: Extractor, batch: list[GoldenCase]) -> list[str]:
    decisions: list[str] = []
    for case in batch:
        text = (GOLDEN / case.file).read_text(encoding="utf-8")
        outcome = await check_delivery_note(extractor, text, case.order, timeout=300)
        decisions.append(type(outcome).__name__)
    return decisions


async def main() -> None:
    settings = Settings()
    meter = Meter()
    client = create_client(
        settings.model_url,
        settings.model_key.get_secret_value(),
        timeout=300,
        retries=0,
        http_client=meter.client(),
    )
    reader = LlmToolExtractor(client, settings.model)
    version = text_digest(
        settings.model + TOOL_EXTRACTION_PROMPT + json.dumps(DELIVERY_NOTE_TOOL, sort_keys=True)
    )
    cases = parse_golden((GOLDEN / "cases.jsonl").read_text(encoding="utf-8"))
    batch = [case for case in cases if case.kind == "text"] * 2
    random.Random(7).shuffle(batch)

    results: dict[str, list[str]] = {}
    for name, extractor in (("no cache", reader), ("cache", CachingExtractor(reader, version))):
        started = time.perf_counter()
        results[name] = await read_all(extractor, batch)
        spent = meter.take()
        print(
            f"{name:>8}: {len(batch)} notes, {spent.calls} calls, "
            f"{spent.usage.input} tokens in, {time.perf_counter() - started:.0f} s"
        )
    same = results["no cache"] == results["cache"]
    print(f"same decisions: {'yes' if same else 'no'}")


if __name__ == "__main__":
    asyncio.run(main())
