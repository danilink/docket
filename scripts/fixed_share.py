"""How much of every reading of a delivery note is always the same (lesson 10.1).

Usage: uv run python scripts/fixed_share.py

Reads the text delivery notes of the golden dataset with the tool extractor and, for every one,
the tokens the server processed in full, the ones it read from its cache of the previous request
and the ones it wrote. Instructions, examples and the tool's schema are the same in every
reading: with a prefix cache (Ollama 0.40.18), they are read instead of processed. That share is
what a fine-tuned model would no longer need in the prompt at all.
"""

import asyncio
import time
from pathlib import Path

from docket.golden import parse_golden
from docket.llm import LlmToolExtractor, create_client
from docket.metering import Meter
from docket.settings import Settings

GOLDEN = Path(__file__).parent.parent / "golden"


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
    cases = [c for c in parse_golden((GOLDEN / "cases.jsonl").read_text(encoding="utf-8"))]
    texts = [c for c in cases if c.kind == "text"]
    fresh = cached = written = 0
    seconds = 0.0
    for case in texts:
        text = (GOLDEN / case.file).read_text(encoding="utf-8")
        started = time.monotonic()
        await reader(text)
        elapsed = time.monotonic() - started
        usage = meter.take().usage
        fresh, cached, written = fresh + usage.input, cached + usage.cached, written + usage.output
        seconds += elapsed
        print(
            f"{case.id:>36}: {usage.input:>4} processed, {usage.cached:>4} from the cache, "
            f"{usage.output:>3} written, {elapsed:4.1f} s",
            flush=True,
        )
    count = len(texts)
    print(
        f"\nper document: {fresh / count:.0f} processed, {cached / count:.0f} from the cache, "
        f"{written / count:.0f} written, {seconds / count:.1f} s; "
        f"the cache holds {cached / (fresh + cached):.0%} of the input"
    )


if __name__ == "__main__":
    asyncio.run(main())
