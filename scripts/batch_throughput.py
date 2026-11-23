"""The 19 text cases through `extract_batch`, as the API reads a batch (lesson 6.5).

Usage: uv run python scripts/batch_throughput.py --concurrency 20 --timeout 10 --attempts 3

It prints the seconds, the notes per hour, the calls the model got and how many notes could not
be read. Against a server that answers one request at a time, the concurrency only moves the
queue, and a timeout that starts before the server takes the call measures the queue.
"""

import argparse
import asyncio
import time
from pathlib import Path

from docket.batch import ReadError
from docket.extraction import extract_batch
from docket.golden import parse_golden
from docket.llm import LlmToolExtractor, create_client
from docket.metering import Meter
from docket.settings import Settings

GOLDEN = Path(__file__).parent.parent / "golden"


async def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--concurrency", type=int, default=1)
    parser.add_argument("--timeout", type=float, default=300)
    parser.add_argument("--attempts", type=int, default=1)
    args = parser.parse_args()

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
    cases = parse_golden((GOLDEN / "cases.jsonl").read_text(encoding="utf-8"))
    texts = [
        (GOLDEN / case.file).read_text(encoding="utf-8") for case in cases if case.kind == "text"
    ]

    started = time.perf_counter()
    failed = 0
    async for reading in extract_batch(
        reader,
        texts,
        concurrency=args.concurrency,
        timeout=args.timeout,
        attempts=args.attempts,
        backoff=0.5,
    ):
        failed += isinstance(reading, ReadError)
    seconds = time.perf_counter() - started
    spent = meter.take()
    print(
        f"concurrency {args.concurrency}, timeout {args.timeout:g} s, attempts {args.attempts}: "
        f"{seconds:.0f} s, {len(texts) / seconds * 3600:.0f} notes/h, "
        f"{spent.calls} calls answered, {failed} of {len(texts)} not read"
    )


if __name__ == "__main__":
    asyncio.run(main())
