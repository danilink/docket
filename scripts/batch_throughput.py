"""The 19 text cases through `extract_batch`, as the API reads a batch (lesson 6.5).

Usage: uv run python scripts/batch_throughput.py --concurrency 20 --timeout 10 --attempts 3
       uv run python scripts/batch_throughput.py --sweep 1,2,4 --timeout 10 --attempts 3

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
from docket.throughput import Measurement, capacity

GOLDEN = Path(__file__).parent.parent / "golden"


async def measure(
    reader: LlmToolExtractor,
    texts: list[str],
    *,
    concurrency: int,
    timeout: float,
    attempts: int,
) -> Measurement:
    started = time.perf_counter()
    failed = 0
    async for reading in extract_batch(
        reader, texts, concurrency=concurrency, timeout=timeout, attempts=attempts, backoff=0.5
    ):
        failed += isinstance(reading, ReadError)
    return Measurement(concurrency, len(texts) / (time.perf_counter() - started) * 3600, failed)


async def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--concurrency", type=int, default=1)
    parser.add_argument("--sweep", help="comma-separated concurrencies to measure, e.g. 1,2,4")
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
    levels = [int(level) for level in args.sweep.split(",")] if args.sweep else [args.concurrency]

    measured: list[Measurement] = []
    for level in levels:
        measurement = await measure(
            reader, texts, concurrency=level, timeout=args.timeout, attempts=args.attempts
        )
        measured.append(measurement)
        print(
            f"concurrency {level}, timeout {args.timeout:g} s, attempts {args.attempts}: "
            f"{measurement.notes_per_hour:.0f} notes/h, {meter.take().calls} calls answered, "
            f"{measurement.failed} of {len(texts)} not read",
            flush=True,
        )
    if args.sweep:
        print(f"capacity: {capacity(measured)}")


if __name__ == "__main__":
    asyncio.run(main())
