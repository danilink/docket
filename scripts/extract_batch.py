"""Extracts the first delivery notes from delivery_notes.jsonl with a simulated model.

Usage: uv run python scripts/extract_batch.py
"""

import asyncio
import time
from itertools import islice
from pathlib import Path

from docket.batch import read_lines, summarize_async
from docket.extraction import SimulatedExtractor, extract_batch

DELIVERY_NOTES = 1000
LATENCY = 0.05  # seconds per call; a real model takes about forty times longer


async def main() -> None:
    extractor = SimulatedExtractor(latency=LATENCY)
    print(f"Sequentially it would be {DELIVERY_NOTES * LATENCY:.0f} s")

    for concurrency in (10, 100):
        lines = islice(read_lines(Path("delivery_notes.jsonl")), DELIVERY_NOTES)
        start = time.perf_counter()
        summary = await summarize_async(
            extract_batch(extractor, lines, concurrency=concurrency, timeout=5)
        )
        elapsed = time.perf_counter() - start
        print(
            f"{concurrency:>3} at a time: {elapsed:.2f} s · "
            f"{summary.valid} valid, {len(summary.errors)} with errors"
        )


if __name__ == "__main__":
    asyncio.run(main())
