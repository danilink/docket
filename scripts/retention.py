"""Drops the documents of the pending notes resolved more than some days ago (lesson 11.5).
Without --apply, it only says how many would go.

    DOCKET_PENDING_QUEUE=runs/pending.jsonl uv run python scripts/retention.py \\
        --keep-days 30 [--apply]
"""

import argparse
import asyncio
from datetime import UTC, datetime, timedelta

from docket.pending import PendingQueue, purge_documents
from docket.settings import Settings


async def run(keep: timedelta, apply: bool) -> None:
    settings = Settings()
    if settings.pending_queue is None:
        raise SystemExit("DOCKET_PENDING_QUEUE says where the queue is")
    queue = PendingQueue(settings.pending_queue)
    now = datetime.now(UTC)
    if apply:
        print(f"{await queue.purge(now, keep)} documents dropped")
        return
    entries = queue._entries()  # pyright: ignore[reportPrivateUsage]
    going = len(entries) - len(purge_documents(entries, now, keep))
    print(f"{going} documents would be dropped (run with --apply)")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--keep-days", type=float, default=30)
    parser.add_argument("--apply", action="store_true")
    args = parser.parse_args()
    asyncio.run(run(timedelta(days=args.keep_days), args.apply))


if __name__ == "__main__":
    main()
