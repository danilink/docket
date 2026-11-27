"""Reads the delivery notes waiting in the pending queue, now that the model answers again
(lesson 11.4). It stops at the first note the model still does not read: the rest would wait
their timeouts for nothing.

    DOCKET_PENDING_QUEUE=runs/pending.jsonl uv run python scripts/drain.py
"""

import asyncio
from datetime import UTC, datetime

from docket.api.app import build_extractor
from docket.extraction import Repairer
from docket.intake import Refused, check_delivery_note
from docket.pending import PendingQueue
from docket.settings import Settings
from docket.shadow import decision_of


async def drain(settings: Settings) -> None:
    if settings.pending_queue is None:
        raise SystemExit("DOCKET_PENDING_QUEUE says where the queue is")
    queue = PendingQueue(settings.pending_queue)
    extractor = build_extractor(settings)
    repairer = extractor if isinstance(extractor, Repairer) else None
    notes = await queue.waiting()
    print(f"{len(notes)} notes waiting")
    for note in notes:
        outcome = await check_delivery_note(
            extractor,
            note.document,
            note.order,
            timeout=settings.timeout,
            attempts=settings.attempts,
            backoff=settings.backoff,
            repairer=repairer,
            repairs=settings.check_repairs,
        )
        if isinstance(outcome, Refused) and outcome.retryable:
            left = len(notes) - notes.index(note)
            raise SystemExit(f"the model still does not answer: {left} notes keep waiting")
        decision = decision_of(outcome)
        await queue.resolve(note.id, decision, datetime.now(UTC))
        waited = datetime.now(UTC) - note.at
        print(f"{note.id}: {decision} (waited {waited.total_seconds():.0f} s)", flush=True)


def main() -> None:
    asyncio.run(drain(Settings()))


if __name__ == "__main__":
    main()
