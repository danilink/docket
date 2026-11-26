"""A week of traffic, simulated: generated delivery notes through Docket's check, recorded as the
API records them (lesson 11.2).

Each note is checked against an order with exactly its own lines, so a right reading is accepted
and a wrong one shows up as a difference, or hides as an accepted surplus. The notes come from
lesson 10.2's generator, which knows each right reading: the script writes it apart, in
`<log>.truth.jsonl`, to check afterwards what the monitor said. Production has no such file.

    uv run python scripts/traffic.py training/train.jsonl --first 0 --count 120 \\
        --log runs/week-1.jsonl
    DOCKET_MODEL=docket-extractor uv run python scripts/traffic.py training/validation.jsonl \\
        --finetuned --log runs/week-3.jsonl
"""

import argparse
import asyncio
import json
import time
from datetime import UTC, datetime
from pathlib import Path

from docket.check_log import JsonlCheckLog
from docket.documents import PurchaseOrder
from docket.evaluation import differences
from docket.extraction import Extractor, Repairer
from docket.intake import Accepted, ToReview, check_delivery_note
from docket.llm import FinetunedExtractor, LlmToolExtractor, create_client
from docket.monitoring import record_of
from docket.settings import Settings
from docket.synthetic import TrainingChat


async def run(
    data: Path, first: int, count: int, log_path: Path, finetuned: bool, timeout: float
) -> None:
    settings = Settings()
    client = create_client(
        settings.model_url, settings.model_key.get_secret_value(), timeout=timeout, retries=0
    )
    tool_reader = LlmToolExtractor(client, settings.model)
    extractor: Extractor = FinetunedExtractor(client, settings.model) if finetuned else tool_reader
    repairer: Repairer | None = None if finetuned else tool_reader
    lines = data.read_text(encoding="utf-8").splitlines()[first : first + count]
    log = JsonlCheckLog(log_path)
    truth = log_path.with_suffix(".truth.jsonl")
    truth.unlink(missing_ok=True)
    log_path.unlink(missing_ok=True)
    for line in lines:
        chat = TrainingChat.model_validate_json(line)
        expected = chat.note
        order = PurchaseOrder(reference="PED-1", lines=expected.lines)
        started = time.monotonic()
        outcome = await check_delivery_note(
            extractor,
            chat.text,
            order,
            timeout=timeout,
            attempts=settings.attempts,
            backoff=settings.backoff,
            repairer=repairer,
            repairs=0 if finetuned else settings.check_repairs,
        )
        seconds = time.monotonic() - started
        checked = record_of(outcome, model=settings.model, at=datetime.now(UTC), seconds=seconds)
        await log.append(checked)
        match outcome:
            case Accepted(delivery_note=note) | ToReview(delivery_note=note):
                right = differences(expected, note) == ()
            case _:
                right = False
        silent = isinstance(outcome, Accepted) and not right
        with truth.open("a", encoding="utf-8") as file:
            file.write(json.dumps({"id": chat.id, "right": right, "silent": silent}) + "\n")
        print(f"{chat.id:>28}: {checked.decision}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("data", type=Path, help="a training/*.jsonl file of lesson 10.2")
    parser.add_argument("--first", type=int, default=0)
    parser.add_argument("--count", type=int, default=60)
    parser.add_argument("--log", type=Path, required=True)
    parser.add_argument("--finetuned", action="store_true", help="DOCKET_MODEL is the fine-tuned")
    parser.add_argument("--timeout", type=float, default=60)
    args = parser.parse_args()
    asyncio.run(run(args.data, args.first, args.count, args.log, args.finetuned, args.timeout))


if __name__ == "__main__":
    main()
