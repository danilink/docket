"""Sends the text delivery notes of the golden dataset to a running Docket API, each with its
order, as real traffic would arrive (lesson 11.3). With --bench, the documents of a bench file
instead, each against the same small order (lesson 11.5).

    uv run python scripts/send_notes.py --url http://127.0.0.1:8002 [--bench bench/personal.json]
"""

import argparse
import json
from pathlib import Path

import httpx2

from docket.golden import parse_golden

GOLDEN = Path(__file__).parent.parent / "golden"


ORDER = {"reference": "PED-1", "lines": [{"sku": "nut-m6", "quantity": 20}]}


def send_bench(url: str, bench: Path) -> None:
    cases = json.loads(bench.read_text(encoding="utf-8"))
    with httpx2.Client(base_url=url, timeout=300) as client:
        for case in cases:
            reply = client.post(
                "/delivery-notes/check", json={"document": case["document"], "order": ORDER}
            )
            reply.raise_for_status()
            print(f"{case['id']:>36}: {reply.json()['decision']}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--url", default="http://127.0.0.1:8002")
    parser.add_argument("--bench", type=Path, help="a bench file with documents")
    args = parser.parse_args()
    if args.bench is not None:
        send_bench(args.url, args.bench)
        return
    cases = parse_golden((GOLDEN / "cases.jsonl").read_text(encoding="utf-8"))
    with httpx2.Client(base_url=args.url, timeout=300) as client:
        for case in cases:
            if case.kind != "text":
                continue
            document = (GOLDEN / case.file).read_text(encoding="utf-8")
            reply = client.post(
                "/delivery-notes/check",
                json={"document": document, "order": case.order.model_dump(mode="json")},
            )
            reply.raise_for_status()
            print(f"{case.id:>36}: {reply.json()['decision']}", flush=True)


if __name__ == "__main__":
    main()
