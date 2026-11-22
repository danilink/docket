"""Prints the JSON body of POST /delivery-notes/check-document for a case of the bench: the case
as a document of the given kind, in base64, and an order with its expected lines.

Usage: uv run python scripts/document_request.py table-with-signature --kind photo > request.json
       curl -s localhost:8001/delivery-notes/check-document \\
            -H 'content-type: application/json' -d @request.json
"""

import argparse
import base64
import json
from pathlib import Path

from check_documents import KINDS

from docket.evaluation import parse_cases

BENCH = Path(__file__).parent.parent / "bench" / "delivery-notes.json"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("name", help="a case of the bench")
    parser.add_argument("--kind", choices=sorted(KINDS), default="photo")
    args = parser.parse_args()

    cases = parse_cases(BENCH.read_text(encoding="utf-8"))
    position, case = next(
        (position, case) for position, case in enumerate(cases, start=1) if case.name == args.name
    )
    data, media_type = KINDS[args.kind](case, position)
    order = {
        "reference": f"PED-{position}",
        "lines": [line.model_dump() for line in case.expected.lines],
    }
    body = {"content": base64.b64encode(data).decode("ascii"), "media_type": media_type}
    print(json.dumps({**body, "order": order}))


if __name__ == "__main__":
    main()
