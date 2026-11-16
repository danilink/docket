"""Reconciles an order, its delivery note and its invoice, from three JSON files.

Usage: uv run python scripts/reconcile.py order.json delivery_note.json invoice.json

Each file holds one document. The script writes one line per article and then the claim.
It exits with 0 when the reconciliation is clean, and with 1 when it is not or when a
file does not validate (its errors go to stderr).
"""

import argparse
import sys
from pathlib import Path

from pydantic import BaseModel

from docket.batch import ReadError, read_document
from docket.comparison import describe, describe_credit_note, reconcile
from docket.documents import DeliveryNote, Invoice, PurchaseOrder

ONLY_LINE = 1  # a whole file is one document, so every reading comes from line 1


def read_file[T: BaseModel](model: type[T], path: Path) -> T | None:
    """The document in the file, or `None` once its errors are written."""
    reading = read_document(model, ONLY_LINE, path.read_text(encoding="utf-8"))
    if isinstance(reading, ReadError):
        print(f"{path} is not a valid {model.__name__}:", file=sys.stderr)
        for error in reading.errors:
            print(f"  {error}", file=sys.stderr)
        return None
    return reading


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Reconciles an order with its delivery note and its invoice."
    )
    parser.add_argument("order", type=Path, help="a JSON purchase order")
    parser.add_argument("delivery_note", type=Path, help="the JSON delivery note it arrived on")
    parser.add_argument("invoice", type=Path, help="the JSON invoice for that delivery")
    args = parser.parse_args()

    # The three files are read before exiting, so one run reports every error.
    order = read_file(PurchaseOrder, args.order)
    delivery_note = read_file(DeliveryNote, args.delivery_note)
    invoice = read_file(Invoice, args.invoice)
    if order is None or delivery_note is None or invoice is None:
        raise SystemExit(1)

    reconciliation = reconcile(order, delivery_note, invoice)
    for result in reconciliation.delivery:
        print(describe(result))
    print()
    print(describe_credit_note(reconciliation.credit))

    if not reconciliation.clean:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
