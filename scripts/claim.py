"""Writes the claim for an invoice against its delivery note, from two JSON files.

Usage: uv run python scripts/claim.py invoice.json delivery_note.json

Each file holds one document. If either does not validate, its errors go to stderr and
the script exits with 1.
"""

import argparse
import sys
from pathlib import Path

from pydantic import BaseModel

from docket.batch import ReadError, read_document
from docket.comparison import credit_note, describe_credit_note
from docket.documents import DeliveryNote, Invoice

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
    parser = argparse.ArgumentParser(description="Writes the claim for an invoice.")
    parser.add_argument("invoice", type=Path, help="a JSON invoice")
    parser.add_argument("delivery_note", type=Path, help="the JSON delivery note it arrived on")
    args = parser.parse_args()

    # Both files are read before exiting, so one run reports every error.
    invoice = read_file(Invoice, args.invoice)
    delivery_note = read_file(DeliveryNote, args.delivery_note)
    if invoice is None or delivery_note is None:
        raise SystemExit(1)

    print(describe_credit_note(credit_note(invoice, delivery_note)))


if __name__ == "__main__":
    main()
