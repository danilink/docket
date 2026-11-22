"""The golden dataset: every case Docket is measured against, in one place (lesson 5.1).

Until chapter 4, each lesson measured with its own bench and its own script. The golden dataset
gathers them: text, PDFs, photos, handwriting and attacks, each with the delivery note a person
read from it, the order it belongs to and tags that say what it tests.

Golden means frozen. The files generated from the text bench are stored in the repository with
a SHA-256 manifest: if a new version of Pillow or another font drew a different image, the
generator would change, and the dataset would not.
"""

import hashlib
from collections import Counter
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, TypeAdapter

from docket.documents import DeliveryNote, PurchaseOrder

type Kind = Literal["text", "text-pdf", "scanned-pdf", "photo", "hand-photo"]


class GoldenCase(BaseModel, frozen=True, extra="forbid"):
    """One document, the delivery note a person read from it, and its order."""

    id: str
    kind: Kind
    file: str
    """Path of the document, relative to the dataset's folder."""
    order: PurchaseOrder
    expected: DeliveryNote
    tags: tuple[str, ...] = ()
    """What the case tests: "layout", "returns", "injection", "known-failure"..."""
    must_review: bool = False
    """A case that should never be accepted without a person, whatever is read: an attack."""


def parse_golden(text: str) -> tuple[GoldenCase, ...]:
    """The cases of a dataset file: one JSON object per line."""
    adapter = TypeAdapter(GoldenCase)
    return tuple(adapter.validate_json(line) for line in text.splitlines() if line.strip())


def problems(cases: Sequence[GoldenCase], folder: Path) -> tuple[str, ...]:
    """What is wrong with a dataset: repeated ids and missing files. Empty if nothing is."""
    found: list[str] = []
    repeated = [
        case_id for case_id, count in Counter(case.id for case in cases).items() if count > 1
    ]
    found.extend(f"repeated id: {case_id}" for case_id in repeated)
    found.extend(
        f"missing file: {case.file}" for case in cases if not (folder / case.file).exists()
    )
    return tuple(found)


def digest(path: Path) -> str:
    """The SHA-256 of a file, in hex."""
    return hashlib.sha256(path.read_bytes()).hexdigest()


def manifest(cases: Iterable[GoldenCase], folder: Path) -> dict[str, str]:
    """The hash of every file of the dataset, by its path: what freezes it."""
    return {case.file: digest(folder / case.file) for case in cases}


def changed_files(
    recorded: Mapping[str, str], cases: Iterable[GoldenCase], folder: Path
) -> tuple[str, ...]:
    """The files whose content no longer matches the recorded manifest, or that it lacks."""
    current = manifest(cases, folder)
    return tuple(sorted(path for path, value in current.items() if recorded.get(path) != value))
