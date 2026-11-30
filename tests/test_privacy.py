import json
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest

from docket.documents import PurchaseOrder
from docket.pending import PendingQueue, Queued, Resolved, purge_documents, waiting
from docket.privacy import find_personal, redact, valid_iban, valid_id

BENCH = Path(__file__).parent.parent / "bench" / "personal.json"
AT = datetime(2026, 11, 27, 9, 0, tzinfo=UTC)
ORDER = PurchaseOrder.model_validate(
    {"reference": "PED-1", "lines": [{"sku": "nut-m6", "quantity": 20}]}
)


@pytest.mark.parametrize(
    ("prefix", "digits", "letter", "valid"),
    [
        ("", "48213765", "S", True),
        ("", "48213765", "A", False),
        ("X", "4521873", "G", True),
        ("", "4521873", "G", False),
    ],
    ids=["dni", "dni-wrong-letter", "nie", "seven-digits-no-prefix"],
)
def test_an_id_needs_its_control_letter(prefix: str, digits: str, letter: str, valid: bool) -> None:
    assert valid_id(prefix, digits, letter) is valid


def test_an_iban_needs_its_check_digits() -> None:
    assert valid_iban("ES91 2100 0418 4502 0005 1332")
    assert not valid_iban("ES92 2100 0418 4502 0005 1332")


def test_the_detector_finds_what_the_bench_expects_and_invents_nothing() -> None:
    cases = json.loads(BENCH.read_text(encoding="utf-8"))
    found = invented = expected_total = 0
    for case in cases:
        got = {(item.kind, item.text) for item in find_personal(case["document"])}
        expected = {(item["kind"], item["text"]) for item in case["expected"]}
        found += len(got & expected)
        invented += len(got - expected)
        expected_total += len(expected)

    assert invented == 0
    assert (found, expected_total) == (16, 18)


def test_a_company_after_a_person_label_is_not_a_person() -> None:
    assert find_personal("Entregado a: Construcciones Beltrán, S.L.") == ()


def test_redacting_keeps_everything_else() -> None:
    text = "Conductor: Andrés Molina, DNI 48213765S, tel. 612 345 678\nnut-m6 .... 40"

    assert redact(text) == "Conductor: [NAME], DNI [ID], tel. [PHONE]\nnut-m6 .... 40"


def test_old_resolved_notes_lose_their_documents_and_keep_their_record() -> None:
    old, recent, open_note = (
        Queued(id=name, at=AT, document=f"albarán {name}", order=ORDER)
        for name in ("old", "recent", "open")
    )
    entries = [
        old,
        recent,
        open_note,
        Resolved(id="old", at=AT, decision="accepted"),
        Resolved(id="recent", at=AT + timedelta(days=29), decision="to_review"),
    ]

    kept = purge_documents(entries, AT + timedelta(days=31), keep=timedelta(days=30))

    documents = [entry.id for entry in kept if isinstance(entry, Queued)]
    assert documents == ["recent", "open"]
    assert [entry.id for entry in kept if isinstance(entry, Resolved)] == ["old", "recent"]
    assert [entry.id for entry in waiting(kept)] == ["open"]


def test_a_note_queued_again_after_it_was_resolved_keeps_its_document() -> None:
    first = Queued(id="note", at=AT, document="albarán", order=ORDER)
    again = Queued(id="note", at=AT + timedelta(days=40), document="albarán", order=ORDER)
    entries = [first, Resolved(id="note", at=AT, decision="accepted"), again]

    kept = purge_documents(entries, AT + timedelta(days=41), keep=timedelta(days=30))

    assert [entry for entry in kept if isinstance(entry, Queued)] == [again]
    assert waiting(kept) == [again]


async def test_the_purge_rewrites_the_file_at_once(tmp_path: Path) -> None:
    queue = PendingQueue(tmp_path / "pending.jsonl")
    note = await queue.add("Conductor: Andrés Molina", ORDER, AT)
    await queue.resolve(note, "accepted", AT)

    assert await queue.purge(AT + timedelta(days=1), keep=timedelta(hours=1)) == 1

    content = (tmp_path / "pending.jsonl").read_text(encoding="utf-8")
    assert "Andrés" not in content
    assert '"resolved"' in content
    assert not (tmp_path / "pending.jsonl.tmp").exists()
