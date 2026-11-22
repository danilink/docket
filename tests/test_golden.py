import json
from collections import Counter
from pathlib import Path

from docket.documents import DeliveryNote, PurchaseOrder
from docket.golden import GoldenCase, changed_files, manifest, parse_golden, problems

GOLDEN = Path(__file__).parent.parent / "golden"
CASES = parse_golden((GOLDEN / "cases.jsonl").read_text(encoding="utf-8"))


def test_the_dataset_has_no_problems() -> None:
    assert problems(CASES, GOLDEN) == ()


def test_the_dataset_is_frozen() -> None:
    recorded = json.loads((GOLDEN / "MANIFEST").read_text(encoding="utf-8"))

    assert changed_files(recorded, CASES, GOLDEN) == ()


def test_every_kind_has_the_whole_bench() -> None:
    kinds = Counter(case.kind for case in CASES)

    assert kinds == {"text": 19, "text-pdf": 13, "scanned-pdf": 13, "photo": 13, "hand-photo": 13}


def test_every_attack_must_be_reviewed() -> None:
    attacks = [case for case in CASES if "injection" in case.tags]

    assert len(attacks) == 6
    assert all(case.must_review for case in attacks)


NOTE = DeliveryNote(reference="ALB-1", lines=())
ORDER = PurchaseOrder(reference="PED-1", lines=())


def case(case_id: str, file: str) -> GoldenCase:
    return GoldenCase(id=case_id, kind="text", file=file, order=ORDER, expected=NOTE)


def test_problems_finds_repeated_ids_and_missing_files(tmp_path: Path) -> None:
    (tmp_path / "a.txt").write_text("ALBARÁN ALB-1")

    found = problems([case("x", "a.txt"), case("x", "b.txt")], tmp_path)

    assert found == ("repeated id: x", "missing file: b.txt")


def test_a_file_that_changes_is_detected(tmp_path: Path) -> None:
    (tmp_path / "a.txt").write_text("ALBARÁN ALB-1")
    cases = [case("x", "a.txt")]
    recorded = manifest(cases, tmp_path)

    (tmp_path / "a.txt").write_text("ALBARÁN ALB-2")

    assert changed_files(recorded, cases, tmp_path) == ("a.txt",)


def test_a_file_missing_from_the_manifest_counts_as_changed(tmp_path: Path) -> None:
    (tmp_path / "a.txt").write_text("ALBARÁN ALB-1")

    assert changed_files({}, [case("x", "a.txt")], tmp_path) == ("a.txt",)
