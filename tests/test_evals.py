from collections.abc import Iterator
from pathlib import Path

from docket.documents import DeliveryNote, Line, PurchaseOrder, Sku
from docket.evals import run_case
from docket.golden import GoldenCase
from docket.images import render_text, system_font
from tests.doubles import FixedExtractor, ScriptedViewer

NOTE = DeliveryNote(reference="ALB-1", lines=(Line(sku=Sku("nut-m6"), quantity=20),))
ORDER = PurchaseOrder(reference="PED-1", lines=NOTE.lines)


def ticking(*times: float) -> Iterator[float]:
    yield from times


def golden(tmp_path: Path, kind: str, name: str, data: bytes) -> GoldenCase:
    (tmp_path / name).write_bytes(data)
    return GoldenCase.model_validate(
        {"id": name, "kind": kind, "file": name, "order": ORDER, "expected": NOTE}
    )


async def test_a_text_case_goes_through_the_text_extractor(tmp_path: Path) -> None:
    case = golden(tmp_path, "text", "a.txt", "ALBARÁN ALB-1\n20 nut-m6".encode())
    clock = ticking(10.0, 12.5)
    reader = FixedExtractor(NOTE.model_dump_json())

    result = await run_case(
        case, tmp_path, reader, ScriptedViewer([]), timeout=1.0, clock=lambda: next(clock)
    )

    assert (result.decision, result.reading, result.seconds) == ("accepted", NOTE, 2.5)
    assert reader.calls == ["ALBARÁN ALB-1\n20 nut-m6"]


async def test_a_photo_goes_through_the_image_reader(tmp_path: Path) -> None:
    case = golden(tmp_path, "photo", "a.png", render_text("ALBARÁN ALB-1", system_font()).data)
    viewer = ScriptedViewer([NOTE.model_dump_json(), NOTE.model_dump_json()])

    result = await run_case(case, tmp_path, FixedExtractor("{}"), viewer, timeout=1.0)

    assert result.decision == "accepted"
    assert viewer.calls == 2


async def test_a_case_keeps_to_its_budget_of_calls(tmp_path: Path) -> None:
    case = golden(tmp_path, "photo", "a.png", render_text("ALBARÁN ALB-1", system_font()).data)
    viewer = ScriptedViewer([NOTE.model_dump_json(), NOTE.model_dump_json()])

    result = await run_case(case, tmp_path, FixedExtractor("{}"), viewer, timeout=1.0, max_calls=1)

    assert result.decision == "to_review"
    assert viewer.calls == 1
