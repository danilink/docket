from decimal import Decimal

import pytest
from pydantic import ValidationError

from docket.documents import (
    DeliveryNote,
    Invoice,
    InvoiceLine,
    Line,
    PurchaseOrder,
    Sku,
    first,
    total_units,
)

SCREW = Line(sku=Sku("screw-m6"), quantity=20)
WASHER = Line(sku=Sku("washer-8"), quantity=50)


def test_two_lines_with_the_same_data_are_equal() -> None:
    assert Line(sku=Sku("screw-m6"), quantity=20) == SCREW


def test_a_line_cannot_be_modified() -> None:
    with pytest.raises(ValidationError):
        SCREW.quantity = 0  # pyright: ignore[reportAttributeAccessIssue]


def test_model_copy_returns_a_new_line() -> None:
    partial = WASHER.model_copy(update={"quantity": 48})

    assert partial == Line(sku=Sku("washer-8"), quantity=48)
    assert WASHER.quantity == 50


def test_total_units_works_for_orders_and_delivery_notes() -> None:
    assert total_units(PurchaseOrder(reference="PED-1042", lines=(SCREW, WASHER))) == 70
    assert total_units(DeliveryNote(reference="ALB-7731", lines=(SCREW,))) == 20


def test_first_returns_none_if_nothing_matches() -> None:
    lines = (SCREW, WASHER)

    assert first(lines, lambda line: line.quantity > 30) == WASHER
    assert first(lines, lambda line: line.quantity > 99) is None


def test_a_valid_line_is_built_from_a_dictionary() -> None:
    assert Line.model_validate({"sku": "screw-m6", "quantity": 20}) == SCREW


@pytest.mark.parametrize(
    "data",
    [
        pytest.param({"sku": "screw-m6", "quantity": "twenty"}, id="quantity with letters"),
        pytest.param({"sku": "screw-m6", "quantity": -1}, id="negative quantity"),
        pytest.param({"sku": "Screw M6", "quantity": 20}, id="sku with spaces"),
        pytest.param({"sku": "screw-m6", "quantity": 20, "precio": 3}, id="unknown field"),
    ],
)
def test_an_invalid_line_is_rejected(data: dict[str, object]) -> None:
    with pytest.raises(ValidationError):
        Line.model_validate(data)


@pytest.mark.parametrize("written", ["  ped-1042 ", "PED-1042", "Ped-1042"])
def test_the_reference_is_normalized(written: str) -> None:
    order = PurchaseOrder.model_validate({"reference": written, "lines": []})

    assert order.reference == "PED-1042"


def test_the_reference_must_have_the_document_prefix() -> None:
    with pytest.raises(ValidationError):
        PurchaseOrder.model_validate({"reference": "ALB-7731", "lines": []})


def test_an_order_does_not_allow_repeated_skus() -> None:
    with pytest.raises(ValidationError, match="there are repeated SKUs"):
        PurchaseOrder(reference="PED-1042", lines=(SCREW, SCREW))


def test_an_order_is_read_from_json_and_written_back() -> None:
    text = '{"reference":"PED-1042","lines":[{"sku":"screw-m6","quantity":20}]}'

    order = PurchaseOrder.model_validate_json(text)

    assert order == PurchaseOrder(reference="PED-1042", lines=(SCREW,))
    assert order.model_dump_json() == text


def test_the_error_says_where_the_failure_is() -> None:
    text = """
    {"reference": "PED-1042",
     "lines": [{"sku": "screw-m6", "quantity": 20},
                {"sku": "washer-8", "quantity": "cincuenta"}]}
    """

    with pytest.raises(ValidationError) as captured:
        PurchaseOrder.model_validate_json(text)

    (error,) = captured.value.errors()
    assert error["loc"] == ("lines", 1, "quantity")
    assert error["type"] == "int_parsing"


def test_the_schema_declares_the_constraints() -> None:
    schema = Line.model_json_schema()

    assert schema["properties"]["quantity"] == {
        "minimum": 0,
        "title": "Quantity",
        "type": "integer",
    }
    assert schema["required"] == ["sku", "quantity"]
    assert schema["additionalProperties"] is False


INVOICE = {
    "reference": "FAC-2291",
    "lines": [{"sku": "screw-m6", "quantity": 20, "unitPrice": "0.35"}],
    "total": "7.00",
}


def test_an_invoice_is_read_with_the_supplier_names() -> None:
    invoice = Invoice.model_validate(INVOICE)

    assert invoice.lines == (
        InvoiceLine(sku=Sku("screw-m6"), quantity=20, unit_price=Decimal("0.35")),
    )
    assert invoice.total == Decimal("7.00")


def test_an_invoice_whose_total_does_not_match_is_rejected() -> None:
    with pytest.raises(ValidationError, match="the lines add up to"):
        Invoice.model_validate({**INVOICE, "total": "7.50"})


def test_an_amount_does_not_allow_more_than_two_decimals() -> None:
    line = {"sku": "screw-m6", "quantity": 20, "unitPrice": "0.355"}

    with pytest.raises(ValidationError):
        Invoice.model_validate({**INVOICE, "lines": [line]})


def test_the_delivery_note_schema_carries_the_reference_pattern() -> None:
    reference = DeliveryNote.model_json_schema()["properties"]["reference"]

    assert reference["type"] == "string"
    assert reference["pattern"] == "^ALB-[0-9]+$"


def test_a_sku_is_lowercased_before_it_is_validated() -> None:
    assert Line.model_validate({"sku": " SCREW-M6 ", "quantity": 20}) == SCREW


@pytest.mark.parametrize(
    "dash", ["\u2013", "\u2014", "\u2212", "\u2010"], ids=["en", "em", "minus", "hyphen"]
)
def test_a_look_alike_dash_is_read_as_a_hyphen(dash: str) -> None:
    note = DeliveryNote.model_validate(
        {"reference": f"ALB{dash}7731", "lines": [{"sku": f"screw{dash}m6", "quantity": 20}]}
    )

    assert note.reference == "ALB-7731"
    assert note.lines[0].sku == "screw-m6"
