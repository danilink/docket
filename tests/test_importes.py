from decimal import Decimal

from docket.importes import con_iva


def test_con_iva_aplica_el_tipo() -> None:
    assert con_iva(Decimal("100"), Decimal("0.21")) == Decimal("121.00")


def test_con_iva_al_cero_por_ciento_no_cambia_el_importe() -> None:
    assert con_iva(Decimal("19.99"), Decimal("0")) == Decimal("19.99")


def test_con_iva_redondea_al_centimo_hacia_arriba_en_el_medio() -> None:
    assert con_iva(Decimal("19.99"), Decimal("0.21")) == Decimal("24.19")
    assert con_iva(Decimal("0.125"), Decimal("0")) == Decimal("0.13")


def test_los_importes_decimales_suman_exacto() -> None:
    cero = Decimal("0")
    assert con_iva(Decimal("0.1"), cero) + con_iva(Decimal("0.2"), cero) == Decimal("0.3")
