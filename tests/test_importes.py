import pytest

from docket.importes import con_iva


def test_con_iva_aplica_el_tipo() -> None:
    assert con_iva(100.0, 0.21) == pytest.approx(121.0)


def test_con_iva_al_cero_por_ciento_no_cambia_el_importe() -> None:
    assert con_iva(19.99, 0.0) == 19.99


def test_con_iva_al_tipo_reducido() -> None:
    assert con_iva(50.0, 0.10) == pytest.approx(55.0)
