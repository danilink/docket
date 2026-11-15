import pytest
from pydantic import ValidationError

from docket.ajustes import Ajustes


def leer_ajustes() -> Ajustes:
    """Lee los ajustes del entorno, sin ningún .env que pueda haber en la máquina."""
    return Ajustes(_env_file=None)  # pyright: ignore[reportCallIssue]


def test_sin_entorno_se_usan_los_valores_por_defecto() -> None:
    ajustes = leer_ajustes()

    assert ajustes.plazo == 10.0
    assert ajustes.concurrencia == 20
    assert ajustes.intentos == 3


def test_los_ajustes_se_leen_del_entorno_con_prefijo(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("DOCKET_PLAZO", "2.5")
    monkeypatch.setenv("DOCKET_CONCURRENCIA", "50")

    ajustes = leer_ajustes()

    assert ajustes.plazo == 2.5
    assert ajustes.concurrencia == 50


def test_un_ajuste_fuera_de_rango_impide_arrancar(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("DOCKET_CONCURRENCIA", "0")

    with pytest.raises(ValidationError):
        leer_ajustes()


def test_por_defecto_el_modelo_es_local() -> None:
    ajustes = leer_ajustes()

    assert ajustes.modelo_url == "http://localhost:11434"
    assert ajustes.modelo == "lfm3:1.7b-q4_K_M"
    assert ajustes.razonar is False


def test_la_clave_no_aparece_al_imprimir_los_ajustes(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("DOCKET_MODELO_CLAVE", "clave-muy-secreta")

    ajustes = leer_ajustes()

    assert "clave-muy-secreta" not in repr(ajustes)
    assert ajustes.modelo_clave.get_secret_value() == "clave-muy-secreta"
