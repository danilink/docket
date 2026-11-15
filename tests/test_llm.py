import pytest
from anthropic.types import Message

from docket.ajustes import Ajustes
from docket.llm import configurar_razonamiento, cortada, crear_cliente, preguntar, texto_de


def test_crear_cliente_apunta_a_la_direccion_indicada() -> None:
    cliente = crear_cliente("http://localhost:11434", "ollama", plazo=5)

    assert str(cliente.base_url) == "http://localhost:11434"
    assert cliente.timeout == 5


@pytest.mark.parametrize(
    ("razonar", "tipo"),
    [
        pytest.param(False, "disabled", id="sin razonar"),
        pytest.param(True, "adaptive", id="razonando"),
    ],
)
def test_configurar_razonamiento(razonar: bool, tipo: str) -> None:
    assert configurar_razonamiento(razonar) == {"type": tipo}


def test_texto_de_une_los_bloques_de_texto_y_salta_el_razonamiento() -> None:
    mensaje = Message.model_validate(
        {
            "id": "msg_1",
            "type": "message",
            "role": "assistant",
            "model": "un-modelo",
            "content": [
                {"type": "thinking", "thinking": "50 menos 48 son 2.", "signature": ""},
                {"type": "text", "text": "Faltan 2 "},
                {"type": "text", "text": "arandelas."},
            ],
            "stop_reason": "end_turn",
            "usage": {"input_tokens": 40, "output_tokens": 21},
        }
    )

    assert texto_de(mensaje) == "Faltan 2 arandelas."


def mensaje_que_para_por(motivo: str) -> Message:
    return Message.model_validate(
        {
            "id": "msg_1",
            "type": "message",
            "role": "assistant",
            "model": "un-modelo",
            "content": [{"type": "text", "text": "Un pedido de compra es"}],
            "stop_reason": motivo,
            "usage": {"input_tokens": 20, "output_tokens": 5},
        }
    )


@pytest.mark.parametrize(
    ("motivo", "esperado"),
    [
        pytest.param("end_turn", False, id="termina"),
        pytest.param("max_tokens", True, id="se queda sin limite"),
    ],
)
def test_cortada(motivo: str, esperado: bool) -> None:
    assert cortada(mensaje_que_para_por(motivo)) is esperado


@pytest.mark.modelo
async def test_el_modelo_responde_a_una_pregunta(ajustes: Ajustes) -> None:
    cliente = crear_cliente(ajustes.modelo_url, ajustes.modelo_clave.get_secret_value(), plazo=60)

    mensaje = await preguntar(cliente, ajustes.modelo, "Di hola en una frase.", max_tokens=40)

    assert mensaje.stop_reason == "end_turn"
    assert texto_de(mensaje) != ""
    assert mensaje.usage.input_tokens > 0
    assert mensaje.usage.output_tokens > 0


@pytest.mark.modelo
async def test_con_un_limite_corto_la_respuesta_se_corta(ajustes: Ajustes) -> None:
    cliente = crear_cliente(ajustes.modelo_url, ajustes.modelo_clave.get_secret_value(), plazo=60)

    mensaje = await preguntar(
        cliente, ajustes.modelo, "Explica qué es un pedido de compra.", max_tokens=5
    )

    assert cortada(mensaje)
    assert mensaje.usage.output_tokens == 5
