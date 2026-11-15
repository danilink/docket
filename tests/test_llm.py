import pytest
from anthropic.types import Message, MessageParam

from docket.ajustes import Ajustes
from docket.coste import Consumo
from docket.llm import (
    comprobar_turnos,
    configurar_razonamiento,
    consumo_de,
    continuar,
    conversar,
    cortada,
    crear_cliente,
    preguntar,
    recortar,
    texto_de,
)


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


def test_consumo_de_traduce_el_uso_de_la_respuesta() -> None:
    assert consumo_de(mensaje_que_para_por("end_turn")) == Consumo(20, 5)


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


def test_continuar_devuelve_una_conversacion_nueva_sin_tocar_la_anterior() -> None:
    historial: list[MessageParam] = [{"role": "user", "content": "Me llamo Ana."}]
    respuesta = mensaje_que_para_por("end_turn")

    siguiente = continuar(historial, respuesta, "¿Cómo me llamo?")

    assert [mensaje["role"] for mensaje in siguiente] == ["user", "assistant", "user"]
    assert siguiente[1]["content"] == respuesta.content
    assert siguiente[2]["content"] == "¿Cómo me llamo?"
    assert len(historial) == 1


def test_una_conversacion_que_alterna_es_valida() -> None:
    comprobar_turnos(
        [
            {"role": "user", "content": "Hola."},
            {"role": "assistant", "content": "Hola, ¿en qué te ayudo?"},
            {"role": "user", "content": "¿Qué es un albarán?"},
        ]
    )


@pytest.mark.parametrize(
    ("historial", "motivo"),
    [
        pytest.param([], "vacía", id="vacia"),
        pytest.param(
            [{"role": "assistant", "content": "Hola."}, {"role": "user", "content": "¿Qué?"}],
            "empezar",
            id="empieza el asistente",
        ),
        pytest.param(
            [{"role": "user", "content": "Hola."}, {"role": "user", "content": "¿Estás?"}],
            "seguidos",
            id="dos del usuario seguidos",
        ),
        pytest.param(
            [{"role": "user", "content": "Hola."}, {"role": "assistant", "content": "Hola."}],
            "último",
            id="acaba el asistente",
        ),
    ],
)
def test_una_conversacion_mal_formada_se_rechaza(
    historial: list[MessageParam], motivo: str
) -> None:
    with pytest.raises(ValueError, match=motivo):
        comprobar_turnos(historial)


CINCO_MENSAJES: list[MessageParam] = [
    {"role": "user", "content": "u1"},
    {"role": "assistant", "content": "a1"},
    {"role": "user", "content": "u2"},
    {"role": "assistant", "content": "a2"},
    {"role": "user", "content": "u3"},
]


@pytest.mark.parametrize(
    ("turnos", "contenidos"),
    [
        pytest.param(1, ["u3"], id="un turno"),
        pytest.param(2, ["u2", "a2", "u3"], id="dos turnos"),
        pytest.param(5, ["u1", "a1", "u2", "a2", "u3"], id="mas turnos de los que hay"),
    ],
)
def test_recortar_conserva_los_ultimos_turnos(turnos: int, contenidos: list[str]) -> None:
    recortado = recortar(CINCO_MENSAJES, turnos)

    assert [mensaje["content"] for mensaje in recortado] == contenidos
    comprobar_turnos(recortado)
    assert len(CINCO_MENSAJES) == 5


def test_recortar_a_cero_turnos_es_un_error() -> None:
    with pytest.raises(ValueError, match="al menos un turno"):
        recortar(CINCO_MENSAJES, 0)


@pytest.mark.modelo
async def test_cada_turno_reenvia_todo_lo_anterior(ajustes: Ajustes) -> None:
    cliente = crear_cliente(ajustes.modelo_url, ajustes.modelo_clave.get_secret_value(), plazo=60)
    historial: list[MessageParam] = [{"role": "user", "content": "Me llamo Ana."}]

    primera = await conversar(cliente, ajustes.modelo, historial, max_tokens=30)
    historial = continuar(historial, primera, "¿Cómo me llamo?")
    segunda = await conversar(cliente, ajustes.modelo, historial, max_tokens=30)

    assert segunda.usage.input_tokens > primera.usage.input_tokens + primera.usage.output_tokens


@pytest.mark.modelo
async def test_una_secuencia_de_parada_corta_la_respuesta(ajustes: Ajustes) -> None:
    cliente = crear_cliente(ajustes.modelo_url, ajustes.modelo_clave.get_secret_value(), plazo=60)
    pregunta: list[MessageParam] = [
        {"role": "user", "content": "Enumera cinco artículos de ferretería en una lista numerada."}
    ]

    mensaje = await conversar(cliente, ajustes.modelo, pregunta, max_tokens=120, paradas=["3."])

    assert "3." not in texto_de(mensaje)
