from docket.lineas import (
    anotar_discrepancia,
    articulos_pendientes,
    estado_entrega,
    fusionar_albaranes,
    registrar_entrega,
)


def test_registrar_entrega_descuenta_lo_recibido() -> None:
    pedido = {"tornillo-m6": 20, "arandela-8": 50}

    pendiente = registrar_entrega(pedido, "arandela-8", 48)

    assert pendiente == {"tornillo-m6": 20, "arandela-8": 2}


def test_registrar_entrega_no_modifica_el_pedido() -> None:
    pedido = {"tornillo-m6": 20, "arandela-8": 50}

    registrar_entrega(pedido, "arandela-8", 48)

    assert pedido == {"tornillo-m6": 20, "arandela-8": 50}


def test_anotar_discrepancia_empieza_de_cero_en_cada_llamada() -> None:
    assert anotar_discrepancia("arandela-8") == ["arandela-8"]
    assert anotar_discrepancia("tuerca-m6") == ["tuerca-m6"]


def test_anotar_discrepancia_no_modifica_la_lista_recibida() -> None:
    previas = ["arandela-8"]

    todas = anotar_discrepancia("tuerca-m6", previas)

    assert todas == ["arandela-8", "tuerca-m6"]
    assert previas == ["arandela-8"]


def test_estado_entrega_distingue_cero_de_ausente() -> None:
    albaran = {"tornillo-m6": 20, "tuerca-m6": 0}

    assert estado_entrega(albaran, "tornillo-m6") == "recibidas 20 unidades"
    assert estado_entrega(albaran, "tuerca-m6") == "recibidas 0 unidades"
    assert estado_entrega(albaran, "arandela-8") == "no figura en el albarán"


def test_fusionar_albaranes_suma_y_conserva_los_articulos_de_ambos() -> None:
    primero = {"tornillo-m6": 10, "arandela-8": 48}
    segundo = {"tornillo-m6": 10, "tuerca-m6": 30}

    total = fusionar_albaranes(primero, segundo)

    assert total == {"tornillo-m6": 20, "arandela-8": 48, "tuerca-m6": 30}
    assert primero == {"tornillo-m6": 10, "arandela-8": 48}
    assert segundo == {"tornillo-m6": 10, "tuerca-m6": 30}


def test_articulos_pendientes_cuenta_lo_ausente_como_cero() -> None:
    pedido = {"tornillo-m6": 20, "arandela-8": 50, "tuerca-m6": 30}
    albaran = {"tornillo-m6": 20, "arandela-8": 48}

    assert articulos_pendientes(pedido, albaran) == ["arandela-8", "tuerca-m6"]
    assert pedido == {"tornillo-m6": 20, "arandela-8": 50, "tuerca-m6": 30}
    assert albaran == {"tornillo-m6": 20, "arandela-8": 48}
