"""Los endpoints. Traducen HTTP a llamadas al dominio y de vuelta; no deciden nada."""

from fastapi import APIRouter, HTTPException, Request

from docket.api.dependencias import AjustesDep, ExtractorDep
from docket.api.esquemas import (
    ComparacionEntrada,
    DocumentoFallido,
    ExtraccionEntrada,
    ExtraccionSalida,
    LineaComparada,
    Salud,
    a_linea_comparada,
)
from docket.comparacion import comparar
from docket.extraccion import extraer_lote
from docket.lote import ErrorLectura
from docket.modelo import Albaran

router = APIRouter()


@router.get("/salud")
def salud(request: Request) -> Salud:
    """Dice que el servicio está en marcha y qué versión es."""
    version: str = request.app.version
    return Salud(estado="ok", version=version)


@router.post("/comparaciones")
def comparar_documentos(entrada: ComparacionEntrada) -> list[LineaComparada]:
    """Compara un pedido con su albarán, artículo por artículo."""
    return [a_linea_comparada(resultado) for resultado in comparar(entrada.pedido, entrada.albaran)]


@router.post("/albaranes/extraccion")
async def extraer_albaranes(
    entrada: ExtraccionEntrada, ajustes: AjustesDep, extractor: ExtractorDep
) -> ExtraccionSalida:
    """Extrae un albarán de cada documento. Los que fallan no detienen a los demás."""
    if len(entrada.documentos) > ajustes.max_documentos:
        raise HTTPException(
            status_code=422,
            detail=f"Se aceptan como máximo {ajustes.max_documentos} documentos por petición.",
        )

    albaranes: list[Albaran] = []
    fallidos: list[DocumentoFallido] = []

    lecturas = extraer_lote(
        extractor,
        entrada.documentos,
        concurrencia=ajustes.concurrencia,
        plazo=ajustes.plazo,
        intentos=ajustes.intentos,
        espera=ajustes.espera,
    )
    async for lectura in lecturas:
        match lectura:
            case Albaran():
                albaranes.append(lectura)
            case ErrorLectura(numero_linea=posicion, errores=errores):
                fallidos.append(DocumentoFallido(posicion=posicion, errores=errores))

    return ExtraccionSalida(albaranes=tuple(albaranes), fallidos=tuple(fallidos))
