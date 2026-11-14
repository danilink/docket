"""Lo que un endpoint puede pedir. FastAPI lo resuelve en cada petición."""

from typing import Annotated

from fastapi import Depends, Request

from docket.ajustes import Ajustes
from docket.extraccion import Extractor


def obtener_ajustes(request: Request) -> Ajustes:
    ajustes: Ajustes = request.app.state.ajustes
    return ajustes


def obtener_extractor(request: Request) -> Extractor:
    extractor: Extractor = request.app.state.extractor
    return extractor


AjustesDep = Annotated[Ajustes, Depends(obtener_ajustes)]
ExtractorDep = Annotated[Extractor, Depends(obtener_extractor)]
