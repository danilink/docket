"""La fábrica de la aplicación."""

from fastapi import FastAPI

from docket.ajustes import Ajustes
from docket.api.rutas import router
from docket.extraccion import Extractor, ExtractorSimulado


def crear_app(ajustes: Ajustes | None = None, extractor: Extractor | None = None) -> FastAPI:
    """Construye la aplicación con sus dependencias.

    Sin argumentos, lee los ajustes del entorno y usa el extractor simulado. Los
    tests pasan los suyos.
    """
    ajustes = ajustes or Ajustes()

    app = FastAPI(title="Docket", version="0.1.0")
    app.state.ajustes = ajustes
    app.state.extractor = extractor or ExtractorSimulado(ajustes.latencia_simulada)
    app.include_router(router)
    return app
