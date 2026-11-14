"""Punto de entrada del servidor: `uv run fastapi dev`."""

from docket.api.app import crear_app

app = crear_app()
