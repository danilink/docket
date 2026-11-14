"""Configuración de Docket.

Los valores salen, por este orden, de las variables de entorno (`DOCKET_PLAZO`),
de un fichero `.env` y de los valores por defecto de aquí. Se validan al arrancar.
"""

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Ajustes(BaseSettings):
    model_config = SettingsConfigDict(
        env_prefix="DOCKET_", env_file=".env", extra="ignore", frozen=True
    )

    plazo: float = Field(default=10.0, gt=0)
    """Segundos que se espera la respuesta del extractor en cada intento."""

    concurrencia: int = Field(default=20, ge=1, le=200)
    """Llamadas al extractor que puede haber en curso a la vez."""

    intentos: int = Field(default=3, ge=1)
    """Veces que se llama al extractor antes de dar un documento por fallido."""

    espera: float = Field(default=1.0, ge=0)
    """Segundos de espera antes del segundo intento; se dobla en cada uno."""

    max_documentos: int = Field(default=100, ge=1)
    """Documentos que se aceptan en una sola petición de extracción."""

    latencia_simulada: float = Field(default=0.05, ge=0)
    """Segundos que tarda el extractor simulado, mientras no haya un modelo real."""
