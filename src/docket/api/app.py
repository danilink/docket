"""The application factory."""

import httpx2
from fastapi import FastAPI

from docket.api.routes import router
from docket.extraction import Extractor, Repairer, SimulatedExtractor
from docket.intake import ImageReader
from docket.llm import LlmExtractor, LlmToolExtractor, create_client
from docket.ollama import OllamaStructuredExtractor
from docket.settings import Settings


def build_extractor(settings: Settings) -> Extractor:
    """The extractor the settings ask for.

    The real one gets a client without SDK retries: the extraction already retries
    on its own, with its own timeout and backoff.
    """
    match settings.extractor:
        case "simulated":
            return SimulatedExtractor(settings.simulated_latency)
        case "native":
            client = httpx2.AsyncClient(base_url=settings.model_url, timeout=settings.timeout)
            return OllamaStructuredExtractor(client, settings.model)
        case "llm" | "tool":
            client = create_client(
                settings.model_url,
                settings.model_key.get_secret_value(),
                timeout=settings.timeout,
                retries=0,
            )
            if settings.extractor == "tool":
                return LlmToolExtractor(client, settings.model, think=settings.think)
            return LlmExtractor(client, settings.model, think=settings.think)


def build_viewer(settings: Settings) -> ImageReader:
    """The vision model that reads scanned PDFs and photos (lesson 4.6): the same service as the
    text model, a model that sees. Its client has no SDK retries, like the extractor's."""
    client = create_client(
        settings.model_url,
        settings.model_key.get_secret_value(),
        timeout=settings.timeout,
        retries=0,
    )
    return LlmToolExtractor(client, settings.vision_model, think=settings.think)


def create_app(
    settings: Settings | None = None,
    extractor: Extractor | None = None,
    viewer: ImageReader | None = None,
) -> FastAPI:
    """Builds the application with its dependencies.

    Without arguments, it reads the settings from the environment and builds the
    extractor they ask for. Tests pass their own.
    """
    settings = settings or Settings()

    app = FastAPI(title="Docket", version="0.1.0")
    app.state.settings = settings
    app.state.extractor = extractor or build_extractor(settings)
    app.state.repairer = app.state.extractor if isinstance(app.state.extractor, Repairer) else None
    app.state.viewer = viewer or build_viewer(settings)
    app.include_router(router)
    return app
