"""The application factory."""

from fastapi import FastAPI

from docket.api.routes import router
from docket.extraction import Extractor, SimulatedExtractor
from docket.llm import LlmExtractor, create_client
from docket.settings import Settings


def build_extractor(settings: Settings) -> Extractor:
    """The extractor the settings ask for.

    The real one gets a client without SDK retries: the extraction already retries
    on its own, with its own timeout and backoff.
    """
    match settings.extractor:
        case "simulated":
            return SimulatedExtractor(settings.simulated_latency)
        case "llm":
            client = create_client(
                settings.model_url,
                settings.model_key.get_secret_value(),
                timeout=settings.timeout,
                retries=0,
            )
            return LlmExtractor(client, settings.model, think=settings.think)


def create_app(settings: Settings | None = None, extractor: Extractor | None = None) -> FastAPI:
    """Builds the application with its dependencies.

    Without arguments, it reads the settings from the environment and builds the
    extractor they ask for. Tests pass their own.
    """
    settings = settings or Settings()

    app = FastAPI(title="Docket", version="0.1.0")
    app.state.settings = settings
    app.state.extractor = extractor or build_extractor(settings)
    app.include_router(router)
    return app
