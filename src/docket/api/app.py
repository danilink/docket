"""The application factory."""

from fastapi import FastAPI

from docket.api.routes import router
from docket.extraction import Extractor, SimulatedExtractor
from docket.settings import Settings


def create_app(settings: Settings | None = None, extractor: Extractor | None = None) -> FastAPI:
    """Builds the application with its dependencies.

    Without arguments, it reads the settings from the environment and uses the simulated
    extractor. Tests pass their own.
    """
    settings = settings or Settings()

    app = FastAPI(title="Docket", version="0.1.0")
    app.state.settings = settings
    app.state.extractor = extractor or SimulatedExtractor(settings.simulated_latency)
    app.include_router(router)
    return app
