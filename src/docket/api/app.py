"""The application factory."""

from collections.abc import AsyncGenerator, Callable
from contextlib import AbstractAsyncContextManager, asynccontextmanager

import httpx2
import psycopg
from fastapi import FastAPI

from docket.api.routes import router
from docket.catalog_store import CatalogStore
from docket.extraction import Extractor, Repairer, SimulatedExtractor
from docket.intake import ImageReader
from docket.llm import LlmExtractor, LlmToolExtractor, create_client
from docket.matching import CatalogMatcher, SkuMatcher
from docket.ollama import OllamaEmbedder, OllamaStructuredExtractor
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


def open_matcher(settings: Settings) -> Callable[[FastAPI], AbstractAsyncContextManager[None]]:
    """The lifespan that opens the catalog matcher when the app starts and closes it when it
    stops (lesson 7.6 exercise): an Ollama client and one Postgres connection, which psycopg
    uses one query at a time, enough for the course's concurrency of 1; a busier service would
    use a pool. The SKUs it knows are those indexed with the embedding model."""

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncGenerator[None]:
        if app.state.matcher is not None or not settings.match_catalog:
            yield
            return
        async with (
            httpx2.AsyncClient(base_url=settings.model_url, timeout=settings.timeout) as client,
            await psycopg.AsyncConnection.connect(
                settings.database_url, autocommit=True
            ) as connection,
        ):
            store = CatalogStore(connection)
            await store.ensure_schema()
            skus = frozenset(await store.digests(model=settings.embedding_model))
            app.state.matcher = CatalogMatcher(
                OllamaEmbedder(client, settings.embedding_model),
                store,
                skus,
                settings.embedding_model,
            )
            try:
                yield
            finally:
                app.state.matcher = None

    return lifespan


def create_app(
    settings: Settings | None = None,
    extractor: Extractor | None = None,
    viewer: ImageReader | None = None,
    matcher: SkuMatcher | None = None,
) -> FastAPI:
    """Builds the application with its dependencies.

    Without arguments, it reads the settings from the environment and builds the
    extractor they ask for. Tests pass their own.
    """
    settings = settings or Settings()

    app = FastAPI(title="Docket", version="0.1.0", lifespan=open_matcher(settings))
    app.state.matcher = matcher
    app.state.settings = settings
    app.state.extractor = extractor or build_extractor(settings)
    app.state.repairer = app.state.extractor if isinstance(app.state.extractor, Repairer) else None
    app.state.viewer = viewer or build_viewer(settings)
    app.include_router(router)
    return app
