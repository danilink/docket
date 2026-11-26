"""The application factory."""

from collections.abc import AsyncGenerator, Callable
from contextlib import AbstractAsyncContextManager, AsyncExitStack, asynccontextmanager
from datetime import date

import httpx2
import psycopg
from fastapi import FastAPI
from psycopg.rows import TupleRow

from docket.api.routes import router
from docket.assistant import HistoryAnswerer, HistoryAssistant
from docket.catalog_store import CatalogStore
from docket.extraction import Extractor, Repairer, SimulatedExtractor
from docket.history_store import HistoryStore
from docket.incident_index import IncidentIndex
from docket.intake import ImageReader
from docket.llm import (
    CallFailure,
    FinetunedExtractor,
    LlmExtractor,
    LlmToolExtractor,
    ToolAnswer,
    answer_with_tools,
    create_client,
)
from docket.matching import CatalogMatcher, SkuMatcher
from docket.ollama import OllamaAnswerer, OllamaEmbedder, OllamaStructuredExtractor
from docket.rag import Answer
from docket.retrieval import retrieve
from docket.routing import Route, Router, build_router, parse_route_examples, route_question
from docket.settings import Settings
from docket.tools import HistoryTools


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
        case "finetuned":
            client = create_client(
                settings.model_url,
                settings.model_key.get_secret_value(),
                timeout=settings.timeout,
                retries=0,
            )
            return FinetunedExtractor(client, settings.model)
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


def open_services(settings: Settings) -> Callable[[FastAPI], AbstractAsyncContextManager[None]]:
    """The lifespan that opens what the settings ask for when the app starts, and closes it when
    it stops: the catalog matcher (lesson 7.6 exercise) and the history assistant (lesson 8.6
    exercise). They share an Ollama client and one Postgres connection, which psycopg uses one
    query at a time, enough for the course's concurrency of 1; a busier service would use a
    pool. Nothing here calls a model: the assistant's router embeds its examples on the first
    question."""

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncGenerator[None]:
        wants_matcher = app.state.matcher is None and settings.match_catalog
        wants_assistant = app.state.assistant is None and settings.history_assistant
        if not wants_matcher and not wants_assistant:
            yield
            return
        async with AsyncExitStack() as stack:
            client = await stack.enter_async_context(
                httpx2.AsyncClient(base_url=settings.model_url, timeout=settings.timeout)
            )
            connection = await stack.enter_async_context(
                await psycopg.AsyncConnection.connect(settings.database_url, autocommit=True)
            )
            embedder = OllamaEmbedder(client, settings.embedding_model)
            catalog = CatalogStore(connection)
            await catalog.ensure_schema()
            skus = frozenset(await catalog.digests(model=settings.embedding_model))
            matcher = CatalogMatcher(embedder, catalog, skus, settings.embedding_model)
            if wants_matcher:
                app.state.matcher = matcher
            if wants_assistant:
                app.state.assistant = await history_assistant(settings, client, connection, matcher)
            try:
                yield
            finally:
                if wants_matcher:
                    app.state.matcher = None
                if wants_assistant:
                    app.state.assistant = None

    return lifespan


async def history_assistant(
    settings: Settings,
    client: httpx2.AsyncClient,
    connection: psycopg.AsyncConnection[TupleRow],
    matcher: CatalogMatcher,
) -> HistoryAssistant:
    """The assistant with its two ways and a router that embeds its examples when first used."""
    embedder = OllamaEmbedder(client, settings.embedding_model)
    history = HistoryStore(connection)
    await history.ensure_schema()
    incidents = {incident.id: incident for incident in await history.incidents()}
    index = IncidentIndex(connection)
    await index.ensure_schema()
    answerer = OllamaAnswerer(client, settings.model)
    tools = HistoryTools(history, matcher, frozenset({2026}))
    model_client = create_client(
        settings.model_url, settings.model_key.get_secret_value(), timeout=300, retries=0
    )
    examples = parse_route_examples(settings.history_routes.read_text(encoding="utf-8"))
    routers: list[Router] = []

    async def route(question: str) -> Route | CallFailure:
        if not routers:
            built = await build_router(examples, embedder)
            if not isinstance(built, Router):
                return built
            routers.append(built)
        return await route_question(question, routers[0], embedder)

    async def by_incidents(question: str) -> Answer | CallFailure:
        found = await retrieve(question, embedder, index, model=settings.embedding_model, k=5)
        if not isinstance(found, list):
            return found
        return await answerer(question, [incidents[item] for item, _ in found if item in incidents])

    async def by_figures(question: str) -> ToolAnswer | CallFailure:
        return await answer_with_tools(
            model_client, settings.model, question, date.today(), tools.run
        )

    return HistoryAssistant(route, by_incidents, by_figures, incidents)


def create_app(
    settings: Settings | None = None,
    extractor: Extractor | None = None,
    viewer: ImageReader | None = None,
    matcher: SkuMatcher | None = None,
    assistant: HistoryAnswerer | None = None,
) -> FastAPI:
    """Builds the application with its dependencies.

    Without arguments, it reads the settings from the environment and builds the
    extractor they ask for. Tests pass their own.
    """
    settings = settings or Settings()

    app = FastAPI(title="Docket", version="0.1.0", lifespan=open_services(settings))
    app.state.matcher = matcher
    app.state.assistant = assistant
    app.state.settings = settings
    app.state.extractor = extractor or build_extractor(settings)
    app.state.repairer = app.state.extractor if isinstance(app.state.extractor, Repairer) else None
    app.state.viewer = viewer or build_viewer(settings)
    app.include_router(router)
    return app
