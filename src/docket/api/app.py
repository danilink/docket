"""The application factory."""

import asyncio
import time
from collections.abc import AsyncGenerator, Awaitable, Callable
from contextlib import AbstractAsyncContextManager, AsyncExitStack, asynccontextmanager
from dataclasses import replace
from datetime import UTC, date, datetime

import httpx2
import psycopg
from anthropic import AsyncAnthropic
from fastapi import FastAPI, Request, Response
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.trace import SpanKind, Tracer
from psycopg.rows import TupleRow

from docket.api.routes import router
from docket.assistant import HistoryAnswerer, HistoryAssistant
from docket.catalog_store import CatalogStore
from docket.check_log import CheckLog, JsonLinesLog, ShadowRunner, Watch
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
from docket.ollama import (
    OllamaAnswerer,
    OllamaEmbedder,
    OllamaStructuredExtractor,
    model_digests,
)
from docket.pending import PendingQueue
from docket.rag import Answer
from docket.readiness import (
    Check,
    ConfigurationError,
    canary,
    keep_checking,
    production_problems,
)
from docket.reliability import Breaker, GuardedExtractor
from docket.retrieval import retrieve
from docket.routing import Route, Router, build_router, parse_route_examples, route_question
from docket.settings import Settings
from docket.tools import HistoryTools
from docket.tracing import captures_content, traced_client, tracer_provider
from docket.versions import ExtractorVersion, extractor_version, with_weights


def model_client(
    settings: Settings, http_client: httpx2.AsyncClient | None = None
) -> AsyncAnthropic:
    """The client of the Messages API, without SDK retries: the extraction already retries on its
    own, with its own timeout and backoff. `http_client` is the traced one when tracing is on."""
    return create_client(
        settings.model_url,
        settings.model_key.get_secret_value(),
        timeout=settings.timeout,
        retries=0,
        http_client=http_client,
    )


def build_extractor(settings: Settings, http_client: httpx2.AsyncClient | None = None) -> Extractor:
    """The extractor the settings ask for. The `native` one talks to Ollama's own API, not to
    the Messages API, and is not traced."""
    match settings.extractor:
        case "simulated":
            return SimulatedExtractor(settings.simulated_latency)
        case "native":
            client = httpx2.AsyncClient(base_url=settings.model_url, timeout=settings.timeout)
            return OllamaStructuredExtractor(client, settings.model)
        case "finetuned":
            return FinetunedExtractor(model_client(settings, http_client), settings.model)
        case "tool":
            client = model_client(settings, http_client)
            return LlmToolExtractor(client, settings.model, think=settings.think)
        case "llm":
            client = model_client(settings, http_client)
            return LlmExtractor(client, settings.model, think=settings.think)


def build_viewer(settings: Settings, http_client: httpx2.AsyncClient | None = None) -> ImageReader:
    """The vision model that reads scanned PDFs and photos (lesson 4.6): the same service as the
    text model, a model that sees."""
    client = model_client(settings, http_client)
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
    tracer: Tracer | None = None,
    check_log: CheckLog | None = None,
    shadow: ShadowRunner | None = None,
    pending: PendingQueue | None = None,
) -> FastAPI:
    """Builds the application with its dependencies.

    Without arguments, it reads the settings from the environment and builds the
    extractor they ask for. Tests pass their own. With `DOCKET_OTLP_ENDPOINT`, or a `tracer`
    from a test, every request is a trace and every call to the model a span in it (lesson
    11.1).
    """
    settings = settings or Settings()
    if settings.profile == "production":
        problems = production_problems(settings)
        if problems:
            raise ConfigurationError("not fit for production: " + "; ".join(problems))
    provider = None
    if tracer is None and settings.otlp_endpoint is not None:
        provider = tracer_provider(settings.otlp_endpoint)
        tracer = provider.get_tracer("docket")
    http_client = (
        None
        if tracer is None
        else traced_client(
            tracer,
            settings.model_provider,
            timeout=settings.timeout,
            content=captures_content(settings.capture_content),
        )
    )

    lifespan = with_tracing(
        with_weights_known(with_canary(open_services(settings), settings), settings), provider
    )
    app = FastAPI(title="Docket", version="0.1.0", lifespan=lifespan)
    app.state.matcher = matcher
    app.state.assistant = assistant
    app.state.settings = settings
    built = extractor or build_extractor(settings, http_client)
    app.state.repairer = built if isinstance(built, Repairer) else None
    app.state.extractor = built
    if extractor is None and settings.breaker_failures > 0:
        breaker = Breaker(settings.breaker_failures, settings.breaker_cooldown, time.monotonic)
        app.state.extractor = GuardedExtractor(built, breaker)
    if pending is None and settings.pending_queue is not None:
        pending = PendingQueue(settings.pending_queue)
    app.state.pending = pending
    app.state.canary = Check("canary", False, "not run yet: it runs when the app starts")
    app.state.viewer = viewer or build_viewer(settings, http_client)
    if check_log is None and settings.check_log is not None:
        check_log = JsonLinesLog(settings.check_log)
    app.state.watch = Watch(
        check_log,
        time.monotonic,
        lambda: datetime.now(UTC),
        text_version=extractor_version(settings.extractor, settings.model),
        vision_version=extractor_version("tool", settings.vision_model),
    )
    app.state.shadow = shadow or build_shadow(settings, app.state.watch.text_version, http_client)
    if tracer is not None:
        app.middleware("http")(server_spans(tracer))
    app.include_router(router)
    return app


def build_shadow(
    settings: Settings, live: ExtractorVersion, http_client: httpx2.AsyncClient | None = None
) -> ShadowRunner | None:
    """The candidate the settings ask for, reading in the shadow of the live extractor; None
    without both a model and a log (lesson 11.3)."""
    if settings.shadow_model is None or settings.shadow_log is None:
        return None
    candidate = settings.model_copy(
        update={"extractor": settings.shadow_extractor, "model": settings.shadow_model}
    )
    return ShadowRunner(
        build_extractor(candidate, http_client),
        extractor_version(settings.shadow_extractor, settings.shadow_model),
        live,
        JsonLinesLog(settings.shadow_log),
        time.monotonic,
        lambda: datetime.now(UTC),
        timeout=settings.timeout,
        attempts=settings.attempts,
    )


def with_weights_known(
    lifespan: Callable[[FastAPI], AbstractAsyncContextManager[None]], settings: Settings
) -> Callable[[FastAPI], AbstractAsyncContextManager[None]]:
    """The lifespan, after asking Ollama which weights each model name points to, so that every
    record's version says which weights decided (lesson 11.3 exercise). Another provider does
    not say, and its versions keep the name only."""

    @asynccontextmanager
    async def known(app: FastAPI) -> AsyncGenerator[None]:
        if settings.model_provider == "ollama":
            async with httpx2.AsyncClient(base_url=settings.model_url, timeout=5) as client:
                digests = await model_digests(client)
            watch: Watch = app.state.watch
            app.state.watch = replace(
                watch,
                text_version=with_weights(watch.text_version, digests),
                vision_version=with_weights(watch.vision_version, digests),
            )
            shadow: ShadowRunner | None = app.state.shadow
            if shadow is not None:
                app.state.shadow = replace(
                    shadow,
                    version=with_weights(shadow.version, digests),
                    live_version=app.state.watch.text_version,
                )
        async with lifespan(app):
            yield

    return known


def with_canary(
    lifespan: Callable[[FastAPI], AbstractAsyncContextManager[None]], settings: Settings
) -> Callable[[FastAPI], AbstractAsyncContextManager[None]]:
    """The lifespan, after reading the canary note with the live extractor: `/ready` says what
    it got (lesson 11.6). It runs before the app takes any note, and again every
    `canary_every` seconds while the app runs (lesson 11.6 exercise)."""

    @asynccontextmanager
    async def checked(app: FastAPI) -> AsyncGenerator[None]:
        async def read_canary() -> Check:
            return await canary(
                app.state.extractor, timeout=settings.timeout, attempts=settings.attempts
            )

        def store(check: Check) -> None:
            app.state.canary = check

        store(await read_canary())
        async with asyncio.TaskGroup() as group:
            again = (
                None
                if settings.canary_every is None
                else group.create_task(keep_checking(read_canary, store, settings.canary_every))
            )
            try:
                async with lifespan(app):
                    yield
            finally:
                if again is not None:
                    again.cancel()

    return checked


def with_tracing(
    lifespan: Callable[[FastAPI], AbstractAsyncContextManager[None]],
    provider: TracerProvider | None,
) -> Callable[[FastAPI], AbstractAsyncContextManager[None]]:
    """The lifespan, and on the way out, the spans still waiting sent to the collector."""

    @asynccontextmanager
    async def traced(app: FastAPI) -> AsyncGenerator[None]:
        try:
            async with lifespan(app):
                yield
        finally:
            if provider is not None:
                provider.shutdown()

    return traced


def server_spans(
    tracer: Tracer,
) -> Callable[[Request, Callable[[Request], Awaitable[Response]]], Awaitable[Response]]:
    """A middleware that makes each request a SERVER span: the root of its trace, so the calls
    to the model made while answering it hang from it."""

    async def middleware(
        request: Request, call_next: Callable[[Request], Awaitable[Response]]
    ) -> Response:
        name = f"{request.method} {request.url.path}"
        with tracer.start_as_current_span(
            name,
            kind=SpanKind.SERVER,
            attributes={"http.request.method": request.method, "url.path": request.url.path},
        ) as span:
            response = await call_next(request)
            span.set_attribute("http.response.status_code", response.status_code)
            return response

    return middleware
