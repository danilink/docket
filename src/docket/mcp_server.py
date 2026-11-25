"""Docket as an MCP server, for other agents (lesson 9.4).

In lesson 9.3 Docket was the client. Here it is the server: what Docket knows (the history, the
figures computed in SQL, the comparison of a delivery with its order) is offered to any MCP
client, such as Claude Code or another team's agent.

What is offered is decided here, tool by tool. The tools that read say so in their annotations.
One writes, `propose_claim` (lesson 9.4 exercise): it leaves a proposal in the queue of lesson
9.2, after the same checks, for a person to approve. Nothing that sends or approves is offered,
and nothing that calls a model:
a client that wants an answer brings its own. Each tool runs through the same runners as
Docket's own agent, so the arguments are validated the same way, and an error is a result the
calling model can read, not a crash.
"""

from collections.abc import AsyncGenerator, Callable, Mapping
from contextlib import AbstractAsyncContextManager, AsyncExitStack, asynccontextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import httpx2
import psycopg
from mcp.server.mcpserver import Context, MCPServer
from mcp.server.mcpserver.exceptions import ToolError
from mcp.types import ToolAnnotations

from docket.catalog_store import CatalogStore
from docket.claim_queue import ClaimQueue
from docket.history_store import HistoryStore
from docket.llm import ToolResult, ToolRunner
from docket.matching import CatalogMatcher
from docket.ollama import OllamaEmbedder
from docket.settings import Settings
from docket.tools import ClaimDesk, DeliveryTools, HistoryTools

INSTRUCTIONS = """Docket guarda los pedidos de compra, los albaranes y las incidencias de un almacén
en 2026. Todas las herramientas solo leen, salvo propose_claim, que deja una reclamación al
proveedor propuesta: una persona la revisa y la aprueba antes de que salga nada. Ninguna envía
nada. Las cifras las calcula la base de datos; cópialas tal como llegan. Un SKU se puede pedir
por su descripción: se resuelve contra el catálogo."""

READ_ONLY = ToolAnnotations(read_only_hint=True, open_world_hint=False)

PROPOSES = ToolAnnotations(
    read_only_hint=False, destructive_hint=False, idempotent_hint=True, open_world_hint=False
)
"""Writes, but only adds a proposal; the same proposal twice is one (lesson 9.4 exercise)."""


@dataclass(frozen=True, slots=True)
class DocketTools:
    """What the server's tools run on: the runners of lessons 8.4 and 9.1."""

    delivery: ToolRunner
    history: ToolRunner
    claims: ToolRunner


type Opener = Callable[[], AbstractAsyncContextManager[DocketTools]]


async def _answer(runner: ToolRunner, name: str, arguments: Mapping[str, object]) -> str:
    result = await runner(name, arguments)
    if result.is_error:
        raise ToolError(result.content)
    return result.content


def build_server(open_tools: Opener) -> MCPServer[DocketTools]:
    """The server, with its tools opened when it starts and closed when it stops."""

    @asynccontextmanager
    async def lifespan(_: MCPServer[DocketTools]) -> AsyncGenerator[DocketTools]:
        async with open_tools() as tools:
            yield tools

    server = MCPServer("docket", instructions=INSTRUCTIONS, lifespan=lifespan, log_level="WARNING")

    def tools_of(ctx: Context[DocketTools, Any]) -> DocketTools:
        return ctx.request_context.lifespan_context

    @server.tool(
        description="Un albarán: su pedido, su proveedor, su día y las unidades servidas.",
        annotations=READ_ONLY,
        structured_output=False,
    )
    async def get_delivery(delivery_id: str, ctx: Context[DocketTools, Any]) -> str:  # pyright: ignore[reportUnusedFunction] -- registered by the decorator
        return await _answer(tools_of(ctx).delivery, "get_delivery", {"delivery_id": delivery_id})

    @server.tool(
        description="Un pedido de compra: su día y las unidades pedidas.",
        annotations=READ_ONLY,
        structured_output=False,
    )
    async def get_order(order_id: str, ctx: Context[DocketTools, Any]) -> str:  # pyright: ignore[reportUnusedFunction] -- registered by the decorator
        return await _answer(tools_of(ctx).delivery, "get_order", {"order_id": order_id})

    @server.tool(
        description=(
            "Las líneas en las que un albarán no coincide con su pedido, calculadas: para cada "
            "artículo, las unidades pedidas y las servidas."
        ),
        annotations=READ_ONLY,
        structured_output=False,
    )
    async def compare_delivery(delivery_id: str, ctx: Context[DocketTools, Any]) -> str:  # pyright: ignore[reportUnusedFunction] -- registered by the decorator
        return await _answer(
            tools_of(ctx).delivery, "compare_delivery", {"delivery_id": delivery_id}
        )

    @server.tool(
        description="Lo que escribió el personal del almacén sobre un albarán.",
        annotations=READ_ONLY,
        structured_output=False,
    )
    async def incidents_of(delivery_id: str, ctx: Context[DocketTools, Any]) -> str:  # pyright: ignore[reportUnusedFunction] -- registered by the decorator
        return await _answer(tools_of(ctx).delivery, "incidents_of", {"delivery_id": delivery_id})

    @server.tool(
        description="Las unidades servidas de un artículo en un año, por proveedor, y su total.",
        annotations=READ_ONLY,
        structured_output=False,
    )
    async def served_units(sku: str, year: int, ctx: Context[DocketTools, Any]) -> str:  # pyright: ignore[reportUnusedFunction] -- registered by the decorator
        return await _answer(tools_of(ctx).history, "served_units", {"sku": sku, "year": year})

    @server.tool(
        description="Cuántas sustituciones hizo cada proveedor en un año, y su total.",
        annotations=READ_ONLY,
        structured_output=False,
    )
    async def substitutions(year: int, ctx: Context[DocketTools, Any]) -> str:  # pyright: ignore[reportUnusedFunction] -- registered by the decorator
        return await _answer(tools_of(ctx).history, "substitutions", {"year": year})

    @server.tool(
        description=(
            "Propone reclamar al proveedor las unidades de un artículo pedido que no llegaron. "
            "No envía nada: deja la propuesta para que una persona la apruebe."
        ),
        annotations=PROPOSES,
        structured_output=False,
    )
    async def propose_claim(  # pyright: ignore[reportUnusedFunction] -- registered by the decorator
        delivery_id: str, sku: str, units: int, ctx: Context[DocketTools, Any]
    ) -> str:
        arguments = {"delivery_id": delivery_id, "sku": sku, "units": units}
        return await _answer(tools_of(ctx).claims, "propose_claim", arguments)

    return server


def queued(desk: ClaimDesk, queue: ClaimQueue) -> ToolRunner:
    """`propose_claim` for other agents: the checks of `ClaimDesk`, then the queue of lesson 9.2,
    where a person approves it (lesson 9.4 exercise)."""

    async def run(name: str, arguments: Mapping[str, object]) -> ToolResult:
        result = await desk.run(name, arguments)
        for proposal in desk.proposals:
            queue.add(proposal)
        return result

    return run


def open_docket(settings: Settings, claims: Path) -> Opener:
    """Opens what the tools need, from the settings: Postgres, and Ollama's embeddings to resolve
    SKUs written as descriptions. No text model: the client brings its own."""

    @asynccontextmanager
    async def opened() -> AsyncGenerator[DocketTools]:
        async with AsyncExitStack() as stack:
            client = await stack.enter_async_context(
                httpx2.AsyncClient(base_url=settings.model_url, timeout=settings.timeout)
            )
            connection = await stack.enter_async_context(
                await psycopg.AsyncConnection.connect(settings.database_url, autocommit=True)
            )
            catalog = CatalogStore(connection)
            skus = frozenset(await catalog.digests(model=settings.embedding_model))
            embedder = OllamaEmbedder(client, settings.embedding_model)
            matcher = CatalogMatcher(embedder, catalog, skus, settings.embedding_model)
            store = HistoryStore(connection)
            yield DocketTools(
                delivery=DeliveryTools(store).run,
                history=HistoryTools(store, matcher, frozenset({2026})).run,
                claims=queued(ClaimDesk(store), ClaimQueue(claims)),
            )

    return opened
