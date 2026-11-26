"""One span per call to the model, with OpenTelemetry's GenAI conventions (lesson 11.1).

The span goes in at the HTTP edge, like the meter of lesson 6.1, so that no call escapes it: a
repair, a second reading, a doubt. It wraps the client's transport rather than hooking its
events, because a transport also sees the calls that never get a reply, like a timeout, and
records them as errors.

The attributes follow the GenAI semantic conventions (status: Development, so names may still
change): the span is `chat {model}`, of kind CLIENT, with the provider, the model asked and the
one that answered, the reason it stopped and the tokens. What the conventions leave out by
default is left out here too: no prompt, no document, no reply. A delivery note carries
supplier names and quantities, and a trace is kept and shown to more people than the data.

The tokens follow the conventions, not the Messages API: `gen_ai.usage.input_tokens` includes
the tokens read from the cache, which the Messages API counts apart.
"""

import json
from collections.abc import Mapping

import httpx2
from opentelemetry.exporter.otlp.proto.http.trace_exporter import OTLPSpanExporter
from opentelemetry.sdk.resources import Resource
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import BatchSpanProcessor
from opentelemetry.trace import SpanKind, Status, StatusCode, Tracer
from opentelemetry.util.types import AttributeValue

from docket.metering import usage_in

Attributes = Mapping[str, AttributeValue]


def request_body(request: httpx2.Request) -> object:
    """The JSON body of a request, or None if it has none."""
    try:
        return json.loads(request.content)
    except (json.JSONDecodeError, UnicodeDecodeError):
        return None


def span_name(body: object) -> str:
    """`chat {model}`, the name the conventions give an inference span."""
    match body:
        case {"model": str(model)}:
            return f"chat {model}"
        case _:
            return "chat"


def request_attributes(body: object, provider: str, url: httpx2.URL) -> dict[str, AttributeValue]:
    """What a request says about the call, before it is made."""
    attributes: dict[str, AttributeValue] = {
        "gen_ai.operation.name": "chat",
        "gen_ai.provider.name": provider,
        "server.address": url.host,
    }
    if url.port is not None:
        attributes["server.port"] = url.port
    match body:
        case {"model": str(model)}:
            attributes["gen_ai.request.model"] = model
        case _:
            pass
    match body:
        case {"max_tokens": int(max_tokens)}:
            attributes["gen_ai.request.max_tokens"] = max_tokens
        case _:
            pass
    match body:
        case {"stream": True}:
            attributes["gen_ai.request.stream"] = True
        case _:
            pass
    return attributes


def response_attributes(body: object) -> dict[str, AttributeValue]:
    """What a Messages API reply says about the call: who answered, why it stopped, the tokens."""
    attributes: dict[str, AttributeValue] = {}
    match body:
        case {"model": str(model)}:
            attributes["gen_ai.response.model"] = model
        case _:
            pass
    match body:
        case {"id": str(reply_id)}:
            attributes["gen_ai.response.id"] = reply_id
        case _:
            pass
    match body:
        case {"stop_reason": str(reason)}:
            attributes["gen_ai.response.finish_reasons"] = (reason,)
        case _:
            pass
    usage = usage_in(body)
    if usage is not None:
        attributes["gen_ai.usage.input_tokens"] = usage.input + usage.cached
        attributes["gen_ai.usage.output_tokens"] = usage.output
        if usage.cached:
            attributes["gen_ai.usage.cache_read.input_tokens"] = usage.cached
    return attributes


def is_stream(response: httpx2.Response) -> bool:
    return response.headers.get("content-type", "").startswith("text/event-stream")


class TracingTransport(httpx2.AsyncBaseTransport):
    """A transport that wraps every request to the model in a span. A streamed reply is not
    read here, so its span has no tokens: reading it would stop the stream."""

    def __init__(self, inner: httpx2.AsyncBaseTransport, tracer: Tracer, provider: str) -> None:
        self._inner = inner
        self._tracer = tracer
        self._provider = provider

    async def handle_async_request(self, request: httpx2.Request) -> httpx2.Response:
        body = request_body(request)
        with self._tracer.start_as_current_span(
            span_name(body),
            kind=SpanKind.CLIENT,
            attributes=request_attributes(body, self._provider, request.url),
            record_exception=False,
        ) as span:
            try:
                response = await self._inner.handle_async_request(request)
            except BaseException as error:
                span.set_attribute("error.type", type(error).__qualname__)
                span.set_status(Status(StatusCode.ERROR))
                raise
            if response.status_code >= 400:
                span.set_attribute("error.type", str(response.status_code))
                span.set_status(Status(StatusCode.ERROR))
            if is_stream(response):
                return response
            content = await response.aread()
            try:
                reply: object = json.loads(content)
            except (json.JSONDecodeError, UnicodeDecodeError):
                reply = None
            span.set_attributes(response_attributes(reply))
            return httpx2.Response(
                response.status_code,
                headers=response.headers,
                content=content,
                request=request,
                extensions=response.extensions,
            )

    async def aclose(self) -> None:
        await self._inner.aclose()


def traced_client(tracer: Tracer, provider: str, *, timeout: float) -> httpx2.AsyncClient:
    """An HTTP client whose calls are traced; give it to the SDK with `create_client`."""
    return httpx2.AsyncClient(
        timeout=timeout,
        transport=TracingTransport(httpx2.AsyncHTTPTransport(), tracer, provider),
    )


def tracer_provider(endpoint: str, service: str = "docket") -> TracerProvider:
    """A provider that sends spans to an OTLP collector over HTTP, like Jaeger's on port 4318.
    Spans leave in batches, off the request's path; `shutdown` sends what is left."""
    provider = TracerProvider(resource=Resource.create({"service.name": service}))
    exporter = OTLPSpanExporter(endpoint=f"{endpoint.rstrip('/')}/v1/traces")
    provider.add_span_processor(BatchSpanProcessor(exporter))
    return provider
