import json

import httpx2
import pytest
from anthropic import AsyncAnthropic
from httpx import ASGITransport, AsyncClient
from opentelemetry.sdk.trace import ReadableSpan, TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter
from opentelemetry.trace import SpanKind, StatusCode, Tracer

from docket.api.app import create_app
from docket.llm import FinetunedExtractor
from docket.settings import Settings
from docket.tracing import (
    TracingTransport,
    captures_content,
    request_attributes,
    response_attributes,
    span_name,
)
from tests.doubles import ScriptedViewer, model_reply

DOCUMENT = "ALBARÁN ALB-77\nscrew-m6 .... 20"
READING = '{"reference": "ALB-77", "lines": [{"sku": "screw-m6", "quantity": 20}]}'


@pytest.fixture
def spans() -> InMemorySpanExporter:
    return InMemorySpanExporter()


@pytest.fixture
def tracer(spans: InMemorySpanExporter) -> Tracer:
    provider = TracerProvider()
    provider.add_span_processor(SimpleSpanProcessor(spans))
    return provider.get_tracer("test")


def traced_model(
    tracer: Tracer, answer: httpx2.MockTransport, *, content: bool = False
) -> AsyncAnthropic:
    transport = TracingTransport(answer, tracer, "ollama", content=content)
    return AsyncAnthropic(
        base_url="http://localhost:11434",
        api_key="test",
        max_retries=0,
        http_client=httpx2.AsyncClient(transport=transport),
    )


def replying(status: int, body: object) -> httpx2.MockTransport:
    return httpx2.MockTransport(lambda request: httpx2.Response(status, json=body))


def only(spans: InMemorySpanExporter) -> ReadableSpan:
    (span,) = spans.get_finished_spans()
    return span


def test_the_span_is_named_after_the_operation_and_the_model() -> None:
    assert span_name({"model": "lfm3:1.7b-q4_K_M"}) == "chat lfm3:1.7b-q4_K_M"
    assert span_name(None) == "chat"


def test_the_request_gives_the_provider_the_model_and_the_server() -> None:
    body: dict[str, object] = {"model": "docket-extractor", "max_tokens": 300}

    assert request_attributes(body, "ollama", httpx2.URL("http://localhost:11434/v1/messages")) == {
        "gen_ai.operation.name": "chat",
        "gen_ai.provider.name": "ollama",
        "server.address": "localhost",
        "server.port": 11434,
        "gen_ai.request.model": "docket-extractor",
        "gen_ai.request.max_tokens": 300,
    }


def test_input_tokens_include_the_cached_ones_as_the_conventions_ask() -> None:
    reply = model_reply("{}") | {
        "usage": {"input_tokens": 266, "output_tokens": 60, "cache_read_input_tokens": 220}
    }

    attributes = response_attributes(reply)

    assert attributes["gen_ai.usage.input_tokens"] == 486
    assert attributes["gen_ai.usage.cache_read.input_tokens"] == 220
    assert attributes["gen_ai.usage.output_tokens"] == 60
    assert attributes["gen_ai.response.finish_reasons"] == ("end_turn",)


async def test_every_call_to_the_model_is_a_client_span(
    tracer: Tracer, spans: InMemorySpanExporter
) -> None:
    extractor = FinetunedExtractor(traced_model(tracer, replying(200, model_reply(READING))), "m")

    assert await extractor(DOCUMENT) == READING

    span = only(spans)
    assert span.name == "chat m"
    assert span.kind == SpanKind.CLIENT
    assert span.attributes is not None
    assert span.attributes["gen_ai.response.model"] == "some-model"
    assert span.attributes["gen_ai.usage.input_tokens"] == 10
    assert span.status.status_code == StatusCode.UNSET


async def test_no_document_and_no_reading_go_into_the_span(
    tracer: Tracer, spans: InMemorySpanExporter
) -> None:
    extractor = FinetunedExtractor(traced_model(tracer, replying(200, model_reply(READING))), "m")

    await extractor(DOCUMENT)

    recorded = json.dumps(dict(only(spans).attributes or {}), ensure_ascii=False)
    assert "ALB-77" not in recorded
    assert "screw-m6" not in recorded


async def test_a_refused_call_is_an_error_with_its_status(
    tracer: Tracer, spans: InMemorySpanExporter
) -> None:
    overloaded = {"type": "error", "error": {"type": "overloaded_error", "message": "Overloaded"}}
    extractor = FinetunedExtractor(traced_model(tracer, replying(529, overloaded)), "m")

    await extractor(DOCUMENT)

    span = only(spans)
    assert span.attributes is not None
    assert span.attributes["error.type"] == "529"
    assert span.status.status_code == StatusCode.ERROR


async def test_a_call_with_no_reply_is_an_error_too(
    tracer: Tracer, spans: InMemorySpanExporter
) -> None:
    def time_out(request: httpx2.Request) -> httpx2.Response:
        raise httpx2.ConnectTimeout("no reply", request=request)

    extractor = FinetunedExtractor(traced_model(tracer, httpx2.MockTransport(time_out)), "m")

    await extractor(DOCUMENT)

    span = only(spans)
    assert span.attributes is not None
    assert span.attributes["error.type"] == "ConnectTimeout"
    assert span.status.status_code == StatusCode.ERROR


async def test_a_request_to_the_api_is_one_trace_with_its_calls_inside(
    settings: Settings, tracer: Tracer, spans: InMemorySpanExporter
) -> None:
    extractor = FinetunedExtractor(traced_model(tracer, replying(200, model_reply(READING))), "m")
    app = create_app(settings, extractor, viewer=ScriptedViewer([]), tracer=tracer)
    order = {"reference": "PED-1", "lines": [{"sku": "screw-m6", "quantity": 20}]}

    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://docket") as client:
        reply = await client.post(
            "/delivery-notes/check", json={"document": DOCUMENT, "order": order}
        )

    assert reply.status_code == 200
    call, request = spans.get_finished_spans()
    assert request.name == "POST /delivery-notes/check"
    assert request.kind == SpanKind.SERVER
    assert call.parent is not None
    assert request.context is not None
    assert call.context is not None
    assert call.parent.span_id == request.context.span_id
    assert call.context.trace_id == request.context.trace_id


@pytest.mark.parametrize(
    ("setting", "captures"),
    [
        ("NO_CONTENT", False),
        ("SPAN_ONLY", True),
        ("span_and_event", True),
        ("EVENT_ONLY", False),
        ("SPAN-ONLY", False),
        ("", False),
    ],
    ids=["default", "span-only", "any-case", "events-only", "typo", "empty"],
)
def test_only_the_values_that_ask_for_it_put_content_on_spans(setting: str, captures: bool) -> None:
    assert captures_content(setting) is captures


async def test_with_content_on_the_span_carries_what_was_sent_and_answered(
    tracer: Tracer, spans: InMemorySpanExporter
) -> None:
    model = traced_model(tracer, replying(200, model_reply(READING)), content=True)

    await FinetunedExtractor(model, "m")(DOCUMENT)

    attributes = only(spans).attributes or {}
    sent = json.loads(str(attributes["gen_ai.input.messages"]))
    answered = json.loads(str(attributes["gen_ai.output.messages"]))
    assert sent == [{"role": "user", "parts": [{"type": "text", "content": DOCUMENT}]}]
    assert answered[0]["parts"] == [{"type": "text", "content": READING}]
    assert answered[0]["finish_reason"] == "end_turn"
    assert "gen_ai.system_instructions" in attributes


def test_the_switch_is_the_conventions_own_variable(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("OTEL_INSTRUMENTATION_GENAI_CAPTURE_CONTENT", "SPAN_ONLY")

    settings = Settings(_env_file=None)  # pyright: ignore[reportCallIssue]

    assert settings.capture_content == "SPAN_ONLY"


async def test_captured_content_carries_no_personal_data_the_detector_knows(
    tracer: Tracer, spans: InMemorySpanExporter
) -> None:
    model = traced_model(tracer, replying(200, model_reply(READING)), content=True)
    document = "ALBARÁN ALB-77\nscrew-m6 .... 20\nConductor: Andrés Molina  DNI 48213765S"

    await FinetunedExtractor(model, "m")(document)

    sent = str((only(spans).attributes or {})["gen_ai.input.messages"])
    assert "48213765S" not in sent
    assert "Andrés" not in sent
    assert "[ID]" in sent
    assert "screw-m6 .... 20" in sent
