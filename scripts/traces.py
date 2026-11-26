"""The last traces of Docket in Jaeger, as trees in the terminal (lesson 11.1).

Jaeger's web UI shows the same on http://127.0.0.1:16686; this reads its query API (v3, which
answers in OTLP's JSON) for the terminal and for the course's recordings.

    uv run python scripts/traces.py [--last 3] [--minutes 30]
"""

import argparse
from collections import defaultdict
from datetime import UTC, datetime, timedelta

import httpx2
from pydantic import BaseModel, Field

JAEGER = "http://127.0.0.1:16686"


class OtlpValue(BaseModel, frozen=True, extra="ignore"):
    """An attribute value in OTLP's JSON: one of these is set. Integers come as strings."""

    string: str | None = Field(default=None, alias="stringValue")
    integer: int | None = Field(default=None, alias="intValue")
    flag: bool | None = Field(default=None, alias="boolValue")
    array: "OtlpArray | None" = Field(default=None, alias="arrayValue")

    def plain(self) -> object:
        if self.array is not None:
            return [item.plain() for item in self.array.values]
        for value in (self.string, self.integer, self.flag):
            if value is not None:
                return value
        return None


class OtlpArray(BaseModel, frozen=True, extra="ignore"):
    values: tuple[OtlpValue, ...] = ()


class OtlpAttribute(BaseModel, frozen=True, extra="ignore"):
    key: str
    value: OtlpValue


class Span(BaseModel, frozen=True, extra="ignore"):
    trace: str = Field(alias="traceId")
    id: str = Field(alias="spanId")
    parent: str = Field(default="", alias="parentSpanId")
    name: str
    start: int = Field(alias="startTimeUnixNano")
    end: int = Field(alias="endTimeUnixNano")
    raw_attributes: tuple[OtlpAttribute, ...] = Field(default=(), alias="attributes")

    @property
    def seconds(self) -> float:
        return (self.end - self.start) / 1e9

    @property
    def attributes(self) -> dict[str, object]:
        return {item.key: item.value.plain() for item in self.raw_attributes}


class Scope(BaseModel, frozen=True, extra="ignore"):
    spans: tuple[Span, ...] = ()


class Resource(BaseModel, frozen=True, extra="ignore"):
    scopes: tuple[Scope, ...] = Field(default=(), alias="scopeSpans")


class Found(BaseModel, frozen=True, extra="ignore"):
    resources: tuple[Resource, ...] = Field(default=(), alias="resourceSpans")


class QueryReply(BaseModel, frozen=True, extra="ignore"):
    """What Jaeger's v3 query API answers: OTLP's JSON, spans grouped by resource and scope."""

    result: Found

    def spans(self) -> list[Span]:
        found: list[Span] = []
        for resource in self.result.resources:
            for scope in resource.scopes:
                found.extend(scope.spans)
        return found


def describe(span: Span) -> str:
    """One line per span: what it was, how long it took, and what the conventions recorded."""
    found = span.attributes
    parts = [f"{span.name}  {span.seconds:.1f} s"]
    if "http.response.status_code" in found:
        parts.append(str(found["http.response.status_code"]))
    if "gen_ai.usage.input_tokens" in found:
        cached = found.get("gen_ai.usage.cache_read.input_tokens")
        tokens = f"{found['gen_ai.usage.input_tokens']} in"
        if cached is not None:
            tokens += f" ({cached} cached)"
        parts.append(f"{tokens}, {found.get('gen_ai.usage.output_tokens')} out")
    if "gen_ai.response.finish_reasons" in found:
        parts.append(f"stop: {found['gen_ai.response.finish_reasons']}")
    if "error.type" in found:
        parts.append(f"ERROR {found['error.type']}")
    return "  ".join(parts)


def show(spans: list[Span], last: int) -> None:
    by_trace: dict[str, list[Span]] = defaultdict(list)
    for span in spans:
        by_trace[span.trace].append(span)
    traces = sorted(by_trace.values(), key=lambda group: min(span.start for span in group))
    for group in traces[-last:]:
        children: dict[str, list[Span]] = defaultdict(list)
        for span in group:
            children[span.parent].append(span)
        ids = {span.id for span in group}
        pending = [
            (0, root)
            for root in sorted(group, key=lambda span: -span.start)
            if root.parent not in ids
        ]
        while pending:
            depth, span = pending.pop()
            print("  " * depth + describe(span))
            for child in sorted(children[span.id], key=lambda item: -item.start):
                pending.append((depth + 1, child))
        print()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--last", type=int, default=3, help="how many traces")
    parser.add_argument("--minutes", type=int, default=30, help="how far back")
    args = parser.parse_args()
    now = datetime.now(UTC)
    reply = httpx2.get(
        f"{JAEGER}/api/v3/traces",
        params={
            "query.service_name": "docket",
            "query.start_time_min": (now - timedelta(minutes=args.minutes)).isoformat(),
            "query.start_time_max": now.isoformat(),
            "query.num_traces": 20,
        },
        timeout=10,
    )
    reply.raise_for_status()
    show(QueryReply.model_validate_json(reply.content).spans(), args.last)


if __name__ == "__main__":
    main()
