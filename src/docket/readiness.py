"""Whether an installation of Docket is ready for its first delivery note (lesson 11.6).

Chapter 11 added a piece per lesson, each turned on by its own setting: traces, the check log,
the shadow, the pending queue, the circuit breaker, the retention. An installation that starts
without one of them works, and nobody notices what is missing until it is needed. So there are
two moments to check, both before the first note:

- At start, the production profile refuses to start with a setting that production must have,
  or must not have: it is cheaper to fail at once than to find out in an incident.
- Once started, readiness checks that each piece works, not only that it is configured: the
  model reads a canary note with a known answer, the files can be written, the trace collector
  answers. `/health` says the process is alive; `/ready` says it can do its job.

The canary is the one expected answer production always has (lesson 11.2): a note written for
this, outside the golden dataset, that any model fit for Docket reads right.
"""

import asyncio
from collections.abc import Awaitable, Callable, Sequence
from dataclasses import dataclass
from pathlib import Path

import httpx2

from docket.documents import DeliveryNote, PurchaseOrder
from docket.evaluation import differences
from docket.extraction import Extractor
from docket.intake import Accepted, check_delivery_note
from docket.settings import Settings
from docket.shadow import decision_of
from docket.versions import ExtractorVersion

CANARY_TEXT = """ALBARÁN ALB-1000
Fecha: 01/01/2026
screw-m6 ........ 20
washer-8 ........ 50"""
"""A delivery note written for the canary: no traps, nothing to read twice."""

CANARY_READING = DeliveryNote.model_validate(
    {
        "reference": "ALB-1000",
        "lines": [{"sku": "screw-m6", "quantity": 20}, {"sku": "washer-8", "quantity": 50}],
    }
)

CANARY_ORDER = PurchaseOrder(reference="PED-1000", lines=CANARY_READING.lines)


@dataclass(frozen=True, slots=True)
class Check:
    name: str
    ok: bool
    detail: str
    required: bool = True


def ready(checks: Sequence[Check]) -> bool:
    """Ready when every required check passes; an optional one only informs."""
    return all(check.ok for check in checks if check.required)


def production_problems(settings: Settings) -> tuple[str, ...]:
    """What the production profile does not accept: each piece of chapter 11 on, and the
    content of the traces off."""
    problems: list[str] = []
    if settings.extractor == "simulated":
        problems.append("DOCKET_EXTRACTOR is simulated: production reads with a model")
    if settings.check_log is None:
        problems.append("DOCKET_CHECK_LOG is not set: nothing would watch the decisions (11.2)")
    if settings.pending_queue is None:
        problems.append("DOCKET_PENDING_QUEUE is not set: notes would be lost (11.4)")
    if settings.breaker_failures == 0:
        problems.append("DOCKET_BREAKER_FAILURES is 0: a hung model would block every note (11.4)")
    if settings.otlp_endpoint is None:
        problems.append("DOCKET_OTLP_ENDPOINT is not set: no traces (11.1)")
    if settings.capture_content.strip().lower() != "no_content":
        problems.append("traces capture content: production keeps documents out of them (11.5)")
    if (settings.shadow_model is None) != (settings.shadow_log is None):
        problems.append("a shadow needs both DOCKET_SHADOW_MODEL and DOCKET_SHADOW_LOG (11.3)")
    return tuple(problems)


async def canary(extractor: Extractor, *, timeout: float, attempts: int) -> Check:
    """The canary note through the whole check: accepted, and read exactly."""
    outcome = await check_delivery_note(
        extractor, CANARY_TEXT, CANARY_ORDER, timeout=timeout, attempts=attempts
    )
    if isinstance(outcome, Accepted) and differences(CANARY_READING, outcome.delivery_note) == ():
        return Check("canary", True, "read right and accepted")
    return Check("canary", False, f"{decision_of(outcome)}, not read right")


async def writable(name: str, path: Path | None) -> Check:
    """Whether a file Docket appends to can be written, without writing to it."""
    if path is None:
        return Check(name, True, "off", required=False)

    def can_write() -> bool:
        path.parent.mkdir(parents=True, exist_ok=True)
        probe = path.parent / f".{path.name}.probe"
        probe.write_text("", encoding="utf-8")
        probe.unlink()
        return True

    try:
        await asyncio.to_thread(can_write)
    except OSError as error:
        return Check(name, False, f"cannot write {path}: {error.strerror}")
    return Check(name, True, str(path))


async def collector(client: httpx2.AsyncClient, endpoint: str | None) -> Check:
    """Whether the trace collector answers at all: any HTTP reply will do, an error included."""
    if endpoint is None:
        return Check("traces", True, "off", required=False)
    try:
        await client.get(endpoint, timeout=3)
    except httpx2.TransportError as error:
        return Check("traces", False, f"no collector at {endpoint}: {type(error).__name__}")
    return Check("traces", True, endpoint)


def weights_check(version: ExtractorVersion) -> Check:
    """Whether the version of the live extractor says which weights it reads with (11.3)."""
    match version.weights:
        case "":
            return Check("weights", True, "the provider does not tell", required=False)
        case "unknown":
            return Check("weights", False, f"{version.model} is not served by the model server")
        case digest:
            return Check("weights", True, f"{version.model} {digest}")


class ConfigurationError(Exception):
    """The settings are not fit for the profile they ask for; raised at start, never later."""


async def readiness(
    settings: Settings, canary_check: Check, version: ExtractorVersion
) -> list[Check]:
    """Every check of `/ready`: the canary run at start, the files, the collector, the weights."""
    async with httpx2.AsyncClient() as client:
        traces = await collector(client, settings.otlp_endpoint)
    return [
        canary_check,
        await writable("check log", settings.check_log),
        await writable("pending queue", settings.pending_queue),
        await writable("shadow log", settings.shadow_log),
        traces,
        weights_check(version),
    ]


async def keep_checking(
    run: Callable[[], Awaitable[Check]],
    store: Callable[[Check], None],
    every: float,
    sleep: Callable[[float], Awaitable[None]] = asyncio.sleep,
) -> None:
    """Runs a check every `every` seconds and stores its result, until cancelled (lesson 11.6
    exercise). A model can go wrong hours after the start: a canary read only once would go on
    saying it was fine."""
    while True:
        await sleep(every)
        store(await run())
