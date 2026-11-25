"""The tools the model can ask for figures with, run by code (lesson 8.4).

The model never writes SQL. It picks a tool from a closed list and passes arguments, and code
validates every argument before anything runs: the shape with Pydantic, the SKU against the
catalog through the matcher of chapter 7, the year against the history. A failed check is a
result marked as an error, which tells the model what to correct, like a repair (lesson 3.4).
The totals are summed here, so the model only has to copy them.
"""

import json
from collections.abc import Awaitable, Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Protocol, cast

from pydantic import BaseModel, TypeAdapter, ValidationError

from docket.actions import Claim, ClaimInput, Proposal, claim_problem, propose
from docket.documents import Sku
from docket.exceptions import classify
from docket.llm import Rejected, ToolResult, Unavailable
from docket.matching import Matched, SkuMatcher, Unsure
from docket.rag import figures


class HistorySource(Protocol):
    """Where the history's figures come from: with Postgres, `HistoryStore`."""

    async def served_units(self, sku: str, year: int) -> dict[str, int]: ...

    async def substitutions(self, year: int) -> dict[str, int]: ...


class ServedUnitsInput(BaseModel, frozen=True, extra="forbid"):
    sku: str
    year: int


class SubstitutionsInput(BaseModel, frozen=True, extra="forbid"):
    year: int


@dataclass(frozen=True, slots=True)
class HistoryTools:
    source: HistorySource
    matcher: SkuMatcher
    years: frozenset[int]

    async def run(self, name: str, arguments: Mapping[str, object]) -> ToolResult:
        """Runs a tool the model asked for, or says why not."""
        match name:
            case "served_units":
                return await self._served_units(arguments)
            case "substitutions":
                return await self._substitutions(arguments)
            case _:
                return ToolResult(f"there is no tool {name}", is_error=True)

    async def _resolve(self, sku: str) -> str | ToolResult:
        if self.matcher.knows(Sku(sku)):
            return sku
        decision = await self.matcher.match(sku)
        match decision:
            case Matched(sku=matched):
                return matched
            case Unsure(candidates=candidates):
                names = ", ".join(candidate for candidate, _ in candidates)
                return ToolResult(f"unknown SKU {sku}; candidates: {names}", is_error=True)
            case Unavailable(reason=reason) | Rejected(reason=reason):
                return ToolResult(f"unknown SKU {sku}; matcher failed: {reason}", is_error=True)

    def _check_year(self, year: int) -> ToolResult | None:
        if year in self.years:
            return None
        years = ", ".join(str(known) for known in sorted(self.years))
        return ToolResult(f"the history only has the years {years}", is_error=True)

    async def _substitutions(self, arguments: Mapping[str, object]) -> ToolResult:
        try:
            given = SubstitutionsInput.model_validate(arguments)
        except ValidationError as error:
            return ToolResult(f"invalid arguments: {error.errors()[0]['msg']}", is_error=True)
        wrong_year = self._check_year(given.year)
        if wrong_year is not None:
            return wrong_year
        counts = await self.source.substitutions(given.year)
        content = {
            "year": given.year,
            "deliveries_by_supplier": counts,
            "total": sum(counts.values()),
        }
        return ToolResult(json.dumps(content, ensure_ascii=False), is_error=False)

    async def _served_units(self, arguments: Mapping[str, object]) -> ToolResult:
        try:
            given = ServedUnitsInput.model_validate(arguments)
        except ValidationError as error:
            return ToolResult(f"invalid arguments: {error.errors()[0]['msg']}", is_error=True)
        wrong_year = self._check_year(given.year)
        if wrong_year is not None:
            return wrong_year
        sku = await self._resolve(given.sku)
        if isinstance(sku, ToolResult):
            return sku
        units = await self.source.served_units(sku, given.year)
        content: dict[str, object] = {"sku": sku, "year": given.year}
        if sku != given.sku:
            content["resolved_from"] = given.sku
        content["units_by_supplier"] = units
        content["total"] = sum(units.values())
        return ToolResult(json.dumps(content, ensure_ascii=False), is_error=False)


def figure_problems(answer: str, results: Sequence[str], question: str) -> tuple[str, ...]:
    """Every figure of the answer that is neither in what the tools returned nor in the
    question, like the figures of lesson 8.3 and the amounts of lesson 5.4."""
    known = set(figures(" ".join([*results, question])))
    return tuple(
        f"figure {figure} is not in the tool results"
        for figure in dict.fromkeys(figures(answer))
        if figure not in known
    )


class FigureQuestion(BaseModel, frozen=True, extra="forbid"):
    """A question whose answer is a figure of the history, computed without SQL."""

    text: str
    expected: int


def parse_figure_questions(text: str) -> tuple[FigureQuestion, ...]:
    adapter = TypeAdapter(FigureQuestion)
    return tuple(adapter.validate_json(line) for line in text.splitlines() if line.strip())


class DeliverySource(Protocol):
    """Where the delivery agent looks: with Postgres, `HistoryStore`."""

    async def delivery(self, delivery_id: str) -> dict[str, object] | None: ...

    async def order(self, order_id: str) -> dict[str, object] | None: ...

    async def incidents_of(self, delivery_id: str) -> list[str]: ...


class DeliveryInput(BaseModel, frozen=True, extra="forbid"):
    delivery_id: str


class OrderInput(BaseModel, frozen=True, extra="forbid"):
    order_id: str


@dataclass(frozen=True, slots=True)
class DeliveryTools:
    """The tools the delivery agent looks with (lesson 9.1), validated like the history's."""

    source: DeliverySource

    async def run(self, name: str, arguments: Mapping[str, object]) -> ToolResult:
        try:
            match name:
                case "get_delivery":
                    delivery_id = DeliveryInput.model_validate(arguments).delivery_id
                    found = await self.source.delivery(delivery_id)
                    return _found(found, f"there is no delivery note {delivery_id}")
                case "get_order":
                    order_id = OrderInput.model_validate(arguments).order_id
                    found = await self.source.order(order_id)
                    return _found(found, f"there is no order {order_id}")
                case "compare_delivery":
                    delivery_id = DeliveryInput.model_validate(arguments).delivery_id
                    return await self._compare(delivery_id)
                case "incidents_of":
                    delivery_id = DeliveryInput.model_validate(arguments).delivery_id
                    texts = await self.source.incidents_of(delivery_id)
                    return ToolResult(json.dumps(texts, ensure_ascii=False), is_error=False)
                case _:
                    return ToolResult(f"there is no tool {name}", is_error=True)
        except ValidationError as error:
            return ToolResult(f"invalid arguments: {error.errors()[0]['msg']}", is_error=True)

    async def _compare(self, delivery_id: str) -> ToolResult:
        """The lines where the delivery differs from its order, computed by code: what code can
        do is not asked of the model (lesson 9.1)."""
        delivery = await self.source.delivery(delivery_id)
        if delivery is None:
            return ToolResult(f"there is no delivery note {delivery_id}", is_error=True)
        order_id = str(delivery["order"])
        order = await self.source.order(order_id)
        if order is None:
            return ToolResult(f"there is no order {order_id}", is_error=True)
        ordered = _units(order["lines"])
        served = _units(delivery["lines"])
        differences = {
            sku: {"ordered": ordered.get(sku, 0), "served": served.get(sku, 0)}
            for sku in sorted(ordered.keys() | served.keys())
            if ordered.get(sku, 0) != served.get(sku, 0)
        }
        return ToolResult(
            json.dumps({"order": order_id, "differences": differences}, ensure_ascii=False),
            is_error=False,
        )


type OnTheWay = Callable[[str], Awaitable[Mapping[str, int] | None]]
"""The units of a delivery the supplier has already sent on their way, by SKU; None if they could
not be checked (lesson 9.3). With the suppliers' portal, `mcp_tools.on_the_way`."""


class ClaimDesk:
    """The delivery agent's tools plus `propose_claim` (lesson 9.2).

    A proposal is checked against the difference computed by code and kept for a person to
    approve. A refused one goes back to the agent as an error, like a failed repair. Nothing here
    sends: sending is `actions.send`, and the agent cannot reach it.
    """

    def __init__(self, source: DeliverySource, on_the_way: OnTheWay | None = None) -> None:
        self._source = source
        self._on_the_way = on_the_way
        self._tools = DeliveryTools(source)
        self._proposals: list[Proposal] = []
        self._refusals: list[str] = []

    @property
    def proposals(self) -> tuple[Proposal, ...]:
        return tuple(self._proposals)

    @property
    def refusals(self) -> tuple[str, ...]:
        return tuple(self._refusals)

    async def run(self, name: str, arguments: Mapping[str, object]) -> ToolResult:
        if name != "propose_claim":
            return await self._tools.run(name, arguments)
        try:
            proposed = ClaimInput.model_validate(arguments)
        except ValidationError as error:
            return self._refuse(f"invalid arguments: {error.errors()[0]['msg']}")
        delivery = await self._source.delivery(proposed.delivery_id)
        if delivery is None:
            return self._refuse(f"there is no delivery note {proposed.delivery_id}")
        order = await self._source.order(str(delivery["order"]))
        if order is None:
            return self._refuse(f"there is no order {delivery['order']}")
        verdict = classify(_units(order["lines"]), _units(delivery["lines"]))
        coming: Mapping[str, int] | None = None
        if self._on_the_way is not None:
            coming = await self._on_the_way(proposed.delivery_id)
            if coming is None:
                return self._refuse("the suppliers' portal could not be checked: claim later")
        problem = claim_problem(proposed, verdict, coming)
        if problem is not None:
            return self._refuse(problem)
        proposal = propose(
            Claim(
                delivery=proposed.delivery_id,
                order=str(delivery["order"]),
                supplier=str(delivery["supplier"]),
                sku=Sku(proposed.sku),
                units=proposed.units,
            )
        )
        if proposal not in self._proposals:
            self._proposals.append(proposal)
        return ToolResult(
            f"claim {proposal.id} proposed; a person will review it before it is sent",
            is_error=False,
        )

    async def lines(self, delivery_id: str) -> tuple[dict[str, int], dict[str, int]] | None:
        """The units ordered and served for a delivery, by SKU; None if it is not in the records
        (lesson 9.6)."""
        delivery = await self._source.delivery(delivery_id)
        if delivery is None:
            return None
        order = await self._source.order(str(delivery["order"]))
        if order is None:
            return None
        return _units(order["lines"]), _units(delivery["lines"])

    def _refuse(self, problem: str) -> ToolResult:
        self._refusals.append(problem)
        return ToolResult(problem, is_error=True)


def _units(lines: object) -> dict[str, int]:
    return {str(sku): int(units) for sku, units in cast("dict[object, int]", lines).items()}


def _found(found: Mapping[str, object] | None, missing: str) -> ToolResult:
    if found is None:
        return ToolResult(missing, is_error=True)
    return ToolResult(json.dumps(found, ensure_ascii=False), is_error=False)
