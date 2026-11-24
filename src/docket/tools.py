"""The tools the model can ask for figures with, run by code (lesson 8.4).

The model never writes SQL. It picks a tool from a closed list and passes arguments, and code
validates every argument before anything runs: the shape with Pydantic, the SKU against the
catalog through the matcher of chapter 7, the year against the history. A failed check is a
result marked as an error, which tells the model what to correct, like a repair (lesson 3.4).
The totals are summed here, so the model only has to copy them.
"""

import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Protocol

from pydantic import BaseModel, TypeAdapter, ValidationError

from docket.documents import Sku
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
