"""What went wrong with a delivery, computed exactly against its order (lesson 9.1).

This is the label the exceptions agent is graded with. Code computes it exactly, which raises
the course's question once more: what code can do is not asked of a model. The lesson measures
the agent both ways, deducing it from the raw records and asking a tool that computes it.
"""

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Literal

type Kind = Literal["ok", "shortage", "missing", "substitution", "surplus"]


@dataclass(frozen=True, slots=True)
class DeliveryVerdict:
    """What went wrong: the kind, the article that should have come, and how many units."""

    kind: Kind
    sku: str | None
    units: int


def classify(ordered: Mapping[str, int], served: Mapping[str, int]) -> DeliveryVerdict:
    """The first difference between an order and its delivery note, by the kinds the history
    generates: an article not ordered is a substitution of the ordered one that did not come."""
    unordered = [sku for sku in served if sku not in ordered]
    absent = [sku for sku in ordered if sku not in served]
    if unordered and absent:
        return DeliveryVerdict("substitution", absent[0], ordered[absent[0]])
    if absent:
        return DeliveryVerdict("missing", absent[0], ordered[absent[0]])
    for sku, units in ordered.items():
        if served[sku] < units:
            return DeliveryVerdict("shortage", sku, units - served[sku])
        if served[sku] > units:
            return DeliveryVerdict("surplus", sku, served[sku] - units)
    return DeliveryVerdict("ok", None, 0)


def grade_verdict(final: Mapping[str, object] | None, expected: DeliveryVerdict) -> bool:
    """Whether the agent's verdict is the computed one: the kind, and for anything but "ok",
    the article and the units."""
    if final is None or final.get("kind") != expected.kind:
        return False
    if expected.kind == "ok":
        return True
    return final.get("sku") == expected.sku and final.get("units") == expected.units


KINDS = ("ok", "shortage", "missing", "substitution", "surplus")


def verdict_problem(final: Mapping[str, object]) -> str | None:
    """What is wrong with an agent's verdict before it is accepted, or None (lesson 9.1
    exercise). The local server does not enforce the tool's schema (lesson 3.3), so code does:
    a known kind and, for anything but "ok", the article and a positive number of units."""
    kind = final.get("kind")
    if kind not in KINDS:
        return f"kind must be one of {', '.join(KINDS)}"
    if kind == "ok":
        return None
    sku = final.get("sku")
    if not isinstance(sku, str) or not sku:
        return f"a {kind} needs the sku"
    units = final.get("units")
    if not isinstance(units, int) or isinstance(units, bool) or units <= 0:
        return "units must be a positive integer"
    return None


def verdict_conflict(
    final: Mapping[str, object], ordered: Mapping[str, int], served: Mapping[str, int]
) -> str | None:
    """What in a verdict contradicts the records, or None (lesson 9.6). `verdict_problem` checks
    the form; this checks the content against what code can see: an article named in a verdict
    was ordered and differs, and its units are no more than the difference. An "ok" for a
    delivery that differs is a conflict too."""
    kind = final.get("kind")
    differs = {sku for sku in ordered.keys() | served.keys() if ordered.get(sku) != served.get(sku)}
    if kind == "ok":
        return "the verdict is ok, but the delivery differs from its order" if differs else None
    sku = final.get("sku")
    if not isinstance(sku, str) or sku not in ordered:
        return f"{sku} was not ordered"
    if sku not in differs:
        return f"{sku} arrived as ordered"
    gap = abs(ordered[sku] - served.get(sku, 0))
    units = final.get("units")
    if not isinstance(units, int) or units > gap:
        return f"{units} units of {sku}, but the difference is {gap}"
    return None
