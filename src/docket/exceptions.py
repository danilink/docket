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
