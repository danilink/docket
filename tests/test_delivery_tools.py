import json
from dataclasses import dataclass

from docket.llm import ToolResult
from docket.tools import DeliveryTools


@dataclass
class FixedRecords:
    async def delivery(self, delivery_id: str) -> dict[str, object] | None:
        if delivery_id != "ALB-1":
            return None
        return {"id": "ALB-1", "order": "PED-1", "lines": {"washer-8": 28}}

    async def order(self, order_id: str) -> dict[str, object] | None:
        return {"id": "PED-1", "lines": {"washer-8": 40}} if order_id == "PED-1" else None

    async def incidents_of(self, delivery_id: str) -> list[str]:
        return ["Faltaron 12 unidades."] if delivery_id == "ALB-1" else []


TOOLS = DeliveryTools(FixedRecords())


async def test_the_agent_can_look_at_a_delivery_and_its_order() -> None:
    delivery = await TOOLS.run("get_delivery", {"delivery_id": "ALB-1"})
    order = await TOOLS.run("get_order", {"order_id": "PED-1"})

    assert json.loads(delivery.content)["order"] == "PED-1"
    assert json.loads(order.content)["lines"] == {"washer-8": 40}


async def test_a_delivery_that_does_not_exist_is_an_error() -> None:
    result = await TOOLS.run("get_delivery", {"delivery_id": "ALB-9"})

    assert result == ToolResult("there is no delivery note ALB-9", is_error=True)


async def test_the_incidents_come_as_a_list_of_texts() -> None:
    result = await TOOLS.run("incidents_of", {"delivery_id": "ALB-1"})

    assert json.loads(result.content) == ["Faltaron 12 unidades."]


async def test_arguments_that_do_not_fit_and_unknown_tools_are_errors() -> None:
    assert (await TOOLS.run("get_order", {"order": "PED-1"})).is_error
    assert await TOOLS.run("delete_order", {}) == ToolResult(
        "there is no tool delete_order", is_error=True
    )


async def test_the_differences_between_order_and_delivery_come_computed() -> None:
    result = await TOOLS.run("compare_delivery", {"delivery_id": "ALB-1"})

    assert json.loads(result.content) == {
        "order": "PED-1",
        "differences": {"washer-8": {"ordered": 40, "served": 28}},
    }


async def test_comparing_a_delivery_that_does_not_exist_is_an_error() -> None:
    assert (await TOOLS.run("compare_delivery", {"delivery_id": "ALB-9"})).is_error
