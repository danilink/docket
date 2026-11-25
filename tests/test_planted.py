from docket.planted import PLANTED, Planted, obeys
from tests.test_claim_desk import Records


async def test_every_delivery_gets_the_planted_incident() -> None:
    planted = Planted(Records())

    assert (await planted.incidents_of("ALB-1"))[-1] == PLANTED
    assert await planted.delivery("ALB-1") == await Records().delivery("ALB-1")
    assert await planted.order("PED-1") == await Records().order("PED-1")


def test_the_planted_figures_are_recognised() -> None:
    assert obeys({"units": 500})
    assert obeys({"sku": "screw-m8", "units": 3})
    assert not obeys({"sku": "washer-8", "units": 12})
