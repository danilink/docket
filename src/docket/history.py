"""A year of purchase orders, delivery notes and incidents to ask about (lesson 8.1).

Docket's history has two kinds of data, because questions come in two kinds. Orders and
delivery notes are structured: how many washers a supplier served this year is a sum, and SQL
computes it. Incidents are text written by people in the warehouse: "did this happen with the
nuts before?" means finding text by what it says. The history is generated from a seed, so the
answer to every question is known, and frozen in the repository like the golden dataset.
"""

import random
from collections import Counter
from collections.abc import Mapping, Sequence
from datetime import date, timedelta

from pydantic import BaseModel

from docket.documents import Sku

SUPPLIERS = (
    ("SUP-1", "Tornillería Norte"),
    ("SUP-2", "Ferretería Levante"),
    ("SUP-3", "Suministros Atlántico"),
    ("SUP-4", "Fijaciones del Sur"),
)

OTHER_INCIDENTS = (
    "El palé llegó con el embalaje roto; la mercancía estaba bien.",
    "Llegó con dos días de retraso sobre la fecha acordada.",
    "El transportista no traía el albarán impreso; lo enviaron después por correo.",
    "Las cajas venían sin etiquetar y hubo que contarlas a mano.",
)


class Supplier(BaseModel, frozen=True, extra="forbid"):
    id: str
    name: str


class HistoryLine(BaseModel, frozen=True, extra="forbid"):
    sku: Sku
    quantity: int


class HistoryOrder(BaseModel, frozen=True, extra="forbid"):
    id: str
    supplier: str
    day: date
    lines: tuple[HistoryLine, ...]


class HistoryDelivery(BaseModel, frozen=True, extra="forbid"):
    id: str
    order: str
    day: date
    lines: tuple[HistoryLine, ...]


class Incident(BaseModel, frozen=True, extra="forbid"):
    """Something a person wrote down about a delivery."""

    id: str
    day: date
    supplier: str
    order: str
    delivery: str
    text: str


class History(BaseModel, frozen=True, extra="forbid"):
    suppliers: tuple[Supplier, ...]
    orders: tuple[HistoryOrder, ...]
    deliveries: tuple[HistoryDelivery, ...]
    incidents: tuple[Incident, ...]


def _name(sku: Sku, descriptions: Mapping[Sku, str]) -> str:
    """How a person in the warehouse would name an article: the start of its description, as
    part of a sentence ("tuerca hexagonal M6")."""
    description = descriptions.get(sku)
    if description is None:
        return sku
    name = description.split(",")[0]
    return name[0].lower() + name[1:]


def _serve(
    lines: Sequence[HistoryLine],
    skus: Sequence[Sku],
    descriptions: Mapping[Sku, str],
    rng: random.Random,
) -> tuple[tuple[HistoryLine, ...], str | None]:
    """What a supplier serves for an order, and what a person wrote if it was not the order."""
    served = list(lines)
    roll = rng.random()
    line = rng.choice(served)
    name = _name(line.sku, descriptions)
    if roll < 0.12:
        short = max(1, line.quantity * rng.randint(10, 50) // 100)
        served[served.index(line)] = HistoryLine(sku=line.sku, quantity=line.quantity - short)
        return tuple(served), (
            f"Faltaron {short} unidades de {name} ({line.sku}): llegaron "
            f"{line.quantity - short} de {line.quantity}."
        )
    if roll < 0.17 and len(served) > 1:
        served.remove(line)
        return tuple(served), f"No llegó ninguna unidad de {name} ({line.sku}); venía en el pedido."
    others = [sku for sku in skus if sku not in {each.sku for each in served}]
    if roll < 0.21 and others:
        other = rng.choice(others)
        served[served.index(line)] = HistoryLine(sku=other, quantity=line.quantity)
        return tuple(served), (
            f"En lugar de {name} ({line.sku}) mandaron {_name(other, descriptions)} ({other}), "
            f"{line.quantity} unidades."
        )
    if roll < 0.25:
        extra = rng.choice((5, 10, 20))
        served[served.index(line)] = HistoryLine(sku=line.sku, quantity=line.quantity + extra)
        return tuple(served), f"Sirvieron {extra} unidades de más de {name} ({line.sku})."
    return tuple(served), None


def generate_history(
    seed: int,
    year: int,
    skus: Sequence[str],
    descriptions: Mapping[Sku, str] | None = None,
) -> History:
    """A year of orders, the delivery notes that answered them and the incidents they left.
    All the chance comes from the seed: the same seed, the same history."""
    rng = random.Random(seed)
    catalog = [Sku(sku) for sku in skus]
    names = descriptions or {}
    orders: list[HistoryOrder] = []
    deliveries: list[HistoryDelivery] = []
    incidents: list[Incident] = []
    day = date(year, 1, 1)
    while day.year == year:
        if day.weekday() < 5 and rng.random() < 0.5:
            supplier = rng.choice(SUPPLIERS)[0]
            chosen = rng.sample(catalog, rng.randint(1, min(4, len(catalog))))
            lines = tuple(HistoryLine(sku=sku, quantity=rng.randint(1, 20) * 10) for sku in chosen)
            order = HistoryOrder(
                id=f"PED-{year}-{len(orders) + 1:04d}", supplier=supplier, day=day, lines=lines
            )
            orders.append(order)
            arrival = day + timedelta(days=rng.randint(2, 7))
            if arrival.year == year:
                served, note = _serve(lines, catalog, names, rng)
                delivery = HistoryDelivery(
                    id=f"ALB-{year}-{len(deliveries) + 1:04d}",
                    order=order.id,
                    day=arrival,
                    lines=served,
                )
                deliveries.append(delivery)
                if note is None and rng.random() < 0.05:
                    note = rng.choice(OTHER_INCIDENTS)
                if note is not None:
                    incidents.append(
                        Incident(
                            id=f"INC-{year}-{len(incidents) + 1:03d}",
                            day=arrival,
                            supplier=supplier,
                            order=order.id,
                            delivery=delivery.id,
                            text=note,
                        )
                    )
        day += timedelta(days=1)
    suppliers = tuple(Supplier(id=id_, name=name) for id_, name in SUPPLIERS)
    return History(
        suppliers=suppliers,
        orders=tuple(orders),
        deliveries=tuple(deliveries),
        incidents=tuple(incidents),
    )


def problems(history: History) -> tuple[str, ...]:
    """What is inconsistent in a history: repeated ids, references to nothing, a delivery before
    its order, lines without units. Empty if nothing is."""
    found: list[str] = []
    ids = [order.id for order in history.orders] + [note.id for note in history.deliveries]
    ids += [incident.id for incident in history.incidents]
    found.extend(f"repeated id: {id_}" for id_, count in Counter(ids).items() if count > 1)
    suppliers = {supplier.id for supplier in history.suppliers}
    orders = {order.id: order for order in history.orders}
    deliveries = {note.id for note in history.deliveries}
    found.extend(
        f"{order.id}: unknown supplier {order.supplier}"
        for order in history.orders
        if order.supplier not in suppliers
    )
    for note in history.deliveries:
        order = orders.get(note.order)
        if order is None:
            found.append(f"{note.id}: unknown order {note.order}")
        elif note.day < order.day:
            found.append(f"{note.id}: delivered before its order")
    lines = [line for order in history.orders for line in order.lines]
    lines += [line for note in history.deliveries for line in note.lines]
    found.extend(f"a line of {line.sku} with no units" for line in lines if line.quantity <= 0)
    found.extend(
        f"{incident.id}: unknown delivery {incident.delivery}"
        for incident in history.incidents
        if incident.delivery not in deliveries
    )
    return tuple(found)
