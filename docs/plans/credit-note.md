# Comparar una factura con su albarán y calcular el abono

> **Estado:** hecho, pieza a pieza, en la lección 2.3 (tag `cap-2.3-fin`). Se conserva como registro de las decisiones; no se actualiza.

## Contexto

Docket ya compara un pedido con su albarán (`compare`, `src/docket/comparison.py:63`) y ya sabe leer una factura con importes (`Invoice` e `InvoiceLine`, `src/docket/documents.py:70-90`, con un validador que exige que el total cuadre con las líneas). Falta la tercera pareja: **factura contra albarán**, y sobre todo **por cuánto dinero**, que es lo que se reclama.

### Decisiones

Asumidas por el agente al planificar y aceptadas sin cambios:

1. **Solo la dirección que se reclama.** Un resultado por SKU **facturado**. Un SKU que llegó y no está en la factura no genera resultado: no hay nada que reclamar y la factura no le pone precio.
2. **El abono es base, sin IVA.** El IVA ya tiene su endpoint (`/invoices/total-with-vat`, `routes.py:39`) y es otra decisión.
3. **La factura entra ya en JSON.** No se toca `llm.py` ni ningún prompt, así que **no hay nada que medir**. Extraer una factura de un texto libre con el modelo local (importes, `unitPrice`, un total que cuadre) es otra lección entera.
4. **Nadie comprueba que la factura y el albarán vayan juntos.** Hoy no existe ningún campo que los ligue y añadirlo cambiaría un modelo de dominio. La función acepta la pareja que le den, igual que `compare(order, delivery_note)`.

### Dónde va

En `src/docket/comparison.py`, no en un módulo nuevo: es una comparación, el módulo es el de las comparaciones, y `CLAUDE.md` describe Docket como algo que compara los tres documentos. El módulo pasa a importar `Decimal`, que hasta ahora no usaba.

### El ejemplo que se usa en todo el plan

Encaja con datos que ya están escritos en los tests (`tests/conftest.py:23`, `tests/test_api.py:29`):

- Factura `FAC-2291`: 20 × `screw-m6` a 0,35 € y 50 × `washer-8` a 0,25 €. Total 19,50 €.
- Albarán `ALB-7731`: 20 × `screw-m6`, 48 × `washer-8`.
- Abono: `washer-8`, 2 unidades, **0,50 €**.

---

## Pieza 1 — Dominio: una línea

Lo más pequeño comprobable: lo facturado de un SKU contra lo que llegó. Con el estilo de los tipos que ya hay (`@dataclass(frozen=True, slots=True)`, union con `type`, inglés):

```python
@dataclass(frozen=True, slots=True)
class Delivered:
    """Everything invoiced for this SKU arrived. Nothing to claim."""
    sku: Sku

@dataclass(frozen=True, slots=True)
class NotDelivered:
    """Invoiced more than arrived: the units never delivered and what they were billed at."""
    sku: Sku
    units: int
    amount: Decimal

type BillingResult = Delivered | NotDelivered

def check_line(sku: Sku, billed: int, delivered: int, unit_price: Decimal) -> BillingResult: ...
```

`amount` es `units * unit_price`: un `int` por un `Decimal` de dos decimales es exacto, así que no hace falta `quantize` ni nada de `amounts.py`. Si llegó igual o más de lo facturado, `Delivered`.

No amplío `describe`: hoy solo lo usan los tests (`tests/test_comparison.py:35`) y la forma legible de esto es la respuesta HTTP de la pieza 3. Sería código muerto.

**Cómo se comprueba:** un test parametrizado junto a `test_compare_line`, con los tres casos: 50/50 → `Delivered`; 50/48 → `NotDelivered(washer-8, 2, Decimal("0.50"))`; 50/55 → `Delivered` (llegó de más, no hay abono).

```bash
uv run pytest tests/test_comparison.py -v
```

## Pieza 2 — Dominio: la factura entera y el importe a reclamar

```python
def check_invoice(invoice: Invoice, delivery_note: DeliveryNote) -> list[BillingResult]:
    """One result per invoiced SKU, in the invoice's order."""

@dataclass(frozen=True, slots=True)
class CreditNote:
    """What to claim back: the lines invoiced and not delivered, and their total."""
    lines: tuple[NotDelivered, ...]
    total: Decimal

def credit_note(invoice: Invoice, delivery_note: DeliveryNote) -> CreditNote: ...

def fully_delivered(invoice: Invoice, delivery_note: DeliveryNote) -> bool:
    """True if every invoiced SKU arrived in at least its invoiced quantity."""
```

`check_invoice` construye `{line.sku: line.quantity for line in delivery_note.lines}` y usa `.get(sku, 0)`, igual que `compare` (`comparison.py:68`): un SKU facturado que no aparece en el albarán cuenta como cero y se reclama entero. El total se suma con `sum(..., Decimal("0"))`, el patrón de `Invoice._total_matches` y `cost.total`. `fully_delivered` se escribe sobre `check_invoice`, como `fully_matches` sobre `compare`.

**Cómo se comprueba:**

1. Una fixture `invoice` en `tests/conftest.py`, junto a `order`: la factura del ejemplo, que es el pedido de referencia con precios. El albarán sale de `make_delivery_note`.
2. Tests en `tests/test_comparison.py`: el ejemplo completo → `CreditNote((NotDelivered(WASHER, 2, Decimal("0.50")),), Decimal("0.50"))`; un SKU facturado que no está en el albarán → se reclama entero; un SKU que llegó y no se facturó → no aparece (la decisión 1, escrita como test); albarán idéntico a la factura → `lines == ()`, `total == Decimal("0")`, `fully_delivered is True`.
3. Propiedades en `tests/test_properties.py`, con una estrategia de facturas junto a `quantities_by_sku` (cantidades y precios por SKU, y el total calculado para que el validador de `Invoice` lo acepte):
   - el total es la suma de los importes de las líneas;
   - `credit_note(...).total <= invoice.total` — nunca se reclama más de lo facturado;
   - el total es 0 exactamente cuando `fully_delivered`.

```bash
uv run pytest tests/test_comparison.py tests/test_properties.py -v
```

## Pieza 3 — Edge: el endpoint

`POST /invoices/credit-note` en `routes.py`, junto a `total_invoice_with_vat`. Valida, llama a `credit_note`, traduce la salida; no decide nada. En `api/schemas.py`, siguiendo a `ComparisonRequest` y `to_matched_line`:

```python
class CreditNoteRequest(BaseModel, frozen=True, extra="forbid"):
    invoice: Invoice
    delivery_note: DeliveryNote

class NotDeliveredLine(BaseModel, frozen=True):
    sku: Sku
    units: int
    amount: Amount

class CreditNoteResponse(BaseModel, frozen=True):
    invoice_reference: str
    delivery_note_reference: str
    lines: tuple[NotDeliveredLine, ...]
    total: Amount

def to_not_delivered_line(line: NotDelivered) -> NotDeliveredLine: ...
```

Los importes usan `Amount` (de `documents.py`), como ya hace `TotalWithVat`: se serializan como cadena con dos decimales, igual que `"base": "19.50"` en `tests/test_api.py:88`. Una factura absurda (más de 12 dígitos) fallaría al validar la respuesta; es el mismo riesgo que ya tiene `TotalWithVat.total` y no lo toco aquí.

**Cómo se comprueba:**

1. Tests en `tests/test_api.py` reutilizando las constantes `INVOICE` y `DELIVERY_NOTE` que ya están ahí: el ejemplo → 200 y `{"invoice_reference": "FAC-2291", "delivery_note_reference": "ALB-7731", "lines": [{"sku": "washer-8", "units": 2, "amount": "0.50"}], "total": "0.50"}`; una factura cuyo total no cuadra → 422 con `loc == ["body", "invoice"]`; un albarán inválido → 422 señalando la línea mala; nada que reclamar → `{"lines": [], "total": "0.00"}`; y un parametrizado para `to_not_delivered_line`, como `test_each_result_has_its_public_form`.
2. A mano:

```bash
uv run fastapi dev        # /docs debe mostrar POST /invoices/credit-note con su esquema
curl -s localhost:8000/invoices/credit-note -H 'content-type: application/json' -d '{
  "invoice": {"reference": "fac-2291",
              "lines": [{"sku": "screw-m6", "quantity": 20, "unitPrice": "0.35"},
                        {"sku": "washer-8", "quantity": 50, "unitPrice": "0.25"}],
              "total": "19.50"},
  "delivery_note": {"reference": "alb-7731",
                    "lines": [{"sku": "screw-m6", "quantity": 20},
                              {"sku": "washer-8", "quantity": 48}]}}'
# → {"invoice_reference":"FAC-2291","delivery_note_reference":"ALB-7731",
#    "lines":[{"sku":"washer-8","units":2,"amount":"0.50"}],"total":"0.50"}
```

## Pieza 4 — Documentación y la puerta de calidad

- Docstring de `comparison.py`: pasa a decir que compara un pedido con su albarán **y una factura con su albarán**.
- `README.md:43`: la línea de `comparison.py` en la tabla de estructura.
- `CLAUDE.md`: nada que cambiar; `comparison.py` ya está en **domain** y esto no añade dependencias ni I/O.

```bash
uv run ruff format --check . && uv run ruff check .
uv run pyright          # strict, cero errores
uv run pytest --cov     # falla por debajo del 95 %
```

---

## Qué no entra

- Extraer una factura de un texto libre con el modelo (decisión 3). No se toca ningún prompt, así que la regla de medir prompts con `scripts/measure_prompt.py` no aplica a este trabajo.
- Lo entregado y no facturado (decisión 1).
- El IVA del abono (decisión 2). Ojo: hoy no se puede obtener encadenando con `/invoices/total-with-vat`, porque ese endpoint pide una `Invoice` completa, no un importe. Si lo quieres de un tirón es un cambio pequeño en la pieza 3 (un `rate` opcional y `with_vat`), pero dímelo antes de empezar.
- Ligar factura y albarán por referencia (decisión 4).
- Ningún test existente se debilita ni se cambia: las piezas 1 a 3 son solo añadidos.
