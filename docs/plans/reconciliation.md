# Conciliar pedido, albarán y factura

Docket compara el pedido con el albarán (`compare`) y la factura con el albarán (`credit_note`), pero
por separado. Este plan junta las dos comparaciones en una sola respuesta: lo que Docket promete
desde el principio.

## Decisiones

1. Se reutilizan `compare`, `fully_matches`, `credit_note` y `fully_delivered`; no se reescribe
   ninguna comparación.
2. Una conciliación está limpia (`clean`) cuando el albarán cuadra entero con el pedido y todo lo
   facturado llegó.
3. No se comprueba que los tres documentos vayan juntos (como en las comparaciones que ya existen).

## Pieza 1 — Dominio: `reconcile`

En `src/docket/comparison.py`:

```python
@dataclass(frozen=True, slots=True)
class Reconciliation:
    delivery: tuple[Result, ...]   # compare(order, delivery_note)
    credit: CreditNote             # credit_note(invoice, delivery_note)
    clean: bool

def reconcile(
    order: PurchaseOrder, delivery_note: DeliveryNote, invoice: Invoice
) -> Reconciliation: ...
```

**Cómo se comprueba:** tests en `tests/test_comparison.py` con las fixtures `order` e `invoice`: el
albarán de la lección 2.3 (48 arandelas de 50) da `clean is False`, un `Shortage(WASHER, 2)` y un
abono de 0,50 €; un albarán idéntico al pedido da `clean is True` y un abono vacío.

## Pieza 2 — Edge: `POST /reconciliations`

Recibe `{"order": …, "delivery_note": …, "invoice": …}` y devuelve:

```json
{"clean": false,
 "delivery": [{"sku": "screw-m6", "result": "match", "units": 0},
              {"sku": "washer-8", "result": "shortage", "units": 2}],
 "credit": {"lines": [{"sku": "washer-8", "units": 2, "amount": "0.50"}], "total": "0.50"}}
```

Reutiliza `MatchedLine`, `to_matched_line`, `NotDeliveredLine` y el tipo `Cents` que ya existen.

**Cómo se comprueba:** tests en `tests/test_api.py` con el ejemplo anterior (la respuesta exacta), un
caso limpio y un 422 cuando falta uno de los tres documentos.

## Pieza 3 — Edge: `scripts/reconcile.py`

```bash
uv run python scripts/reconcile.py order.json delivery_note.json invoice.json
```

Escribe una línea por artículo con `describe`, una línea en blanco y la reclamación con
`describe_credit_note`. Termina con código 0 si la conciliación está limpia y con 1 si no lo está o
si algún fichero no valida (como `scripts/claim.py`).

**Cómo se comprueba:** a mano, con el pedido, el albarán y la factura de la lección 2.3. La salida
debe ser exactamente:

```text
screw-m6: matches
washer-8: 2 short

washer-8: 2 units not delivered, 0.50 €
Total to claim: 0.50 €
```

y el código de salida, 1.
