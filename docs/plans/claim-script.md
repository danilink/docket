# Un script que escribe la reclamación de una factura

> **Estado:** hecho en la lección 2.4 (tag `cap-2.4-fin`). Se conserva como registro de las decisiones; no se actualiza.

Docket ya calcula el abono de una factura frente a su albarán (`credit_note`, lección 2.3), pero
solo por la API. Este plan añade un script para usarlo desde la terminal con dos ficheros JSON.

## Decisiones

1. El texto de la reclamación lo escribe una función del dominio, con tests: es lo que se envía al
   proveedor, y su formato es una regla de negocio.
2. Los importes se escriben con dos decimales y el símbolo del euro detrás: `0.50 €`.
3. El script no tiene tests (como el resto de `scripts/`): se comprueba a mano contra la salida
   escrita en este plan.

## Pieza 1 — Dominio: el texto de la reclamación

En `src/docket/comparison.py`:

```python
def describe_credit_note(note: CreditNote) -> str: ...
```

Una línea por artículo no entregado, en el orden de la nota, y una línea final con el total:

```text
washer-8: 2 units not delivered, 0.50 €
Total to claim: 0.50 €
```

Sin nada que reclamar, una sola línea: `Nothing to claim.`

**Cómo se comprueba:** tests en `tests/test_comparison.py` para el ejemplo de la lección 2.3, para
una nota con dos líneas (el total suma las dos) y para una nota vacía.

## Pieza 2 — Edge: el script

`scripts/claim.py`, con la línea `Usage:` en su docstring como el resto de scripts:

```bash
uv run python scripts/claim.py invoice.json delivery_note.json
```

Lee los dos ficheros con `read_document` (de `batch.py`); si alguno no valida, escribe sus errores
y termina con código 1. Si los dos validan, escribe `describe_credit_note(credit_note(...))`.

**Cómo se comprueba:** a mano, con la factura `FAC-2291` y el albarán `ALB-7731` de la lección 2.3
en dos ficheros temporales. La salida debe ser exactamente:

```text
washer-8: 2 units not delivered, 0.50 €
Total to claim: 0.50 €
```

Y con un albarán inválido (una cantidad negativa), el error de validación y código de salida 1.
