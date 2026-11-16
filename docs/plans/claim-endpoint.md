# La reclamación, por la API

> **Estado:** hecho en la lección 2.5 (tag `cap-2.5-fin`). Se conserva como registro de las decisiones; no se actualiza.

`scripts/claim.py` escribe la reclamación de una factura desde la terminal (lección 2.4). Este plan
la expone también por HTTP, para que otro sistema pueda pedirla.

## Decisiones

1. El texto lo sigue escribiendo `describe_credit_note`: el endpoint no redacta nada.
2. La respuesta es JSON, con el texto en un campo, no texto plano: así se puede ampliar sin romper
   a quien la use.

## Pieza 1 — Edge: `POST /invoices/claim`

Recibe lo mismo que `POST /invoices/credit-note` (`CreditNoteRequest`) y devuelve
`{"invoice_reference": "FAC-2291", "text": "..."}`, con el texto de `describe_credit_note`.

**Cómo se comprueba:** tests en `tests/test_api.py` con la factura y el albarán de la lección 2.3
(el texto debe ser exactamente `washer-8: 2 units not delivered, 0.50 €\nTotal to claim: 0.50 €`),
con nada que reclamar (`Nothing to claim.`) y con una factura que no cuadra (422).
