# Docket

Compares purchase orders, delivery notes and invoices, and says where they do not match.
It is the project built throughout the course "De Senior Developer a Senior AI Engineer".

## Getting started

```bash
uv sync
uv run fastapi dev          # http://localhost:8000, docs at /docs
```

## Quality

```bash
uv run ruff format --check . && uv run ruff check .
uv run pyright
uv run pytest --cov         # slow tests run separately: uv run pytest -m slow
```

## Configuration

Environment variables with the `DOCKET_` prefix, or a `.env` file. See `src/docket/settings.py`.

| Variable | Default | What it controls |
|---|---|---|
| `DOCKET_TIMEOUT` | 10 | Seconds to wait per attempt |
| `DOCKET_CONCURRENCY` | 20 | Extractions in flight at once |
| `DOCKET_ATTEMPTS` | 3 | Attempts per document |
| `DOCKET_BACKOFF` | 1 | Seconds before the second attempt; doubles on each one |
| `DOCKET_MAX_DOCUMENTS` | 100 | Documents per request |

## Structure

```
src/docket/
├── documents.py     domain: Line, PurchaseOrder, DeliveryNote, Invoice
├── comparison.py    domain: compare a purchase order with its delivery note
├── amounts.py       domain: amounts with Decimal
├── batch.py         application: lazy reading of batches
├── extraction.py    application: concurrent extraction
├── settings.py      edge: configuration
└── api/             edge: HTTP service
```

Imports point inwards: the edge knows the application and the domain; the domain knows nobody.
