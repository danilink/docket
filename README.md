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
uv run pytest -m llm        # tests that call a real model (Ollama running)
```

## Configuration

Environment variables with the `DOCKET_` prefix, or a `.env` file. See `src/docket/settings.py`.

| Variable | Default | What it controls |
|---|---|---|
| `DOCKET_MODEL_URL` | `http://localhost:11434` | URL of the service that serves the model (Ollama by default) |
| `DOCKET_MODEL` | `lfm3:1.7b-q4_K_M` | Model name |
| `DOCKET_MODEL_KEY` | `ollama` | Access key (Ollama does not check it) |
| `DOCKET_THINK` | `false` | Whether the model thinks before answering |
| `DOCKET_TIMEOUT` | 10 | Seconds to wait per attempt |
| `DOCKET_CONCURRENCY` | 1 | Extractions in flight at once: what the model's server takes at once (1 for the local Ollama) |
| `DOCKET_ATTEMPTS` | 3 | Attempts per document |
| `DOCKET_BACKOFF` | 1 | Seconds before the second attempt; doubles on each one |
| `DOCKET_MAX_DOCUMENTS` | 100 | Documents per request |
| `DOCKET_MAX_CALLS` | 3 | Model calls per document, retries and repairs included |
| `DOCKET_EMBEDDING_MODEL` | `granite-embedding:278m` | Model that turns texts into vectors |
| `DOCKET_DATABASE_URL` | `postgresql://docket:docket@localhost:5434/docket` | Postgres with pgvector, for the catalog's vectors |
| `DOCKET_MATCH_CATALOG` | `false` | Resolve the SKUs of each reading against the catalog (needs the Postgres up and `scripts/index_catalog.py` run) |

## Structure

```
src/docket/
├── documents.py     domain: Line, PurchaseOrder, DeliveryNote, Invoice
├── comparison.py    domain: compare an order, and an invoice, with the delivery note
├── amounts.py       domain: amounts with Decimal
├── cost.py          domain: what a model call costs
├── batch.py         application: lazy reading of batches
├── extraction.py    application: concurrent extraction
├── llm.py           application: access to the language model
├── settings.py      edge: configuration
└── api/             edge: HTTP service
```

Imports point inwards: the edge knows the application and the domain; the domain knows nobody.

## License

MIT: see [LICENSE](LICENSE).
