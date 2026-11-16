# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## What this is

Docket compares purchase orders, delivery notes and invoices and says where they do not match.
It is the project built lesson by lesson in the course "De Senior Developer a Senior AI Engineer",
so each commit is a teaching step: code is small, explicit and written to be read.

## Commands

```bash
uv sync                                      # install; uv manages the venv, never pip
uv run fastapi dev                           # http://localhost:8000, docs at /docs
uv run ruff format --check . && uv run ruff check .
uv run pyright                               # strict mode; it must pass with zero errors
uv run pytest --cov                          # coverage fails under 95 %
uv run pytest tests/test_llm.py::test_name   # a single test
uv run pytest -m slow                        # tests over a second
uv run pytest -m llm                         # tests that call a real model (Ollama running)
uv run python scripts/first_call.py          # scripts are standalone, run like this
```

`slow` and `llm` are excluded by default (`addopts` in `pyproject.toml`), so plain `pytest` never
touches the network. That filter also applies when a test is picked by node id, so a `slow` or `llm`
test needs its `-m` to run at all. CI runs format, check, pyright and `pytest --cov`. Markers are
strict: a new one has to be declared in `pyproject.toml` first.

## Architecture

Three layers, and imports only point inwards: the edge knows the application and the domain, the
domain knows nobody. Keeping a module in its layer matters more than where a function ends up.

- **domain** — `documents.py` (Pydantic models: `Line`, `PurchaseOrder`, `DeliveryNote`, `Invoice`),
  `comparison.py` (`Match | Shortage | Surplus | NotOrdered`), `amounts.py`, `cost.py`.
  No I/O, no SDK types, no settings.
- **application** — `batch.py` (lazy reading of JSONL batches), `extraction.py` (concurrency, timeout
  and retries), `llm.py` (everything that touches the Anthropic SDK).
- **edge** — `settings.py` and `api/`.

`cost.py` and `llm.py` split on purpose: `llm.py` translates SDK types into domain ones
(`usage_of`, `text_of`, `classify`) so `cost.py` never imports `anthropic`.

### Failures are values, exceptions are bugs

An expected failure comes back as a value, and the caller matches on it:
`ReadError` for a document that does not validate, `Unavailable` (worth retrying) or `Rejected`
(repeating will fail the same way) for a model call. `try_converse` wraps `converse` to turn SDK
errors into those values. Raising is reserved for programming errors — `check_turns` raises because
an ill-shaped conversation is a bug, not a bad day. Keep this split when adding code.

### One layer of retries

`extract_delivery_note` owns the retry loop: `attempts`, exponential `backoff`, `retry-after`
honoured, only `Unavailable` and timeouts retried. So `build_extractor` creates the SDK client with
`retries=0` — two layers of retries multiply each other. `create_client`'s default of 2 is for
scripts and one-off calls that do not retry themselves.

### The model

Docket talks to the Anthropic SDK, but points at a local Ollama by default (`DOCKET_MODEL_URL`,
`DOCKET_MODEL`, `DOCKET_MODEL_KEY`). The same code reaches Claude by changing those three settings.
Prices in `cost.py` are a hardcoded table and go stale; check the provider's page before trusting
them.

### API wiring

`create_app(settings, extractor)` is the composition root: it stores both on `app.state`, and
`api/dependencies.py` hands them to endpoints. Tests build their own app this way instead of
patching. Routes translate HTTP to domain calls and decide nothing; `api/schemas.py` holds edge
models, which are separate from the domain ones even when they look alike (`to_matched_line`).
`Extractor` is a `Protocol`, so doubles just need `async def __call__(self, text: str)`.

## Conventions

- Code, names, docstrings and error messages are in English. Text sent *to* the model
  (`EXTRACTION_PROMPT`, script prompts) is data and stays in Spanish.
- Money is `Decimal`, never `float`. Domain models are `frozen=True, extra="forbid"`.
- Constraints live in `Annotated` types reused across models (`SkuCode`, `Amount`, `OrderRef`),
  not repeated field by field.
- Prefer `match` over `isinstance` chains for the union types above; pyright checks exhaustiveness.
- Docstrings explain *why*, and are skipped when the signature already says everything.
- Tests are named as the claim they make (`test_a_delivery_note_identical_to_the_order_fully_matches`).
  Fixtures go in `tests/conftest.py`, extractor doubles in `tests/doubles.py`. `fake_model` fakes at
  the HTTP edge with `httpx2.MockTransport` so the real SDK code runs. `asyncio_mode = "auto"`:
  async tests need no marker. Invariants that must hold for any data go in `tests/test_properties.py`
  with Hypothesis.

## Repository details

- `scripts/` are hand-run experiments, each with a `Usage:` line in its module docstring; they are
  outside coverage and may call a real model.
- `delivery_notes.jsonl` is generated (`scripts/generate_batch.py`) and gitignored.
- Commit messages follow `type: summary (lesson N.M)`.
