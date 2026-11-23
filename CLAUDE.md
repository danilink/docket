# CLAUDE.md

Docket compares purchase orders, delivery notes and invoices and says where they do not match.
It is built lesson by lesson in a course: code is small, explicit and written to be read.

## Commands

```bash
uv run ruff format --check . && uv run ruff check .
uv run pyright                     # strict; zero errors
docker compose -f infra/docker-compose.yml up -d --wait   # Postgres with pgvector, port 5434
uv run pytest                      # excludes `slow` and `llm`; needs the Postgres up
uv run pytest -m "not slow and not llm and not integration"   # without the Postgres (-m replaces the default)
uv run pytest --cov                # fails under 95 %
uv run pytest -m llm               # tests that call the real local model
```

Dependencies are managed with `uv`, never `pip`. Ask before adding one.

## The local model

Ollama runs on this machine at `http://localhost:11434` with `lfm3:1.7b-q4_K_M` (1.7B, CPU only,
about 30 tokens/s). It is the default in `Settings`, so `LlmExtractor`, the scripts and the `llm`
tests reach it with no configuration. Use it, through `uv run`, whenever a change affects what the
model receives or returns. With thinking on, calls exceed the default 10 s timeout: use
`DOCKET_TIMEOUT=150`.

Ollama's Anthropic-compatible endpoint silently ignores `output_config` and accepts `strict` tools
without enforcing them; only its own `/api/chat` with `format` constrains the reply to a schema
(`docket/ollama.py`). Check that a request option is honored before relying on it.

## Architecture

Three layers; imports only point inwards (edge → application → domain).

- **domain**: `documents.py`, `comparison.py`, `amounts.py`, `cost.py`. No I/O, no SDK, no settings.
- **application**: `batch.py`, `extraction.py` (retries and repairs), `llm.py` (the only module
  that imports `anthropic`), `ollama.py`, `evaluation.py` (the bench), `screening.py` and
  `intake.py` (the complete extractor: accepted, to review or refused).
- **edge**: `settings.py` (configuration only from the environment, which a local `.env` may
  fill) and `api/` (`create_app` builds every dependency; routes translate HTTP and decide
  nothing; edge models live in `api/schemas.py`).

Expected failures are values (`ReadError`, `Unavailable`, `Rejected`); raising is for programming
errors. `extract_delivery_note` is the only retry layer, so the extractor's SDK client has `retries=0`.

## Rules the code does not show

- **Tests that call the real model check the shape of the reply, never its content.** A small model
  changes its answer between runs; an exact assertion makes the test flaky.
- **A change to a prompt is not finished until it is measured.** Measure before and after with
  `uv run python scripts/measure_prompt.py` (the current prompt) and `--prompt-file` (a candidate)
  against the whole bench in `bench/delivery-notes.json`, and report correct, wrong and invalid
  replies case by case. A new rule can break a case it has nothing to do with. Adopt the exact
  text you measured. "It should work better" is not a result.
- **Text sent to the model is data and stays in Spanish**, like the documents. Code is in English.
  So is the text Docket sends out, such as the claim to the supplier: a product decision taken in
  lesson 2.7, not an oversight. Changing it is a decision for the team, not for a session.
- **Do not weaken an existing test to make it pass.** Change one only when the task changes the
  behavior it checks, and say which test and why in your summary.
- **Test doubles meet the protocol** (see `tests/doubles.py`); never `unittest.mock`. They answer at
  once or never: no real sleeps.
- **Money is `Decimal`**, never `float`, also in tests and in edge models.

## Before you finish

Run format, check, pyright and pytest, and paste their result lines. If you could not run something,
say so and say why.
