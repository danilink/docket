"""Docket configuration.

Values come, in this order, from environment variables (`DOCKET_TIMEOUT`),
from a `.env` file and from the defaults here. They are validated at startup.
"""

from pathlib import Path
from typing import Literal

from pydantic import Field, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_prefix="DOCKET_", env_file=".env", extra="ignore", frozen=True
    )

    model_url: str = "http://localhost:11434"
    """URL of the service that serves the model. By default, Ollama on this machine."""

    model: str = "lfm3:1.7b-q4_K_M"
    """Model name, as that service knows it."""

    vision_model: str = "lfm3-vl:2b"
    """Model that reads images of documents (lesson 4.1): same service, a model that sees."""

    embedding_model: str = "granite-embedding:278m"
    """Model that turns texts into vectors (lesson 7.1): multilingual, Spanish among them."""

    database_url: str = "postgresql://docket:docket@localhost:5434/docket"
    """Docket's Postgres with pgvector, for the catalog's vectors (lesson 7.2)."""

    history_assistant: bool = False
    """Whether the API answers questions about the purchase history (lesson 8.6). It needs the
    Postgres up with the history loaded and its incidents indexed."""

    history_routes: Path = Path("history/routes.jsonl")
    """The routing examples of the assistant, relative to where the API runs."""

    match_catalog: bool = False
    """Whether the API resolves the SKUs of each reading against the catalog (lesson 7.6). It
    needs the Postgres up and the catalog indexed with the embedding model."""

    model_key: SecretStr = SecretStr("ollama")
    """Access key. Ollama does not check it; a paid provider does."""

    model_provider: str = "ollama"
    """Who serves the model, as OpenTelemetry's GenAI conventions name it (`ollama`,
    `anthropic`…): the `gen_ai.provider.name` of every span (lesson 11.1)."""

    otlp_endpoint: str | None = None
    """Where traces go, an OTLP collector over HTTP such as Jaeger's `http://127.0.0.1:4318`.
    None: no tracing (lesson 11.1)."""

    check_log: Path | None = None
    """A JSON Lines file where the API appends a record of every delivery note it checks: the
    decision and the kind of each reason, no content. None: nothing is recorded (lesson 11.2)."""

    shadow_model: str | None = None
    """A candidate model that reads every text delivery note in the shadow of the live one,
    after the reply, without its decision counting (lesson 11.3). It needs `shadow_log`."""

    shadow_extractor: Literal["llm", "tool", "finetuned"] = "finetuned"
    """How the candidate is asked: like the `extractor` setting."""

    shadow_log: Path | None = None

    breaker_failures: int = Field(default=5, ge=0)
    """Failures in a row after which the API stops calling the text model for a while; 0 turns
    the circuit breaker off (lesson 11.4)."""

    breaker_cooldown: float = Field(default=30.0, gt=0)
    """Seconds the circuit stays open before one call tries the model again."""

    canary_every: float | None = Field(default=None, gt=0)
    """Seconds between two readings of the canary note after the start; None: only at the start
    (lesson 11.6 exercise)."""

    profile: Literal["development", "production"] = "development"
    """`production` refuses to start without every piece of chapter 11 on (lesson 11.6)."""

    pending_queue: Path | None = None
    """A JSON Lines file where the API keeps the notes the model did not read, to read them
    later, answering 202 instead of refusing them. None: they are refused (lesson 11.4)."""
    """The JSON Lines file where each comparison of the live and the candidate is written."""

    capture_content: str = Field(
        default="NO_CONTENT", validation_alias="OTEL_INSTRUMENTATION_GENAI_CAPTURE_CONTENT"
    )
    """Whether spans carry the prompt, the document and the reply: the GenAI conventions' own
    variable, without the DOCKET_ prefix. `SPAN_ONLY` or `SPAN_AND_EVENT` turn it on; anything
    else, a typo included, leaves it off (lesson 11.1 exercise)."""

    think: bool = False
    """Whether the model thinks before answering. Slower and, with a paid provider, pricier."""

    timeout: float = Field(default=10.0, gt=0)
    """Seconds to wait for the extractor's reply on each attempt."""

    concurrency: int = Field(default=1, ge=1, le=200)
    """Extractor calls that can be in flight at the same time: what the model's server can work
    on at once, not more (lesson 6.5). The local Ollama of the course takes one at a time; more
    only queue up in the server, where the timeout counts the wait and gives up on notes it never
    started. A provider with many servers takes more, up to its rate limits."""

    max_calls: int = Field(default=3, ge=1)
    """Model calls one document may make, retries and repairs included (lesson 6.6). The golden
    dataset never needs more than 2; past this, the document goes to a person."""

    attempts: int = Field(default=3, ge=1)
    """Times the extractor is called before a document is given up as failed."""

    backoff: float = Field(default=1.0, ge=0)
    """Seconds to wait before the second attempt; it doubles on each one."""

    repairs: int = Field(default=0, ge=0)
    """Times an invalid reply is sent back to the model with its errors (lesson 3.4). Off by
    default: without a catalog of real SKUs, a repair turned detected failures into silent ones."""

    check_repairs: int = Field(default=1, ge=0)
    """Repairs in /delivery-notes/check (lesson 3.6). On by default there: every repaired note
    goes to review and a SKU outside the order is never accepted, so a repair cannot slip an
    invented SKU through."""

    max_documents: int = Field(default=100, ge=1)
    """Documents accepted in a single extraction request."""

    extractor: Literal["simulated", "llm", "tool", "native", "finetuned"] = "simulated"
    """Which extractor the API uses: the simulated one, or the language model replying in text
    (`llm`), through the delivery note tool (`tool`) or through Ollama's schema-constrained chat
    (`native`, only with Ollama). Lesson 3.3 measured `tool` as the one with no wrong replies.
    `finetuned` asks a fine-tuned model the way it was trained (lesson 10.6): `model` must
    then name it, for instance the `docket-extractor` built from ollama/Modelfile."""

    simulated_latency: float = Field(default=0.05, ge=0)
    """Seconds the simulated extractor takes."""
