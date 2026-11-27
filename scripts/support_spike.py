"""The one-day prototype of a support assistant over Docket's own documentation (lesson 12.6):
cut the documents, embed the pieces, retrieve three for each labelled question, and answer with
the local model, recording what retrieval found and what each answer cost. The result,
support/spike.json, is versioned: it is the evidence behind the design.

    uv run python scripts/support_spike.py
"""

import asyncio
import time
from pathlib import Path

import httpx2

from docket.embeddings import nearest
from docket.llm import Rejected, Unavailable, create_client, text_of, try_converse, usage_of
from docket.ollama import OllamaEmbedder
from docket.settings import Settings
from docket.support import (
    Retrieved,
    Spike,
    SpikeAnswer,
    chunk_markdown,
    parse_support_questions,
    support_quality,
)

ROOT = Path(__file__).parent.parent
DOCUMENTS = (
    "README.md",
    "CLAUDE.md",
    "docs/design.md",
    *sorted(str(path.relative_to(ROOT)) for path in (ROOT / "docs" / "plans").glob("*.md")),
)
K = 3
ANSWER_PROMPT = """Respondes preguntas de soporte sobre Docket con los fragmentos de su
documentación que te paso, y con nada más. Si los fragmentos no contienen la respuesta, dices
que no lo sabes. Al final, entre corchetes, la sección de la que sale la respuesta."""
"""Instructions of the answering model. Data for the model: Spanish."""


async def run() -> Spike:
    settings = Settings()
    chunks = [
        chunk
        for name in DOCUMENTS
        for chunk in chunk_markdown((ROOT / name).read_text(encoding="utf-8"), name)
    ]
    questions = parse_support_questions((ROOT / "support" / "questions.jsonl").read_text())
    async with httpx2.AsyncClient(base_url=settings.model_url, timeout=300) as http:
        embedder = OllamaEmbedder(http, settings.embedding_model)
        vectors = await embedder.embed([f"{c.source} > {c.heading}\n{c.text}" for c in chunks])
        asked = await embedder.embed([question.question for question in questions])
    if not isinstance(vectors, tuple):
        raise SystemExit(f"the embedding model failed: {vectors}")
    if not isinstance(asked, tuple):
        raise SystemExit(f"the embedding model failed: {asked}")
    pieces = {str(index): vector for index, vector in enumerate(vectors)}
    model = create_client(settings.model_url, "ollama", timeout=120, retries=0)
    answers: list[SpikeAnswer] = []
    for question, vector in zip(questions, asked, strict=True):
        closest = nearest(vector, pieces, k=K)
        found = [chunks[int(index)] for index, _ in closest]
        ranked = tuple(
            (chunk.section, round(score, 3))
            for chunk, (_, score) in zip(found, closest, strict=True)
        )
        retrieved = Retrieved(question, ranked)
        fragments = "\n\n".join(f"[{chunk.section}]\n{chunk.text}" for chunk in found)
        started = time.monotonic()
        reply = await try_converse(
            model,
            settings.model,
            [
                {
                    "role": "user",
                    "content": f"<fragmentos>\n{fragments}\n</fragmentos>\n\n"
                    f"Pregunta: {question.question}",
                }
            ],
            max_tokens=300,
            system_prompt=ANSWER_PROMPT,
        )
        seconds = time.monotonic() - started
        if isinstance(reply, Unavailable | Rejected):
            raise SystemExit(f"the model failed: {reply}")
        usage, text = usage_of(reply), text_of(reply)
        answers.append(
            SpikeAnswer(
                question=question.question,
                answerable=question.answerable,
                hit=retrieved.hit,
                ranked=ranked,
                answer=text,
                input_tokens=usage.input + usage.cached,
                output_tokens=usage.output,
                seconds=round(seconds, 1),
            )
        )
        mark = "hit " if retrieved.hit else ("MISS" if question.answerable else "none")
        print(f"{mark} {retrieved.best:.3f}  {question.question}", flush=True)
    quality = support_quality(
        [Retrieved(q, a.ranked) for q, a in zip(questions, answers, strict=True)]
    )
    print(f"\nfound {quality.found}/{quality.answerable} answerable in the first {K}")
    return Spike(
        chunks=len(chunks),
        documents=len(DOCUMENTS),
        words=sum(len(chunk.text.split()) for chunk in chunks),
        k=K,
        embedding_model=settings.embedding_model,
        model=settings.model,
        answers=tuple(answers),
    )


def main() -> None:
    spike = asyncio.run(run())
    (ROOT / "support" / "spike.json").write_text(spike.model_dump_json(indent=1), encoding="utf-8")
    print("wrote support/spike.json")


if __name__ == "__main__":
    main()
