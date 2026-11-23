"""How similar some texts are to a query, by the cosine of their embeddings (lesson 7.1).

Usage: uv run python scripts/similar.py "tuerca M6" nut-m6 screw-m6 "tornillo M6" washer-8
"""

import argparse
import asyncio

import httpx2

from docket.embeddings import margin, nearest
from docket.ollama import OllamaEmbedder
from docket.settings import Settings


async def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("query")
    parser.add_argument("candidates", nargs="+")
    args = parser.parse_args()

    settings = Settings()
    async with httpx2.AsyncClient(base_url=settings.model_url, timeout=120) as client:
        embedder = OllamaEmbedder(client, settings.embedding_model)
        vectors = await embedder.embed([args.query, *args.candidates])
    if not isinstance(vectors, tuple):
        raise SystemExit(f"no embeddings: {vectors}")
    query, *rest = vectors
    print(f"{len(query)} dimensions; similarity to {args.query!r}:")
    candidates = dict(zip(args.candidates, rest, strict=True))
    ranked = nearest(query, candidates, k=len(candidates))
    for name, similarity in ranked:
        print(f"{similarity:6.3f}  {name}")
    ahead = margin(ranked)
    if ahead is not None:
        print(f"margin: {ahead:.3f}")


if __name__ == "__main__":
    asyncio.run(main())
