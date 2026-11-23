"""Whether the local server reuses the beginning of a request it has already seen (lesson 6.3).

Usage: uv run python scripts/prefix_probe.py

Ollama's /api/chat reports `prompt_eval_count`, the tokens it had to process, and
`prompt_eval_duration`. With a prefix cache, a request that starts like the previous one would
process only what is new. Three documents with the same instructions, three with a line that
changes at the start, and the same request three times.
"""

import time

import httpx2

from docket.llm import TOOL_EXTRACTION_PROMPT
from docket.settings import Settings

DOCUMENTS = (
    "ALBARÁN ALB-1\n20 x nut-m6\n10 x washer-8",
    "ALBARÁN ALB-2\n5 x screw-m6",
    "ALBARÁN ALB-3\n7 x bracket-l",
)


def ask(client: httpx2.Client, model: str, system: str, document: str) -> str:
    body = {
        "model": model,
        "stream": False,
        "think": False,
        "options": {"num_predict": 20},
        "messages": [
            {"role": "system", "content": system},
            {"role": "user", "content": document},
        ],
    }
    reply = client.post("/api/chat", json=body).json()
    seconds = reply["prompt_eval_duration"] / 1e9
    return f"{reply['prompt_eval_count']} tokens processed in {seconds:.1f} s"


def main() -> None:
    settings = Settings()
    model, prompt = settings.model, TOOL_EXTRACTION_PROMPT
    with httpx2.Client(base_url=settings.model_url, timeout=120) as client:
        for document in DOCUMENTS:
            print(f"same start:     {ask(client, model, prompt, document)}")
        for document in DOCUMENTS:
            changing = f"Petición {time.time_ns()}.\n{prompt}"
            print(f"changing start: {ask(client, model, changing, document)}")
        for _ in range(3):
            print(f"identical:      {ask(client, model, prompt, DOCUMENTS[0])}")


if __name__ == "__main__":
    main()
