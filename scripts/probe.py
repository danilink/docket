"""Probe: asks a local model a question and shows what it returns besides the text.

Usage: uv run python scripts/probe.py "¿Qué es un albarán?"
       uv run python scripts/probe.py --help
"""

import argparse
import math
import time
from pathlib import Path

import httpx
from pydantic import BaseModel

SERVER = "http://localhost:11434"
MODEL = "lfm3:1.7b-q4_K_M"


class Alternative(BaseModel):
    token: str
    logprob: float


class GeneratedToken(BaseModel):
    token: str
    top_logprobs: list[Alternative] = []


class OllamaMessage(BaseModel):
    content: str


class OllamaReply(BaseModel):
    message: OllamaMessage
    done_reason: str
    prompt_eval_count: int
    eval_count: int
    eval_duration: int
    logprobs: list[GeneratedToken] = []


def ask(text: str, options: dict[str, float], *, probabilities: bool) -> OllamaReply:
    body: dict[str, object] = {
        "model": MODEL,
        "messages": [{"role": "user", "content": text}],
        "stream": False,
        "think": False,
        "options": options,
    }
    if probabilities:
        body |= {"logprobs": True, "top_logprobs": 3}

    reply = httpx.post(f"{SERVER}/api/chat", json=body, timeout=300)
    reply.raise_for_status()
    return OllamaReply.model_validate_json(reply.text)


def main() -> None:
    parser = argparse.ArgumentParser(description="Ask a local model.", add_help=False)
    parser.add_argument("question", nargs="?", help="the text sent to the model")
    parser.add_argument("--help", action="help", help="show this help")
    parser.add_argument("--file", type=Path, help="read the question from a file")
    parser.add_argument(
        "--temperature", type=float, help="how much randomness when picking each token"
    )
    parser.add_argument("--seed", type=int, help="fix the randomness to repeat a result")
    parser.add_argument("--limit", type=int, help="maximum output tokens")
    parser.add_argument("--context", type=int, help="window size, in tokens")
    parser.add_argument("--probabilities", action="store_true", help="alternatives per token")
    args = parser.parse_args()

    text: str = args.file.read_text(encoding="utf-8") if args.file else args.question
    names = {
        "temperature": args.temperature,
        "seed": args.seed,
        "num_predict": args.limit,
        "num_ctx": args.context,
    }
    options = {name: value for name, value in names.items() if value is not None}

    start = time.perf_counter()
    reply = ask(text, options, probabilities=args.probabilities)
    seconds = time.perf_counter() - start

    print(reply.message.content.strip())
    print()
    output_speed = reply.eval_count / (reply.eval_duration / 1e9)
    print(
        f"input: {reply.prompt_eval_count} tokens · output: {reply.eval_count} tokens · "
        f"reason: {reply.done_reason} · {seconds:.1f} s ({output_speed:.0f} tokens/s)"
    )
    for generated in reply.logprobs[:6]:
        alternatives = "  ".join(
            f"{alternative.token!r} {math.exp(alternative.logprob):.0%}"
            for alternative in generated.top_logprobs
        )
        print(f"  {generated.token!r:>12}  ←  {alternatives}")


if __name__ == "__main__":
    main()
