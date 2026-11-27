"""Asks a running Docket whether it is ready, and prints each check (lesson 11.6).

uv run python scripts/ready.py [--url http://127.0.0.1:8002]
"""

import argparse

import httpx2

from docket.api.schemas import ReadyResponse


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--url", default="http://127.0.0.1:8002")
    args = parser.parse_args()
    reply = httpx2.get(f"{args.url}/ready", timeout=30)
    body = ReadyResponse.model_validate_json(reply.content)
    print(f"ready: {body.ready} (HTTP {reply.status_code})")
    for check in body.checks:
        mark = "ok" if check.ok else ("NO" if check.required else "--")
        print(f"  {mark}  {check.name:<14} {check.detail}")
    raise SystemExit(0 if body.ready else 1)


if __name__ == "__main__":
    main()
