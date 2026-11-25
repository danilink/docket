"""Questions to the API's history assistant, in memory, without starting a server (lesson 8.6).

Usage: uv run python scripts/history_question.py "¿Algún palé llegó dañado?" "¿Cuántos tacos...?"

It builds the app with DOCKET_HISTORY_ASSISTANT on, opens its lifespan and posts each question
to POST /history/questions, as the tests do. Needs the Postgres and Ollama up.
"""

import argparse
import asyncio
import json

from httpx import ASGITransport, AsyncClient

from docket.api.app import create_app
from docket.settings import Settings


async def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("questions", nargs="+")
    args = parser.parse_args()
    app = create_app(Settings(history_assistant=True))
    async with (
        app.router.lifespan_context(app),
        AsyncClient(transport=ASGITransport(app=app), base_url="http://docket") as client,
    ):
        for question in args.questions:
            reply = await client.post(
                "/history/questions", json={"question": question}, timeout=600
            )
            print(f"> {question}")
            print(json.dumps(reply.json(), ensure_ascii=False, indent=1))


if __name__ == "__main__":
    asyncio.run(main())
