"""A model that hangs: it accepts every connection and never answers (lesson 11.4).

The worst way for a model to fail, worse than being down: each call waits its whole timeout.
Point Docket at it with DOCKET_MODEL_URL=http://127.0.0.1:11999.

    uv run python scripts/hung_model.py [--port 11999]
"""

import argparse
import asyncio


async def hold(reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
    try:
        await reader.read()
    finally:
        writer.close()


async def serve(port: int) -> None:
    server = await asyncio.start_server(hold, "127.0.0.1", port)
    print(f"hanging on 127.0.0.1:{port}", flush=True)
    async with server:
        await server.serve_forever()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--port", type=int, default=11999)
    asyncio.run(serve(parser.parse_args().port))


if __name__ == "__main__":
    main()
