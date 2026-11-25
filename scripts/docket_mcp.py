"""Docket's MCP server over stdio, for any MCP client (lesson 9.4).

Usage: uv run python scripts/docket_mcp.py

It is started by the client, not by hand: Claude Code, for example, with the server in an MCP
configuration file (docket.mcp.json). Needs docket-db up and Ollama open, for the embeddings that
resolve SKUs written as descriptions.
"""

from docket.mcp_server import build_server, open_docket
from docket.settings import Settings

if __name__ == "__main__":
    build_server(open_docket(Settings())).run("stdio")
