"""Server entry point: `uv run fastapi dev`."""

from docket.api.app import create_app

app = create_app()
