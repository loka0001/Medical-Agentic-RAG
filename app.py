"""Entry point: `uvicorn app:app` locally, and the file Vercel detects."""

from api.app import app

__all__ = ["app"]
