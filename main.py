"""ASGI entry shim so `uvicorn main:app --reload` works from the repo root."""

from api.main import app

__all__ = ["app"]
