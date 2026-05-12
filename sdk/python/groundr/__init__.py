"""Groundr Python SDK — thin client over the /v1/verify contract."""

from .client import GroundrClient, GroundrError, VerifyResult

__all__ = ["GroundrClient", "GroundrError", "VerifyResult"]
__version__ = "0.1.0"
