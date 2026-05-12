"""
Groundr Freshness Policy.

Domain-specific rules for when evidence is "outdated". Freshness is only
applied to domains that require it (pricing, policy, legal, medical). Stable
factual domains (math, geography, physics) bypass the outdated check so we
don't over-flag harmless content.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Optional

import yaml

DEFAULT_FRESHNESS_CONFIG = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
    "config",
    "domain_freshness.yaml",
)


_DEFAULT_FRESHNESS: dict = {
    # Days considered "fresh" per domain. `null`/missing = no freshness requirement.
    "domains": {
        "pricing": 90,
        "policy": 180,
        "legal": 365,
        "medical": 365,
        "compliance": 180,
        "regulation": 365,
        "news": 2,
        "market_data": 1,
        "finance": 30,
        "support_policy": 90,
        "billing": 90,
        # Stable domains (no freshness):
        "general": None,
        "math": None,
        "physics": None,
        "geography": None,
        "history": None,
    }
}


def _load(path: Optional[str] = None) -> dict:
    path = path or DEFAULT_FRESHNESS_CONFIG
    if not path or not os.path.exists(path):
        return _DEFAULT_FRESHNESS
    try:
        with open(path, "r", encoding="utf-8") as fh:
            loaded = yaml.safe_load(fh) or {}
        merged = dict(_DEFAULT_FRESHNESS)
        if "domains" in loaded and isinstance(loaded["domains"], dict):
            merged["domains"] = {**_DEFAULT_FRESHNESS["domains"], **loaded["domains"]}
        return merged
    except Exception:
        return _DEFAULT_FRESHNESS


_CONFIG = _load()


def reload_config(path: Optional[str] = None) -> None:
    global _CONFIG
    _CONFIG = _load(path)


def required_freshness_days(domain: str) -> Optional[int]:
    """Return the freshness window in days, or None if freshness not required."""
    return _CONFIG.get("domains", {}).get(domain)


def is_freshness_required(domain: str) -> bool:
    return required_freshness_days(domain) is not None


@dataclass
class FreshnessDecision:
    required: bool
    days_old: Optional[int]
    is_outdated: bool
    threshold_days: Optional[int]


def assess(
    domain: str,
    published_at: Optional[datetime],
    now: Optional[datetime] = None,
) -> FreshnessDecision:
    """
    Decide whether a piece of evidence is outdated for this domain.

    - If the domain doesn't require freshness: never outdated.
    - If evidence has no `published_at` and freshness is required:
      treat as outdated to be conservative.
    """
    threshold = required_freshness_days(domain)
    if threshold is None:
        return FreshnessDecision(required=False, days_old=None, is_outdated=False, threshold_days=None)

    if published_at is None:
        return FreshnessDecision(required=True, days_old=None, is_outdated=True, threshold_days=threshold)

    now = now or datetime.now(timezone.utc)
    pub = published_at if published_at.tzinfo else published_at.replace(tzinfo=timezone.utc)
    days_old = max(0, (now - pub).days)
    return FreshnessDecision(
        required=True,
        days_old=days_old,
        is_outdated=days_old > threshold,
        threshold_days=threshold,
    )


__all__ = [
    "required_freshness_days",
    "is_freshness_required",
    "assess",
    "FreshnessDecision",
    "reload_config",
]
