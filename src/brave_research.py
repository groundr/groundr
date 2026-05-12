"""
Groundr Brave Research — v1 evidence collection for the Verify endpoint.

Separate from legacy `evidence_gatherer.py` so it can fail closed and
produce `EvidenceSnippet` objects directly for the v1 pipeline.

Behavior:
- Prefers the **Brave LLM Context API** (AI-optimized content snippets).
- Falls back to Brave **Web Search API** if LLM Context is not enabled.
- On outage, raises `BraveOutage` — callers are responsible for selecting
  the correct `RecommendedAction` (SHOW_WITH_WARNING / HUMAN_REVIEW /
  BLOCK) per policy.
- In production (`GROUNDR_ENV=production`) no mock evidence is ever
  returned; outages must surface to the policy layer. In dev/test, if
  `GROUNDR_ALLOW_MOCK_EVIDENCE=1`, a clearly-labelled mock snippet is
  returned instead.
"""

from __future__ import annotations

import asyncio
import hashlib
import os
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Optional

import httpx

from .config import settings
from .freshness import assess as assess_freshness
from .source_authority import (
    assign_diversity_group,
    classify_authority,
    hostname_from_url,
)
from .verify_schemas import AuthorityTier, EvidenceSnippet


class BraveOutage(RuntimeError):
    """Raised when Brave (primary research provider) is unreachable."""


def _is_production() -> bool:
    return os.getenv("GROUNDR_ENV", "development").lower() == "production"


def _mock_allowed() -> bool:
    return not _is_production() and os.getenv("GROUNDR_ALLOW_MOCK_EVIDENCE", "0") == "1"


# ---------------------------------------------------------------------------
# In-memory TTL cache keyed by sha256(atom + domain)
# ---------------------------------------------------------------------------

_CACHE: dict[str, tuple[float, list[EvidenceSnippet]]] = {}
_CACHE_TTL_SECONDS = 600
_CACHE_MAX_ITEMS = 2048


def _cache_key(atom_text: str, domain: str, goggles: Optional[str]) -> str:
    raw = f"{atom_text}|{domain}|{goggles or ''}".encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def _cache_get(key: str) -> Optional[list[EvidenceSnippet]]:
    entry = _CACHE.get(key)
    if not entry:
        return None
    expires, snippets = entry
    if time.time() > expires:
        _CACHE.pop(key, None)
        return None
    return [s.model_copy(deep=True) for s in snippets]


def _cache_put(key: str, snippets: list[EvidenceSnippet]) -> None:
    if len(_CACHE) >= _CACHE_MAX_ITEMS:
        _CACHE.clear()
    _CACHE[key] = (time.time() + _CACHE_TTL_SECONDS, [s.model_copy(deep=True) for s in snippets])


def clear_cache() -> None:
    _CACHE.clear()


# ---------------------------------------------------------------------------
# Parsing helpers
# ---------------------------------------------------------------------------

def _parse_published_at(value: Optional[str]) -> Optional[datetime]:
    if not value:
        return None
    for fmt in ("%Y-%m-%dT%H:%M:%S%z", "%Y-%m-%dT%H:%M:%SZ", "%Y-%m-%d", "%d %b %Y", "%b %d, %Y"):
        try:
            dt = datetime.strptime(value, fmt)
            if dt.tzinfo is None:
                dt = dt.replace(tzinfo=timezone.utc)
            return dt
        except Exception:
            continue
    return None


def _build_snippet(
    url: str,
    title: str,
    description: str,
    domain: str,
    published_at: Optional[datetime],
) -> EvidenceSnippet:
    hostname = hostname_from_url(url)
    tier = classify_authority(url)
    group = assign_diversity_group(url, title, description)
    freshness = assess_freshness(domain, published_at)
    return EvidenceSnippet(
        url=url,
        hostname=hostname,
        authority_tier=tier,
        diversity_group=group,
        title=title,
        snippet=description,
        published_at=published_at,
        freshness_days=freshness.days_old,
        is_outdated=freshness.is_outdated,
    )


# ---------------------------------------------------------------------------
# Brave clients
# ---------------------------------------------------------------------------

_BRAVE_LLM_CONTEXT_URL = "https://api.search.brave.com/res/v1/llm/search"
_BRAVE_WEB_URL = "https://api.search.brave.com/res/v1/web/search"


@dataclass
class BraveCredentials:
    api_key: Optional[str]
    goggles: Optional[str] = None


def _creds(tenant_goggles: Optional[str] = None) -> BraveCredentials:
    return BraveCredentials(
        api_key=getattr(settings, "brave_search_api_key", None),
        goggles=tenant_goggles,
    )


async def _search_llm_context(
    atom_text: str,
    domain: str,
    max_results: int,
    creds: BraveCredentials,
) -> list[EvidenceSnippet]:
    if not creds.api_key:
        raise BraveOutage("no_api_key")
    params: dict[str, str | int] = {"q": atom_text, "count": max_results}
    if creds.goggles:
        params["goggles"] = creds.goggles
    headers = {
        "Accept": "application/json",
        "X-Subscription-Token": creds.api_key,
    }
    try:
        async with httpx.AsyncClient(timeout=10.0) as client:
            resp = await client.get(_BRAVE_LLM_CONTEXT_URL, headers=headers, params=params)
    except Exception as exc:
        raise BraveOutage(f"network_error:{exc}") from exc
    if resp.status_code == 404:
        # Endpoint not enabled for this key — fall back to web search.
        raise _LLMContextUnavailable()
    if resp.status_code >= 500:
        raise BraveOutage(f"brave_5xx:{resp.status_code}")
    if resp.status_code == 429:
        raise BraveOutage("brave_rate_limited")
    if resp.status_code != 200:
        raise BraveOutage(f"brave_{resp.status_code}")
    data = resp.json()
    results = data.get("results") or data.get("web", {}).get("results", [])
    out: list[EvidenceSnippet] = []
    for item in results[:max_results]:
        url = item.get("url") or item.get("link") or ""
        if not url:
            continue
        out.append(_build_snippet(
            url=url,
            title=item.get("title", ""),
            description=item.get("description") or item.get("snippet") or item.get("extracted_text", "")[:400],
            domain=domain,
            published_at=_parse_published_at(item.get("page_age") or item.get("published_at")),
        ))
    return out


class _LLMContextUnavailable(Exception):
    pass


async def _search_web(
    atom_text: str,
    domain: str,
    max_results: int,
    creds: BraveCredentials,
) -> list[EvidenceSnippet]:
    if not creds.api_key:
        raise BraveOutage("no_api_key")
    headers = {
        "Accept": "application/json",
        "Accept-Encoding": "gzip",
        "X-Subscription-Token": creds.api_key,
    }
    params: dict[str, str | int] = {"q": atom_text, "count": max_results}
    if creds.goggles:
        params["goggles"] = creds.goggles
    try:
        async with httpx.AsyncClient(timeout=10.0) as client:
            resp = await client.get(_BRAVE_WEB_URL, headers=headers, params=params)
    except Exception as exc:
        raise BraveOutage(f"network_error:{exc}") from exc
    if resp.status_code == 429:
        raise BraveOutage("brave_rate_limited")
    if resp.status_code >= 500:
        raise BraveOutage(f"brave_5xx:{resp.status_code}")
    if resp.status_code != 200:
        raise BraveOutage(f"brave_{resp.status_code}")
    data = resp.json()
    results = (data.get("web") or {}).get("results", [])
    out: list[EvidenceSnippet] = []
    for item in results[:max_results]:
        url = item.get("url", "")
        if not url:
            continue
        out.append(_build_snippet(
            url=url,
            title=item.get("title", ""),
            description=item.get("description", ""),
            domain=domain,
            published_at=_parse_published_at(item.get("age")),
        ))
    return out


async def _search_one(
    atom_text: str,
    domain: str,
    max_results: int,
    tenant_goggles: Optional[str],
) -> list[EvidenceSnippet]:
    creds = _creds(tenant_goggles)
    try:
        return await _search_llm_context(atom_text, domain, max_results, creds)
    except _LLMContextUnavailable:
        return await _search_web(atom_text, domain, max_results, creds)


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

async def research_claim(
    atom_text: str,
    domain: str = "general",
    max_sources: int = 4,
    tenant_goggles: Optional[str] = None,
) -> list[EvidenceSnippet]:
    """Fetch and rank evidence for a single atom. Fails closed on outage."""
    key = _cache_key(atom_text, domain, tenant_goggles)
    cached = _cache_get(key)
    if cached is not None:
        return cached

    try:
        snippets = await _search_one(atom_text, domain, max_sources, tenant_goggles)
        _cache_put(key, snippets)
        return snippets
    except BraveOutage:
        if _mock_allowed():
            mock = _build_snippet(
                url="https://groundr.local/mock",
                title="Mock Evidence (dev-only)",
                description=f"No live search available for: {atom_text[:80]}",
                domain=domain,
                published_at=None,
            )
            mock.metadata = {"is_mock": True}
            mock.authority_tier = AuthorityTier.UNKNOWN
            return [mock]
        raise


async def research_claims_parallel(
    atom_texts: list[str],
    domain: str = "general",
    max_sources_per_atom: int = 4,
    tenant_goggles: Optional[str] = None,
    concurrency: int = 4,
) -> tuple[dict[str, list[EvidenceSnippet]], dict[str, str]]:
    """
    Run research concurrently for many atoms. Outages on one atom do not
    abort the batch. Returns `(snippets_by_text, errors_by_text)` so
    callers can detect "all atoms failed → evidence_unavailable".
    """
    semaphore = asyncio.Semaphore(concurrency)

    async def _bounded(text: str) -> tuple[str, list[EvidenceSnippet], Optional[str]]:
        async with semaphore:
            try:
                snippets = await research_claim(text, domain, max_sources_per_atom, tenant_goggles)
                return text, snippets, None
            except BraveOutage as exc:
                return text, [], str(exc)

    tasks = [_bounded(t) for t in atom_texts]
    results = await asyncio.gather(*tasks)
    snippets_by_text = {text: snippets for text, snippets, _err in results}
    errors_by_text = {text: err for text, _snippets, err in results if err is not None}
    return snippets_by_text, errors_by_text


__all__ = [
    "BraveOutage",
    "research_claim",
    "research_claims_parallel",
    "clear_cache",
]
