"""
Groundr SerpAPI Research — v1 evidence collection for the Verify endpoint.
Alternative/Fallback to Brave Research.
"""

from __future__ import annotations

import asyncio
import hashlib
import os
import time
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


class SerpApiOutage(RuntimeError):
    """Raised when SerpAPI is unreachable or quota exceeded."""


def _is_production() -> bool:
    return os.getenv("GROUNDR_ENV", "development").lower() == "production"


# ---------------------------------------------------------------------------
# In-memory TTL cache
# ---------------------------------------------------------------------------

_CACHE: dict[str, tuple[float, list[EvidenceSnippet]]] = {}
_CACHE_TTL_SECONDS = 600

def _cache_key(atom_text: str, domain: str) -> str:
    raw = f"serpapi|{atom_text}|{domain}".encode("utf-8")
    return hashlib.sha256(raw).hexdigest()

def _cache_get(key: str) -> Optional[list[EvidenceSnippet]]:
    entry = _CACHE.get(key)
    if not entry: return None
    expires, snippets = entry
    if time.time() > expires:
        _CACHE.pop(key, None)
        return None
    return [s.model_copy(deep=True) for s in snippets]

def _cache_put(key: str, snippets: list[EvidenceSnippet]) -> None:
    _CACHE[key] = (time.time() + _CACHE_TTL_SECONDS, [s.model_copy(deep=True) for s in snippets])


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _build_snippet(
    url: str,
    title: str,
    description: str,
    domain: str,
) -> EvidenceSnippet:
    hostname = hostname_from_url(url)
    tier_map = {
        "T1": AuthorityTier.TIER_1,
        "T2": AuthorityTier.TIER_2,
        "T3": AuthorityTier.TIER_3,
        "T4": AuthorityTier.TIER_4,
        "T5": AuthorityTier.UNKNOWN,
        "T6": AuthorityTier.UNKNOWN,
    }
    # Using legacy authority scoring logic for consistency
    from .evidence_gatherer import EvidenceGatherer
    _score, tier_label = EvidenceGatherer.classify_source(url)
    tier = tier_map.get(tier_label, AuthorityTier.UNKNOWN)
    
    group = assign_diversity_group(url, title, description)
    # SerpAPI often doesn't give clean dates in the snippet; we'll treat as fresh for now
    # unless we parse it from the snippet text (complex)
    freshness = assess_freshness(domain, None)
    
    return EvidenceSnippet(
        url=url,
        hostname=hostname,
        authority_tier=tier,
        diversity_group=group,
        title=title,
        snippet=description,
        published_at=None,
        freshness_days=freshness.days_old,
        is_outdated=freshness.is_outdated,
    )


async def research_claim(
    atom_text: str,
    domain: str = "general",
    max_sources: int = 4,
) -> list[EvidenceSnippet]:
    """Fetch evidence via SerpAPI (Google Search)."""
    if not settings.serpapi_key:
        raise SerpApiOutage("no_api_key")

    key = _cache_key(atom_text, domain)
    cached = _cache_get(key)
    if cached is not None:
        return cached

    params = {
        "q": atom_text,
        "api_key": settings.serpapi_key,
        "engine": "google",
        "hl": "en",
        "gl": "us",
        "num": max_sources,
    }

    try:
        async with httpx.AsyncClient(timeout=15.0) as client:
            resp = await client.get("https://serpapi.com/search.json", params=params)
        
        if resp.status_code == 429:
            raise SerpApiOutage("rate_limited")
        if resp.status_code != 200:
            raise SerpApiOutage(f"serpapi_status_{resp.status_code}")
            
        data = resp.json()
        out: list[EvidenceSnippet] = []

        # 1. Answer Box
        ab = data.get("answer_box", {})
        if ab.get("answer") or ab.get("snippet"):
            out.append(_build_snippet(
                url=ab.get("link", "https://google.com/search?q=" + atom_text),
                title=ab.get("title", "Google Answer Box"),
                description=ab.get("answer") or ab.get("snippet"),
                domain=domain
            ))

        # 2. Knowledge Graph
        kg = data.get("knowledge_graph", {})
        if kg.get("description"):
            out.append(_build_snippet(
                url=kg.get("source", {}).get("link", "https://google.com/search?q=" + atom_text),
                title=kg.get("title", "Knowledge Graph"),
                description=kg["description"],
                domain=domain
            ))

        # 3. Organic Results
        for item in data.get("organic_results", [])[:max_sources]:
            if len(out) >= max_sources: break
            url = item.get("link")
            if not url: continue
            out.append(_build_snippet(
                url=url,
                title=item.get("title", ""),
                description=item.get("snippet", ""),
                domain=domain
            ))

        _cache_put(key, out)
        return out

    except Exception as exc:
        if isinstance(exc, SerpApiOutage): raise
        raise SerpApiOutage(f"network_error:{exc}") from exc


async def research_claims_parallel(
    atom_texts: list[str],
    domain: str = "general",
    max_sources_per_atom: int = 4,
    tenant_goggles: Optional[str] = None, # ignored by serpapi
    concurrency: int = 2,
) -> tuple[dict[str, list[EvidenceSnippet]], dict[str, str]]:
    """Parallel wrapper for SerpAPI."""
    semaphore = asyncio.Semaphore(concurrency)

    async def _bounded(text: str) -> tuple[str, list[EvidenceSnippet], Optional[str]]:
        async with semaphore:
            try:
                snippets = await research_claim(text, domain, max_sources_per_atom)
                return text, snippets, None
            except SerpApiOutage as exc:
                return text, [], str(exc)

    tasks = [_bounded(t) for t in atom_texts]
    results = await asyncio.gather(*tasks)
    snippets_by_text = {text: snippets for text, snippets, _err in results}
    errors_by_text = {text: err for text, _snippets, err in results if err is not None}
    return snippets_by_text, errors_by_text
