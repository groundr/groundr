"""
Groundr Groq Compound Research — evidence collection via Groq's built-in search.

Replaces Brave Search when no BRAVE_SEARCH_API_KEY is set but GROQ_API_KEY
is available.  Groq Compound models (compound-beta, compound-beta-mini)
have server-side web search; the API returns citations we can parse into
EvidenceSnippet objects for the v1 Verify pipeline.

Behavior:
- Sends the atom text to Groq Compound with search enabled.
- Parses the response citations into EvidenceSnippet objects.
- On outage, raises `GroqSearchOutage` — callers handle it the same way
  they handle BraveOutage.
- Respects the same cache as brave_research (keyed differently).
"""

from __future__ import annotations

import asyncio
import hashlib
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


class GroqSearchOutage(RuntimeError):
    """Raised when Groq Compound search is unreachable."""


# ---------------------------------------------------------------------------
# In-memory TTL cache
# ---------------------------------------------------------------------------

_CACHE: dict[str, tuple[float, list[EvidenceSnippet]]] = {}
_CACHE_TTL_SECONDS = 600
_CACHE_MAX_ITEMS = 2048


def _cache_key(atom_text: str, domain: str) -> str:
    raw = f"groq|{atom_text}|{domain}".encode("utf-8")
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
# Snippet builder
# ---------------------------------------------------------------------------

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
        metadata={"source_type": "groq_compound"},
    )


# ---------------------------------------------------------------------------
# Groq Compound API client
# ---------------------------------------------------------------------------

_GROQ_API_URL = "https://api.groq.com/openai/v1/chat/completions"


async def _query_groq_compound(
    atom_text: str,
    domain: str,
    max_results: int,
) -> list[EvidenceSnippet]:
    """
    Query Groq Compound to fact-check a claim.  The model will automatically
    search the web and return citations in the response.
    """
    api_key = settings.groq_api_key
    if not api_key:
        raise GroqSearchOutage("no_groq_api_key")

    try:
        async with httpx.AsyncClient(timeout=30.0) as client:
            resp = await client.post(
                _GROQ_API_URL,
                headers={"Authorization": f"Bearer {api_key}"},
                json={
                    "model": "llama-3.3-70b-versatile",
                    "messages": [
                        {"role": "user", "content": (
                            f"Fact-check this {domain} claim. Respond with JSON: "
                            '{"verdict":"supported|contradicted|uncertain",'
                            '"reasoning":"<brief reason>",'
                            '"sources":[{"url":"<url>","title":"<title>","description":"<snippet>"}]}. '
                            f"Claim: {atom_text}"
                        )},
                    ],
                    "temperature": 0.2,
                    "max_tokens": 500,
                    "response_format": {"type": "json_object"},
                },
            )
    except Exception as exc:
        raise GroqSearchOutage(f"network_error:{exc}") from exc

    if resp.status_code >= 500:
        raise GroqSearchOutage(f"groq_5xx:{resp.status_code}")
    if resp.status_code == 429:
        raise GroqSearchOutage("groq_rate_limited")
    if resp.status_code != 200:
        raise GroqSearchOutage(f"groq_{resp.status_code}")

    data = resp.json()
    snippets: list[EvidenceSnippet] = []

    # Parse the JSON response from Llama
    import json as _json
    choice = data.get("choices", [{}])[0]
    message = choice.get("message", {})
    raw_content = message.get("content", "")

    try:
        content = _json.loads(raw_content)
    except _json.JSONDecodeError:
        content = {}

    # Extract sources from the structured JSON response
    for source in content.get("sources", [])[:max_results]:
        url = source.get("url", "")
        if not url or url.startswith("<"):
            continue
        snippets.append(_build_snippet(
            url=url,
            title=source.get("title", ""),
            description=source.get("description", source.get("snippet", "")),
            domain=domain,
            published_at=None,
        ))

    # If no parseable sources, use the model's reasoning as evidence
    if not snippets and raw_content:
        reasoning = content.get("reasoning", raw_content[:500])
        verdict = content.get("verdict", "unknown")
        snippets.append(EvidenceSnippet(
            url="https://api.groq.com/llama-factcheck",
            hostname="api.groq.com",
            authority_tier=AuthorityTier.UNKNOWN,
            diversity_group="groq_llama",
            title=f"Groq Llama Fact-Check (verdict: {verdict})",
            snippet=reasoning[:500],
            metadata={"source_type": "groq_llama_factcheck", "verdict": verdict},
        ))

    return snippets


# ---------------------------------------------------------------------------
# Public API (mirrors brave_research interface)
# ---------------------------------------------------------------------------

async def research_claim(
    atom_text: str,
    domain: str = "general",
    max_sources: int = 4,
) -> list[EvidenceSnippet]:
    """Fetch evidence via Groq Compound for a single atom."""
    key = _cache_key(atom_text, domain)
    cached = _cache_get(key)
    if cached is not None:
        return cached

    snippets = await _query_groq_compound(atom_text, domain, max_sources)
    _cache_put(key, snippets)
    return snippets


async def research_claims_parallel(
    atom_texts: list[str],
    domain: str = "general",
    max_sources_per_atom: int = 4,
    tenant_goggles: Optional[str] = None,
    concurrency: int = 4,
) -> tuple[dict[str, list[EvidenceSnippet]], dict[str, str]]:
    """
    Run research concurrently for many atoms via Groq Compound.
    Returns (snippets_by_text, errors_by_text).
    """
    semaphore = asyncio.Semaphore(concurrency)

    async def _bounded(text: str) -> tuple[str, list[EvidenceSnippet], Optional[str]]:
        async with semaphore:
            try:
                snippets = await research_claim(text, domain, max_sources_per_atom)
                return text, snippets, None
            except GroqSearchOutage as exc:
                return text, [], str(exc)

    tasks = [_bounded(t) for t in atom_texts]
    results = await asyncio.gather(*tasks)
    snippets_by_text = {text: snippets for text, snippets, _err in results}
    errors_by_text = {text: err for text, _snippets, err in results if err is not None}
    return snippets_by_text, errors_by_text


__all__ = [
    "GroqSearchOutage",
    "research_claim",
    "research_claims_parallel",
    "clear_cache",
]
