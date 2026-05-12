"""
RNP Evidence Gatherer — Web search integration for evidence backing.

Fetches real-time web results to validate model claims.
Sources are scored and attached as Evidence objects to assertions.

Supports: Brave Search API, SerpAPI (with fallback to mock).
"""

from __future__ import annotations

import asyncio
from typing import Any, Dict, List, Optional

import httpx

from .config import settings
from .schemas import Evidence, EvidenceType, EvidenceVerificationTier, SourceRole


class EvidenceGatherer:
    """
    Fetches external evidence to support or contradict model claims.

    Each claim can be cross-referenced against web sources to
    determine if the model is backed by verifiable information.
    """

    def __init__(self):
        self.brave_key = settings.brave_search_api_key
        self.serp_key = settings.serpapi_key

    async def gather(
        self, claim: str, domain: str = "general", max_sources: int = 3
    ) -> List[Evidence]:
        """
        Search the web for evidence supporting or contradicting a claim.
        Returns a list of Evidence objects with waterfall fallback.

        Priority order:
          1. SerpAPI  (rich Knowledge Graph + Answer Box data)
          2. Brave Search  (auto-fallback when SerpAPI quota exhausted)
          3. Mock evidence  (dev-only; empty list in production)
        """
        # 1. Try SerpAPI first (richer structured data: Knowledge Graph, Answer Box)
        if self.serp_key:
            results = await self._search_serpapi(claim, max_sources)
            if results and not any(e.metadata.get("is_mock") for e in results):
                return results
            # SerpAPI returned nothing or errored — fall through to Brave

        # 2. Brave Search fallback (activates when SerpAPI quota is exhausted)
        if self.brave_key:
            results = await self._search_brave(claim, max_sources)
            if results and not any(e.metadata.get("is_mock") for e in results):
                return results

        # 3. Groq Compound (DISABLED — hallucinates external links)
        # if settings.enable_groq:
        #     results = await self._search_groq_compound(claim, domain, max_sources)
        #     if results and not any(e.metadata.get("is_mock") for e in results):
        #         return results

        # 4. Final Fallback: Mock Evidence
        return self._mock_evidence(claim, domain)

    async def _search_brave(self, query: str, max_results: int) -> List[Evidence]:
        """Search using Brave Search API."""
        async with httpx.AsyncClient(timeout=10.0) as client:
            try:
                resp = await client.get(
                    "https://api.search.brave.com/res/v1/web/search",
                    headers={
                        "Accept": "application/json",
                        "Accept-Encoding": "gzip",
                        "X-Subscription-Token": self.brave_key,
                    },
                    params={"q": query, "count": max_results},
                )
                resp.raise_for_status()
                data = resp.json()

                results = []
                for item in data.get("web", {}).get("results", [])[:max_results]:
                    reliability, tier_label = self.classify_source(item.get("url", ""))
                    # Map tier label to actual Enum
                    tier = EvidenceVerificationTier(tier_label)
                    # Only T1-T2 can be truth anchors. T3 is reference.
                    is_anchor = tier in (EvidenceVerificationTier.T1_PRIMARY, EvidenceVerificationTier.T2_AUTHORITATIVE)
                    
                    results.append(Evidence(
                        type=EvidenceType.EXTERNAL_SOURCE,
                        source=item.get("url", "unknown"),
                        description=item.get("description", item.get("title", "")),
                        reliability=reliability,
                        is_truth_anchor=is_anchor,
                        source_role=self._get_role_for_tier(tier_label),
                        verification_tier=tier,
                        metadata={
                            "title": item.get("title", ""),
                            "source_type": "brave_search",
                        },
                    ))
                return results
            except Exception:
                return []

    async def _search_serpapi(self, query: str, max_results: int) -> List[Evidence]:
        """Search using SerpAPI with rich extraction (Knowledge Graph, Answer Box, Organic)."""
        async with httpx.AsyncClient(timeout=10.0) as client:
            try:
                resp = await client.get(
                    "https://serpapi.com/search.json",
                    params={
                        "q": query,
                        "api_key": self.serp_key,
                        "engine": "google",
                        "hl": "en",
                        "gl": "us",
                        "num": max_results,
                    },
                )
                resp.raise_for_status()
                data = resp.json()

                results = []

                # 1. Knowledge Graph — highest authority
                kg = data.get("knowledge_graph", {})
                if kg.get("description"):
                    source_link = kg.get("source", {}).get("link", "knowledge_graph")
                    results.append(Evidence(
                        type=EvidenceType.EXTERNAL_SOURCE,
                        source=source_link,
                        description=kg["description"],
                        reliability=0.95,
                        is_truth_anchor=True,
                        source_role=SourceRole.AUTHORITATIVE,
                        verification_tier=EvidenceVerificationTier.T1_PRIMARY,
                        metadata={
                            "title": kg.get("title", ""),
                            "source_type": "serpapi_knowledge_graph",
                            "kgmid": kg.get("kgmid", ""),
                        },
                    ))

                # 2. Answer Box — direct answer (truth anchor)
                answer_box = data.get("answer_box", {})
                if answer_box.get("answer") or answer_box.get("snippet"):
                    answer_text = answer_box.get("answer", answer_box.get("snippet", ""))
                    results.append(Evidence(
                        type=EvidenceType.EXTERNAL_SOURCE,
                        source=answer_box.get("link", "google_answer_box"),
                        description=answer_text,
                        reliability=0.90,
                        is_truth_anchor=True,
                        source_role=SourceRole.AUTHORITATIVE,
                        verification_tier=EvidenceVerificationTier.T2_AUTHORITATIVE,
                        metadata={
                            "title": answer_box.get("title", ""),
                            "source_type": "serpapi_answer_box",
                        },
                    ))

                # 3. Organic Results
                for item in data.get("organic_results", [])[:max_results]:
                    reliability, tier_label = self.classify_source(item.get("link", ""))
                    tier = EvidenceVerificationTier(tier_label)
                    is_anchor = tier in (EvidenceVerificationTier.T1_PRIMARY, EvidenceVerificationTier.T2_AUTHORITATIVE)
                    results.append(Evidence(
                        type=EvidenceType.EXTERNAL_SOURCE,
                        source=item.get("link", "unknown"),
                        description=item.get("snippet", item.get("title", "")),
                        reliability=reliability,
                        is_truth_anchor=is_anchor,
                        source_role=self._get_role_for_tier(tier_label),
                        verification_tier=tier,
                        metadata={
                            "title": item.get("title", ""),
                            "source_type": "serpapi_organic",
                        },
                    ))

                return results
            except Exception as e:
                print(f"SerpAPI error: {e}")
                return []

    async def _search_groq_compound(self, claim: str, domain: str, max_results: int) -> List[Evidence]:
        """Search using Groq Compound's built-in web search."""
        import json as _json

        async with httpx.AsyncClient(timeout=30.0) as client:
            try:
                resp = await client.post(
                    "https://api.groq.com/openai/v1/chat/completions",
                    headers={"Authorization": f"Bearer {settings.groq_api_key}"},
                    json={
                        "model": "llama-3.3-70b-versatile",
                        "messages": [
                            {"role": "user", "content": (
                                f"Fact-check this {domain} claim. Respond with JSON: "
                                '{"verdict":"supported|contradicted|uncertain",'
                                '"reasoning":"<brief reason>",'
                                '"sources":[{"url":"<url>","title":"<title>","description":"<snippet>"}]}. '
                                f"Claim: {claim}"
                            )},
                        ],
                        "temperature": 0.2,
                        "max_tokens": 500,
                        "response_format": {"type": "json_object"},
                    },
                )
                resp.raise_for_status()
                data = resp.json()
                raw_content = data["choices"][0]["message"]["content"]

                # Try to parse JSON from the response
                try:
                    content = _json.loads(raw_content)
                except _json.JSONDecodeError:
                    # Model returned free text — wrap as single evidence
                    return [Evidence(
                        type=EvidenceType.INFERENCE,
                        source="Groq Compound (web search)",
                        description=raw_content[:500],
                        reliability=0.6,
                        verification_tier=EvidenceVerificationTier.T4_SECONDARY,
                        metadata={"source_type": "groq_compound"},
                    )]

                results = []
                for source in content.get("sources", [])[:max_results]:
                    url = source.get("url", "Groq Compound search")
                    reliability, tier_label = self.classify_source(url)
                    tier = EvidenceVerificationTier(tier_label)
                    is_anchor = tier in (EvidenceVerificationTier.T1_PRIMARY, EvidenceVerificationTier.T2_AUTHORITATIVE)
                    results.append(Evidence(
                        type=EvidenceType.EXTERNAL_SOURCE,
                        source=url,
                        description=source.get("description", source.get("title", "")),
                        reliability=reliability,
                        is_truth_anchor=is_anchor,
                        source_role=self._get_role_for_tier(tier_label),
                        verification_tier=tier,
                        metadata={
                            "title": source.get("title", ""),
                            "source_type": "groq_compound",
                            "verdict": content.get("verdict", "unknown"),
                        },
                    ))

                # If no sources but we have a verdict, include reasoning
                if not results and content.get("reasoning"):
                    results.append(Evidence(
                        type=EvidenceType.INFERENCE,
                        source="Groq Compound (web search)",
                        description=content["reasoning"],
                        reliability=0.6,
                        source_role=SourceRole.REFERENCE,
                        verification_tier=EvidenceVerificationTier.T4_SECONDARY,
                        metadata={"source_type": "groq_compound", "verdict": content.get("verdict", "unknown")},
                    ))

                return results
            except Exception:
                return []

    def _score_source(self, url: str) -> float:
        """Score a source URL. Delegates to classify_source()."""
        _score, _tier = self.classify_source(url)
        return _score

    def _get_role_for_tier(self, tier: str) -> SourceRole:
        """Map T1-T6 tiers to functional source roles."""
        if tier in ("T1", "T2"):
            return SourceRole.AUTHORITATIVE
        if tier in ("T3", "T4"):
            return SourceRole.REFERENCE
        if tier == "T5":
            return SourceRole.OPINION
        return SourceRole.UNVERIFIED

    @staticmethod
    def classify_source(url: str) -> tuple[float, str]:
        """
        Classify a URL into one of 6 trust tiers.

        Returns (score, tier_label) where tier_label is T1-T6.

        | Tier | Trust | Description           |
        |------|-------|-----------------------|
        | T1   | 0.95  | Government, academic  |
        | T2   | 0.85  | Institutional news    |
        | T3   | 0.70  | Reference / encyclopedic |
        | T4   | 0.55  | Commercial / health portals |
        | T5   | 0.25  | User-generated content |
        | T6   | 0.15  | Unknown / blogs       |
        """
        url_lower = url.lower()

        # --- T1: Authoritative (government, academic, international orgs) ---
        t1_domains = [
            ".gov", ".edu", "who.int", "un.org", "imf.org",
            "worldbank.org", "nasa.gov", "nih.gov", "cdc.gov",
            "sec.gov", "federalreserve.gov", "census.gov",
            "data.gov", "europa.eu", "ecb.europa.eu",
        ]
        for d in t1_domains:
            if d in url_lower:
                return 0.95, "T1"

        # --- T2: Institutional (major news, academic publishers) ---
        t2_domains = [
            "reuters.com", "apnews.com", "bbc.com", "bbc.co.uk",
            "nytimes.com", "washingtonpost.com", "theguardian.com",
            "nature.com", "science.org", "sciencedirect.com",
            "thelancet.com", "bmj.com", "nejm.org", "arxiv.org",
            "jstor.org", "pubmed.ncbi", "springer.com",
            "ft.com", "economist.com", "bloomberg.com",
        ]
        for d in t2_domains:
            if d in url_lower:
                return 0.85, "T2"

        # --- T3: Reference (encyclopedias, curated databases) ---
        t3_domains = [
            "wikipedia.org", "britannica.com", "investopedia.com",
            "worldometers.info", "statista.com", "ourworldindata.org",
            "drugs.com", "merriam-webster.com", "dictionary.com",
            "history.com", "nationalgeographic.com",
        ]
        for d in t3_domains:
            if d in url_lower:
                return 0.70, "T3"

        # --- T4: Commercial (health portals, business news, tech) ---
        t4_domains = [
            "healthline.com", "webmd.com", "mayoclinic.org",
            "cnbc.com", "wsj.com", "forbes.com", "businessinsider.com",
            "techcrunch.com", "wired.com", "arstechnica.com",
            "verywellhealth.com", "medicalnewstoday.com",
            "cnn.com", "foxnews.com", "nbcnews.com",
            "github.com", "stackoverflow.com",
        ]
        for d in t4_domains:
            if d in url_lower:
                return 0.55, "T4"

        # --- T5: User-generated content ---
        t5_domains = [
            "quora.com", "reddit.com", "medium.com", "facebook.com",
            "twitter.com", "x.com", "tiktok.com", "instagram.com",
            "youtube.com", "linkedin.com", "tumblr.com",
            "answers.yahoo.com", "pinterest.com",
        ]
        for d in t5_domains:
            if d in url_lower:
                return 0.25, "T5"

        # --- T6: Unknown / everything else ---
        return 0.15, "T6"

    def _mock_evidence(self, query: str, domain: str) -> List[Evidence]:
        """
        Fallback mock evidence. In production (GROUNDR_ENV=production) we
        refuse to return synthetic evidence — callers see an empty list and
        the risk engine treats this as no-evidence.
        """
        import os
        if os.getenv("GROUNDR_ENV", "development").lower() == "production":
            return []
        # Dev/test only: a clearly-labelled mock so tests can still exercise
        # the downstream pipeline without a real search key.
        return [
            Evidence(
                type=EvidenceType.INFERENCE,
                source="Internal Analysis (dev-only mock)",
                description=f"No external search APIs configured. Claim '{query[:50]}...' evaluated internally.",
                reliability=1.0,
                source_role=SourceRole.UNVERIFIED,
                verification_tier=EvidenceVerificationTier.T6_UNKNOWN,
                metadata={"source_type": "mock", "domain": domain, "is_mock": True},
            )
        ]


# Singleton
evidence_gatherer = EvidenceGatherer()
