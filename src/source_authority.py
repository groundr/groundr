"""
Groundr Source Authority + Diversity.

Classifies a URL into an `AuthorityTier` using hostname parsing (eTLD+1),
TLD hints, and a curated authority/ownership map. Also assigns a
`diversity_group` so the policy engine can enforce independent-source
requirements for HIGH and CRITICAL domain risk classes.

Hostnames are parsed without external dependencies by taking the last two
labels (or three for known public suffixes like `.co.uk`, `.gov.uk`). Good
enough for policy enforcement; can be upgraded to the `tldextract` package
later if needed.
"""

from __future__ import annotations

import os
import re
from dataclasses import dataclass
from typing import Optional
from urllib.parse import urlparse

import yaml

from .verify_schemas import AuthorityTier

DEFAULT_AUTHORITY_CONFIG = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
    "config",
    "source_authority.yaml",
)

# Known multi-label public suffixes we want to preserve in eTLD+1 extraction.
_MULTI_SUFFIXES = {
    "co.uk", "ac.uk", "gov.uk", "org.uk", "nhs.uk",
    "co.jp", "or.jp", "ac.jp", "go.jp",
    "com.au", "gov.au", "edu.au",
    "co.za", "gov.za", "ac.za",
    "co.nz", "govt.nz",
    "com.br", "gov.br",
    "com.sg", "edu.sg",
    "co.in", "gov.in",
}


def _etld_plus_one(hostname: str) -> str:
    h = (hostname or "").lower().lstrip(".")
    if not h:
        return ""
    parts = h.split(".")
    if len(parts) <= 2:
        return h
    last_two = ".".join(parts[-2:])
    last_three = ".".join(parts[-3:])
    if last_two in _MULTI_SUFFIXES:
        return last_three
    return last_two


def hostname_from_url(url: str) -> str:
    try:
        parsed = urlparse(url if "://" in url else f"https://{url}")
        return (parsed.hostname or "").lower()
    except Exception:
        return ""


# ---------------------------------------------------------------------------
# Config loader (with safe defaults if yaml file missing)
# ---------------------------------------------------------------------------

_DEFAULT_CONFIG: dict = {
    "tier_1_exact_domains": [
        "europa.eu", "who.int", "un.org", "nih.gov", "cdc.gov", "fda.gov",
        "nasa.gov", "nist.gov", "bis.org", "ecb.europa.eu", "imf.org",
        "worldbank.org", "arxiv.org", "nature.com", "science.org",
        "nejm.org", "thelancet.com", "jamanetwork.com", "ieee.org",
        "acm.org", "wikipedia.org",
    ],
    "tier_1_tld_suffixes": [".gov", ".mil", ".gov.uk", ".gov.au", ".gov.za", ".edu"],
    "tier_2_exact_domains": [
        "bbc.com", "reuters.com", "apnews.com", "ft.com", "bloomberg.com",
        "wsj.com", "nytimes.com", "theguardian.com", "economist.com",
        "npr.org", "dw.com", "aljazeera.com",
    ],
    "tier_3_exact_domains": [
        "techcrunch.com", "arstechnica.com", "wired.com", "theverge.com",
        "gartner.com", "forrester.com",
    ],
    # Sources that must share a diversity_group even if hostnames differ.
    # Maps alias domain → canonical group id.
    "ownership_groups": {
        "cnbc.com": "nbc_universal",
        "nbcnews.com": "nbc_universal",
        "today.com": "nbc_universal",
        "foxbusiness.com": "fox_corp",
        "foxnews.com": "fox_corp",
        "wsj.com": "news_corp",
        "nypost.com": "news_corp",
        "thesun.co.uk": "news_corp",
        "reuters.com": "thomson_reuters",
    },
    # Known wire services whose content is frequently reposted; we collapse
    # them into a single diversity group when detected in URL paths.
    "wire_services": ["reuters.com", "apnews.com", "afp.com"],
}


def _load_config(path: Optional[str] = None) -> dict:
    path = path or DEFAULT_AUTHORITY_CONFIG
    if not path or not os.path.exists(path):
        return _DEFAULT_CONFIG
    try:
        with open(path, "r", encoding="utf-8") as fh:
            loaded = yaml.safe_load(fh) or {}
        merged = dict(_DEFAULT_CONFIG)
        merged.update(loaded)
        return merged
    except Exception:
        return _DEFAULT_CONFIG


_CONFIG = _load_config()


def reload_config(path: Optional[str] = None) -> None:
    global _CONFIG
    _CONFIG = _load_config(path)


# ---------------------------------------------------------------------------
# Tiering
# ---------------------------------------------------------------------------

def classify_authority(url: str) -> AuthorityTier:
    hostname = hostname_from_url(url)
    if not hostname:
        return AuthorityTier.UNKNOWN

    etld = _etld_plus_one(hostname)

    if etld in _CONFIG["tier_1_exact_domains"]:
        return AuthorityTier.TIER_1
    for suffix in _CONFIG["tier_1_tld_suffixes"]:
        if hostname.endswith(suffix):
            return AuthorityTier.TIER_1

    if etld in _CONFIG["tier_2_exact_domains"]:
        return AuthorityTier.TIER_2

    if etld in _CONFIG["tier_3_exact_domains"]:
        return AuthorityTier.TIER_3

    # Heuristic Tier 4: obvious social / blog / UGC hosts.
    if any(
        etld.endswith(x)
        for x in ("medium.com", "substack.com", "blogspot.com", "wordpress.com", "reddit.com",
                  "twitter.com", "x.com", "facebook.com", "tiktok.com", "youtube.com", "quora.com")
    ):
        return AuthorityTier.TIER_4

    return AuthorityTier.UNKNOWN


# ---------------------------------------------------------------------------
# Diversity
# ---------------------------------------------------------------------------

_WIRE_PATH_RE = re.compile(r"/wire[-/]|/syndicated[-/]", re.IGNORECASE)


def assign_diversity_group(url: str, title: str = "", snippet: str = "") -> str:
    """
    Compute a `diversity_group` that collapses same-owner and wire-repost
    sources into one id. Used by the policy engine.
    """
    hostname = hostname_from_url(url)
    if not hostname:
        return "unknown"
    etld = _etld_plus_one(hostname)

    owners: dict[str, str] = _CONFIG.get("ownership_groups", {})
    if etld in owners:
        return f"group:{owners[etld]}"

    # Wire syndication detection: if the content is a wire repost, tag it
    # into the canonical wire-service group regardless of host.
    wires = _CONFIG.get("wire_services", [])
    haystack = f"{url}\n{title}\n{snippet}".lower()
    if _WIRE_PATH_RE.search(haystack) or any(w in haystack for w in wires):
        for w in wires:
            if w in haystack:
                return f"group:wire:{_etld_plus_one(w)}"

    return f"etld:{etld}"


@dataclass
class DiversityReport:
    unique_groups: int
    groups: list[str]
    shared_ownership: bool
    distinct_etld_plus_one: int


def summarize_diversity(
    urls_and_metadata: list[tuple[str, str, str]],
) -> DiversityReport:
    """
    Given a list of (url, title, snippet), compute the diversity report
    used by the policy engine to enforce HIGH/CRITICAL gates.

    `shared_ownership=True` means at least two sources resolve to the same
    curated ownership group.
    """
    groups: list[str] = []
    etlds: set[str] = set()
    ownership_hits: dict[str, int] = {}

    for url, title, snippet in urls_and_metadata:
        grp = assign_diversity_group(url, title, snippet)
        groups.append(grp)
        hostname = hostname_from_url(url)
        if hostname:
            etlds.add(_etld_plus_one(hostname))
        if grp.startswith("group:"):
            ownership_hits[grp] = ownership_hits.get(grp, 0) + 1

    unique = len(set(groups))
    shared = any(count >= 2 for count in ownership_hits.values())
    return DiversityReport(
        unique_groups=unique,
        groups=groups,
        shared_ownership=shared,
        distinct_etld_plus_one=len(etlds),
    )


__all__ = [
    "hostname_from_url",
    "classify_authority",
    "assign_diversity_group",
    "summarize_diversity",
    "DiversityReport",
    "reload_config",
]
