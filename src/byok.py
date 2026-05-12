"""
Groundr BYOK — Bring Your Own Keys.

B2B tenants can attach their own LLM / Brave keys at request time via the
`X-BYOK-*` headers. We never store raw keys; they live only in the request
lifecycle. Each resolved set of credentials carries an origin ("managed"
or "byok") so cost accounting and ledger deltas can route correctly.

Headers supported:
- X-BYOK-OpenAI: <sk-...>
- X-BYOK-Anthropic: <sk-ant-...>
- X-BYOK-Google: <AI...>
- X-BYOK-XAI: <xai-...>
- X-BYOK-Brave: <brave-...>
- X-BYOK-Goggles: <goggles-url-or-id>
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

from fastapi import Request

from .config import settings


@dataclass
class ResolvedKeys:
    origin: str  # "managed" | "byok" | "mixed"
    openai: Optional[str] = None
    anthropic: Optional[str] = None
    google: Optional[str] = None
    xai: Optional[str] = None
    brave: Optional[str] = None
    goggles: Optional[str] = None


def resolve_keys(request: Request) -> ResolvedKeys:
    headers = {k.lower(): v for k, v in request.headers.items()}
    byok_openai = headers.get("x-byok-openai")
    byok_anthropic = headers.get("x-byok-anthropic")
    byok_google = headers.get("x-byok-google")
    byok_xai = headers.get("x-byok-xai")
    byok_brave = headers.get("x-byok-brave")
    byok_goggles = headers.get("x-byok-goggles")

    any_byok = any((byok_openai, byok_anthropic, byok_google, byok_xai, byok_brave))
    all_byok = all((byok_openai, byok_anthropic, byok_google, byok_xai, byok_brave))

    if all_byok:
        origin = "byok"
    elif any_byok:
        origin = "mixed"
    else:
        origin = "managed"

    return ResolvedKeys(
        origin=origin,
        openai=byok_openai or settings.openai_api_key,
        anthropic=byok_anthropic or settings.anthropic_api_key,
        google=byok_google or settings.google_api_key,
        xai=byok_xai or settings.xai_api_key,
        brave=byok_brave or settings.brave_search_api_key,
        goggles=byok_goggles,
    )


__all__ = ["ResolvedKeys", "resolve_keys"]
