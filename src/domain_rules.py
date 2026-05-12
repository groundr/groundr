"""
RNP Domain Rules — Domain-specific verification requirements.

Each domain has explicit rules for:
  - Which source tiers are required/banned
  - Minimum number of sources needed
  - Disclaimers to attach
  - Confidence penalties for missing authoritative sources
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional


@dataclass
class DomainRule:
    """Verification rules for a specific domain."""
    required_tiers: List[str] = field(default_factory=list)
    banned_tiers: List[str] = field(default_factory=list)
    min_sources: int = 1
    disclaimer: Optional[str] = None
    confidence_penalty_no_authority: float = 0.20  # -20% if no required-tier sources found
    max_confidence_without_grounding: float = 0.60  # Cap confidence if ungrounded


DOMAIN_RULES: Dict[str, DomainRule] = {
    "health": DomainRule(
        required_tiers=["T1", "T2"],
        banned_tiers=["T5", "T6"],
        min_sources=2,
        disclaimer="⚕️ This is not medical advice. Always consult a qualified healthcare provider.",
        confidence_penalty_no_authority=0.25,
        max_confidence_without_grounding=0.50,
    ),
    "finance": DomainRule(
        required_tiers=["T1", "T2"],
        banned_tiers=["T5", "T6"],
        min_sources=2,
        disclaimer="💰 This is not financial advice. Consult a licensed financial advisor.",
        confidence_penalty_no_authority=0.25,
        max_confidence_without_grounding=0.50,
    ),
    "science": DomainRule(
        required_tiers=["T1", "T2", "T3"],
        min_sources=1,
        confidence_penalty_no_authority=0.15,
    ),
    "history": DomainRule(
        required_tiers=["T2", "T3"],
        min_sources=2,
        confidence_penalty_no_authority=0.10,
    ),
    "politics": DomainRule(
        required_tiers=["T1", "T2"],
        min_sources=2,
        disclaimer="🏛️ Political information may be time-sensitive. Verify with official sources.",
        confidence_penalty_no_authority=0.15,
    ),
    "technology": DomainRule(
        required_tiers=["T2", "T3"],
        min_sources=1,
        confidence_penalty_no_authority=0.10,
    ),
    "geography": DomainRule(
        required_tiers=["T1", "T2", "T3"],
        min_sources=1,
        confidence_penalty_no_authority=0.10,
    ),
    "general": DomainRule(
        required_tiers=[],
        min_sources=1,
        confidence_penalty_no_authority=0.05,
    ),
}


def get_domain_rule(domain: str) -> DomainRule:
    """Get rules for a domain, falling back to 'general'."""
    return DOMAIN_RULES.get(domain, DOMAIN_RULES["general"])
