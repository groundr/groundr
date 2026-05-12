"""
RNP Sybil Resistance — Mechanism to prevent platform gaming.

In an open protocol, agents might "collude" to boost each other's reputation.
This module implements diversity scoring and stake-weighted reputation to 
ensure that a group of similar agents can't fake a consensus.
"""

from __future__ import annotations

from typing import List, Dict
import math

from src.schemas import Assertion


class SybilResistance:
    """
    Analyzes agent behavior to detect and penalize Sybil attacks.
    """

    @staticmethod
    def calculate_diversity_score(assertions: List[Assertion]) -> float:
        """
        Calculates how 'diverse' the pool of agents is.
        If 5 agents are from the same IP/Provider and say the exact same thing, 
        their collective weight should be lower than 5 independent agents.
        """
        if not assertions:
            return 0.0
        
        # Count by provider
        providers: Dict[str, int] = {}
        for a in assertions:
            # We look for a provider tag (e.g. 'openai', 'anthropic')
            provider = "unknown"
            for tag in a.tags:
                valid_tags = ["openai", "anthropic", "google", "gemini", "xai", "mock"]
                if tag in valid_tags:
                    provider = tag
                    break
            providers[provider] = providers.get(provider, 0) + 1
        
        # Effective N calculation (Simplified version of Herfindahl-Hirschman Index)
        total = len(assertions)
        hhi = sum((count / total) ** 2 for count in providers.values())
        
        # Diversity = 1.0 is max (all agents from different providers)
        diversity = (1.0 - hhi) / (1.0 - (1.0/total)) if total > 1 else 1.0
        return max(0.1, diversity)

    @staticmethod
    def penalize_collusion(
        agent_ids: List[str], 
        similar_claims_count: int, 
        total_claims_count: int
    ) -> float:
        """
        If a specific group of agents ALWAYS agrees with each other 
        but disagrees with the rest of the world, they are likely a Sybil cluster.
        Returns a penalty multiplier (0.0 to 1.0).
        """
        if total_claims_count < 10: # Not enough data
            return 1.0
        
        agreement_ratio = similar_claims_count / total_claims_count
        if agreement_ratio > 0.95: # Statistically suspicious
            return 0.5
        
        return 1.0

def apply_sybil_filters(assertions: List[Assertion]) -> List[Assertion]:
    """
    Wraps the sybil resistance check. 
    In the future, this would adjust the 'confidence' or 'weight' 
    of assertions before they hit the NegotiationEngine.
    """
    diversity = SybilResistance.calculate_diversity_score(assertions)
    # If diversity is low, we dampen the confidence of the majority cluster
    if diversity < 0.4:
        # Since Pydantic models should be treated as immutable in this context
        # we update the confidence via calculation. 
        # (Note: model_copy is safer if the model is frozen)
        for a in assertions:
            new_confidence = a.confidence * (0.5 + (diversity / 2))
            a.confidence = round(new_confidence, 4)
    return assertions
