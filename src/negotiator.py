"""
RNP Negotiator — Bridge between ModelBroker and NegotiationEngine.

Connects multi-provider LLM querying to the arbitration pipeline.
"""

import asyncio
from typing import List, Optional

from .rnp_core import NegotiationEngine, Agent
from .broker import ModelBroker, MOCK_PERSONAS
from .schemas import NegotiationResult, NegotiationStrategy, SharedReality


class RNPNegotiator:
    """
    The 'Bridge' that connects the ModelBroker to the NegotiationEngine.
    This is where the 'Arbitration' actually happens.
    """

    def __init__(self, default_strategy: NegotiationStrategy = NegotiationStrategy.MAJORITY_VOTE):
        self.engine = NegotiationEngine(default_strategy=default_strategy)
        self.broker = ModelBroker()

        # Register agents from the broker's agent_map
        for agent_id, provider_name in self.broker.agent_map.items():
            # Try to find matching persona for expertise data
            persona = next(
                (p for p in MOCK_PERSONAS if p["id"] == agent_id), None
            )
            agent = Agent(
                agent_id=agent_id,
                name=persona["name"] if persona else agent_id,
                expertise=persona.get("expertise", {}) if persona else {},
            )
            self.engine.register_agent(agent)

    async def arbitrate(self, query: str, domain: str = "general") -> List[SharedReality]:
        """
        1. Query multiple models via Broker.
        2. Submit their answers as Assertions to the Engine.
        3. Run Negotiation.
        4. Return the 'Shared Reality' (The Consensus).
        """
        # Step 1: Get Assertions from Models
        assertions = await self.broker.query_all(query, domain)

        # Step 2: Clear old engine state for a fresh query
        self.engine.all_assertions = []
        self.engine.conflicts = []
        self.engine.results = []

        # Step 3: Submit new assertions
        for assertion in assertions:
            self.engine.submit_assertion(assertion)

        # Step 4: Run Negotiation (Majority Vote by default for LLM consensus)
        self.engine.negotiate()

        # Step 5: Build and return the final 'reality'
        return self.engine.build_shared_reality(domain=domain)


async def test_negotiator():
    negotiator = RNPNegotiator()
    print(f"--- Querying Consensus for: 'Should I buy Bitcoin?' ---")
    realities = await negotiator.arbitrate("Should I buy Bitcoin?", domain="finance")

    for reality in realities:
        print(f"\n[Domain: {reality.domain}]")
        for res in reality.resolved_claims:
            print(f"Result: {res.merged_claim}")
            print(f"Confidence: {res.resulting_confidence:.2f}")
            print(f"Rationale: {res.rationale}")


if __name__ == "__main__":
    asyncio.run(test_negotiator())
