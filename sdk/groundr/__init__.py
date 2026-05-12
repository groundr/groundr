"""
Groundr Python SDK — Trust infrastructure for the AI economy.

Usage:
    from groundr import Groundr

    g = Groundr(api_key="rnp_...")

    # Verify a claim
    result = g.verify("The capital of France is Paris")

    # Generate grounded content
    essay = g.generate("Write about quantum computing", format="essay")

    # Gate an agent action
    verdict = g.gate_action(
        agent="billing-bot",
        action="refund",
        amount=500,
        claims=["Refund policy allows 30-day returns"],
        domain="finance"
    )
    if verdict.safe:
        execute_refund()
    else:
        escalate(verdict.blocking_reasons)
"""

from groundr.client import Groundr, GroundrError

__version__ = "0.1.0"
__all__ = ["Groundr", "GroundrError"]
