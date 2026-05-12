#!/usr/bin/env python3
"""
RNP Prototype v2 — Advanced Multi-Agent Negotiation Simulation.

Demonstrates the upgraded Reality Negotiation Protocol by:
1. Creating three agents with different domain expertise and initial reputations.
2. Having them make conflicting assertions using evidence tiers.
3. Simulating temporal decay with explicit expiration times.
4. Running the negotiation engine with MAJORITY_VOTE and BAYESIAN_UPDATE.
5. Printing the resulting Shared Reality and agent reputation changes.
"""

from __future__ import annotations

import json
import logging
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

# Allow running as `python src/prototype.py` from project root
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.schemas import Evidence, EvidenceType, EvidenceVerificationTier, NegotiationStrategy
from src.rnp_core import Agent, NegotiationEngine

# ── Logging ──────────────────────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(name)-6s  %(levelname)-8s  %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger("rnp")


def separator(title: str) -> None:
    print(f"\n{'═' * 70}")
    print(f"  {title}")
    print(f"{'═' * 70}")


def main() -> None:
    # ── 1. Create Agents ─────────────────────────────────────────────
    separator("1 · AGENT CREATION")

    weather_bot = Agent(
        agent_id="agent-weather",
        name="WeatherBot",
        expertise={"weather": 0.9, "air_quality": 0.7},
        reputation=0.8,
    )

    traffic_bot = Agent(
        agent_id="agent-traffic",
        name="TrafficBot",
        expertise={"traffic": 0.95, "weather": 0.3},
        reputation=0.7,
    )

    geo_bot = Agent(
        agent_id="agent-geo",
        name="GeoBot",
        expertise={"weather": 0.4, "air_quality": 0.9},
        reputation=0.6,
    )

    print(f"  Created: {weather_bot}")
    print(f"  Created: {traffic_bot}")
    print(f"  Created: {geo_bot}")

    # ── 2. Make assertions with tiers and expiries ───────────────────
    separator("2 · ASSERTIONS (with Tiers & Expiries)")

    now = datetime.now(timezone.utc)
    short_expiry = now + timedelta(minutes=5)
    long_expiry = now + timedelta(hours=24)

    # Weather Domain — 3-way conflict for Majority Vote
    # -----------------------------------------------
    weather_bot.make_assertion(
        domain="weather",
        claim="Expect heavy thunderstorms with 10mm precipitation",
        confidence=0.9,
        evidence=[
            Evidence(
                type=EvidenceType.EXTERNAL_SOURCE,
                source="nws-live-feed",
                description="Verified Doppler radar data",
                reliability=0.95,
                verification_tier=EvidenceVerificationTier.VERIFIED_SOURCE,
            ),
        ],
        valid_until=long_expiry,
    )

    traffic_bot.make_assertion(
        domain="weather",
        claim="Thunderstorms likely, heavy rain expected",
        confidence=0.6,
        evidence=[
            Evidence(
                type=EvidenceType.INFERENCE,
                source="driver-behavior-model",
                description="Traffic slowing suggests rain preparation",
                reliability=0.5,
                verification_tier=EvidenceVerificationTier.SELF_REPORTED,
            ),
        ],
        valid_until=long_expiry,
    )

    geo_bot.make_assertion(
        domain="weather",
        claim="Mostly dry with light scattered clouds",
        confidence=0.8,
        evidence=[
            Evidence(
                type=EvidenceType.OBSERVATION,
                source="local-ground-sensor",
                description="Ground sensor 04 is currently dry",
                reliability=0.4,
                verification_tier=EvidenceVerificationTier.PEER_REVIEWED,
            ),
        ],
        valid_until=long_expiry,
    )

    # Traffic Domain — Bayesian conflict with temporal decay
    # -----------------------------------------------------
    traffic_bot.make_assertion(
        domain="traffic",
        claim="Highway 101: Total gridlock due to accident",
        confidence=0.98,
        evidence=[
            Evidence(
                type=EvidenceType.OBSERVATION,
                source="cam-101-north",
                description="Live video confirmation of 3-car pileup",
                reliability=0.99,
                verification_tier=EvidenceVerificationTier.VERIFIED_SOURCE,
            ),
        ],
        valid_until=short_expiry, # Expires very soon
    )

    weather_bot.make_assertion(
        domain="traffic",
        claim="Highway 101: Slow traffic but moving",
        confidence=0.4,
        evidence=[
            Evidence(
                type=EvidenceType.INFERENCE,
                source="weather-impact-table",
                description="Light rain usually slows traffic by 15%",
                reliability=0.5,
                verification_tier=EvidenceVerificationTier.SELF_REPORTED,
            ),
        ],
    )

    # ── 3. Run Negotiation ───────────────────────────────────────────
    separator("3 · NEGOTIATION (Majority Vote on Weather)")

    engine = NegotiationEngine()
    engine.register_agent(weather_bot)
    engine.register_agent(traffic_bot)
    engine.register_agent(geo_bot)

    print("\n  [RUNNING MAJORITY VOTE]")
    results_mv = engine.negotiate(strategy=NegotiationStrategy.MAJORITY_VOTE)

    for i, result in enumerate(results_mv, 1):
        print(f"  Result {i}: Winner={result.winning_assertion_id[:8]}... Claim='{result.merged_claim}'")
        print(f"            Rationale: {result.rationale}")

    separator("4 · NEGOTIATION (Bayesian Update on Traffic)")

    # We run another round with Bayesian strategy
    # Note: engine store history, so we'll see new results
    results_bayesian = engine.negotiate(strategy=NegotiationStrategy.BAYESIAN_UPDATE)

    for i, result in enumerate(results_bayesian, 1):
        # We only care about the latest results in the list
        if result.strategy_used == NegotiationStrategy.BAYESIAN_UPDATE:
            print(f"  Result: Winner={result.winning_assertion_id[:8]}... Claim='{result.merged_claim}'")
            print(f"          Rationale: {result.rationale}")

    # ── 5. Build Shared Reality ──────────────────────────────────────
    separator("5 · REPUTATION & REALITY")

    print("\n  [AGENT REPUTATION UPDATES]")
    print(f"  {weather_bot.name}: {weather_bot.reputation:.4f} (Wins: {weather_bot._wins}, Losses: {weather_bot._losses})")
    print(f"  {traffic_bot.name}: {traffic_bot.reputation:.4f} (Wins: {traffic_bot._wins}, Losses: {traffic_bot._losses})")
    print(f"  {geo_bot.name}: {geo_bot.reputation:.4f} (Wins: {geo_bot._wins}, Losses: {geo_bot._losses})")

    separator("6 · JSON EXPORT")

    realities = engine.build_shared_reality()
    export = {
        "agents": [
            {
                "id": a.agent_id,
                "name": a.name,
                "reputation": a.reputation,
                "win_rate": a.win_rate
            } for a in engine.agents.values()
        ],
        "negotiation_results": [r.model_dump(mode="json") for r in engine.results],
        "shared_realities": [sr.model_dump(mode="json") for sr in realities],
        "total_assertions": len(engine.all_assertions),
        "total_conflicts": len(engine.conflicts),
    }

    output_path = Path(__file__).resolve().parent.parent / "output_v2.json"
    output_path.write_text(json.dumps(export, indent=2, default=str))
    print(f"  Exported modern results to: {output_path}")

    print(f"\n{'═' * 70}")
    print("  ✅  Prototype v2 simulation complete!")
    print(f"{'═' * 70}\n")


if __name__ == "__main__":
    main()
