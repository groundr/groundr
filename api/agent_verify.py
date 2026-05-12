"""
Groundr Agent Verification API — Action risk assessment for autonomous AI agents.

The shift from "is this claim true?" to "is this action safe to execute?"
When agents act autonomously, Groundr becomes the mandatory safety layer.

Endpoints:
  POST /agents/verify-action     → Verify if an agent action is safe to execute
  POST /agents/arbitrate         → Arbitrate when multiple agents disagree
  GET  /agents/{agent_id}/trust  → Get an agent's trust profile
  POST /agents/{agent_id}/feedback → Report whether an approved action was correct
"""

from __future__ import annotations

import time
import uuid
from typing import Any, Dict, List, Optional

from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel, Field
from sqlalchemy.orm import Session

from api.auth import validate_api_key
from api.database import ApiKeyRecord, get_db
from src.evidence_gatherer import evidence_gatherer
from src.broker import ModelBroker
from src.agent_trust import (
    AgentTrustRecord,
    get_or_create_agent_trust,
    get_trust_decision,
    update_agent_trust,
)
from src.policy_engine import risk_class_for_domain

router = APIRouter(prefix="/agents", tags=["Agent Verification"])


# ---------------------------------------------------------------------------
# Schemas
# ---------------------------------------------------------------------------

class SupportingClaim(BaseModel):
    """A claim that supports the agent's intended action."""
    claim: str
    confidence: float = Field(ge=0.0, le=1.0)


class VerifyActionRequest(BaseModel):
    """Agent submits an intended action for risk assessment."""
    agent_id: str = Field(description="Unique identifier for the agent")
    intended_action: str = Field(description="What the agent wants to do (e.g., 'refund_customer')")
    action_parameters: Dict[str, Any] = Field(
        default_factory=dict,
        description="Parameters of the action (e.g., amount, customer_id)"
    )
    reasoning: str = Field(description="The agent's reasoning for this action")
    supporting_claims: List[SupportingClaim] = Field(
        default_factory=list,
        description="Claims the agent believes justify this action"
    )
    domain: str = Field(default="general", description="Domain context")


class VerifyActionResponse(BaseModel):
    """Groundr's verdict on whether the action is safe to execute."""
    action_id: str = Field(description="Unique ID for this verification")
    safe_to_execute: bool = Field(description="Can the agent proceed?")
    risk_level: str = Field(description="LOW / MEDIUM / HIGH / CRITICAL")
    recommended_action: str = Field(description="APPROVE / HUMAN_REVIEW / BLOCK")
    confidence_score: float = Field(description="Groundr's confidence in this verdict")
    blocking_reasons: List[str] = Field(default_factory=list)
    verified_claims: List[dict] = Field(default_factory=list)
    unverified_claims: List[str] = Field(default_factory=list)
    agent_trust: dict = Field(default_factory=dict, description="Agent's current trust profile")
    financial_exposure: Optional[float] = Field(default=None, description="Estimated $ at risk")
    latency_ms: int = 0


class ArbitrateRequest(BaseModel):
    """When multiple agents disagree, Groundr arbitrates."""
    agents: List[dict] = Field(description="List of {agent_id, recommendation, reasoning}")
    context: str = Field(description="What decision is being made")
    domain: str = Field(default="general")


class ArbitrateResponse(BaseModel):
    """Groundr's arbitrated decision between disagreeing agents."""
    arbitration_id: str
    winning_recommendation: str
    winning_agent: str
    confidence: float
    reasoning: str
    dissenting_agents: List[dict] = Field(default_factory=list)
    risk_level: str = "MEDIUM"


class AgentTrustProfile(BaseModel):
    """Public trust profile for an agent."""
    agent_id: str
    domain: str
    trust_score: float
    autonomy_level: str
    actions_submitted: int
    actions_approved: int
    actions_blocked: int
    false_approval_rate: float
    created_at: Optional[str] = None


class FeedbackRequest(BaseModel):
    """Report whether an approved action turned out to be correct."""
    action_id: str
    was_correct: bool
    domain: str = "general"
    notes: Optional[str] = None


# ---------------------------------------------------------------------------
# Action Verification
# ---------------------------------------------------------------------------

@router.post("/verify-action", response_model=VerifyActionResponse)
async def verify_action(
    payload: VerifyActionRequest,
    api_key: Optional[ApiKeyRecord] = Depends(validate_api_key),
    db: Session = Depends(get_db),
) -> VerifyActionResponse:
    """
    Verify if an AI agent's intended action is safe to execute.

    Pipeline:
    1. Check agent trust score
    2. Verify each supporting claim via arbitration
    3. Assess financial/domain risk
    4. Return verdict: APPROVE / HUMAN_REVIEW / BLOCK
    """
    start = time.time()
    action_id = f"act_{uuid.uuid4().hex[:12]}"

    # 1. Get domain risk class
    risk_class = risk_class_for_domain(payload.domain)
    risk_level = risk_class.value

    # 2. Check agent trust
    trust_decision = get_trust_decision(db, payload.agent_id, payload.domain, risk_level)

    # 3. Estimate financial exposure
    financial_exposure = None
    amount_keys = {"amount", "value", "price", "cost", "total"}
    for key in amount_keys:
        if key in payload.action_parameters:
            try:
                financial_exposure = float(payload.action_parameters[key])
            except (ValueError, TypeError):
                pass
            break

    # 4. Verify supporting claims
    verified_claims = []
    unverified_claims = []
    blocking_reasons = []
    overall_confidence = 0.0

    for sc in payload.supporting_claims:
        try:
            # Quick evidence check
            evidence = await evidence_gatherer.gather(
                sc.claim, domain=payload.domain, max_sources=2
            )
            if evidence:
                avg_reliability = sum(e.effective_reliability for e in evidence) / len(evidence)
                if avg_reliability >= 0.5:
                    verified_claims.append({
                        "claim": sc.claim,
                        "stated_confidence": sc.confidence,
                        "evidence_reliability": round(avg_reliability, 4),
                        "status": "verified",
                    })
                    overall_confidence += avg_reliability
                else:
                    unverified_claims.append(sc.claim)
                    blocking_reasons.append(
                        f"Claim '{sc.claim[:60]}...' has weak evidence (reliability: {avg_reliability:.2f})"
                    )
            else:
                unverified_claims.append(sc.claim)
                blocking_reasons.append(
                    f"Claim '{sc.claim[:60]}...' could not be verified against external sources"
                )
        except Exception:
            unverified_claims.append(sc.claim)

    if payload.supporting_claims:
        overall_confidence = overall_confidence / len(payload.supporting_claims)
    else:
        overall_confidence = 0.3
        blocking_reasons.append("No supporting claims provided — cannot assess factual basis")

    # 5. Apply financial thresholds
    if financial_exposure is not None:
        if financial_exposure > 10000 and risk_level in ("HIGH", "CRITICAL"):
            blocking_reasons.append(
                f"Financial exposure ${financial_exposure:,.2f} exceeds $10,000 threshold for {risk_level}-risk domain"
            )
        elif financial_exposure > 50000:
            blocking_reasons.append(
                f"Financial exposure ${financial_exposure:,.2f} exceeds $50,000 — mandatory human review"
            )

    # 6. Make final decision
    if trust_decision["autonomy_level"] == "auto_block":
        safe = False
        recommended = "BLOCK"
        blocking_reasons.insert(0, trust_decision["reason"])
    elif blocking_reasons and risk_level in ("HIGH", "CRITICAL"):
        safe = False
        recommended = "BLOCK" if len(blocking_reasons) >= 2 else "HUMAN_REVIEW"
    elif blocking_reasons:
        safe = False
        recommended = "HUMAN_REVIEW"
    elif trust_decision["autonomy_level"] == "auto_approve" and overall_confidence >= 0.7:
        safe = True
        recommended = "APPROVE"
    else:
        safe = False
        recommended = "HUMAN_REVIEW"

    # 7. Update agent trust
    update_agent_trust(db, payload.agent_id, payload.domain, was_approved=safe)

    latency = int((time.time() - start) * 1000)

    return VerifyActionResponse(
        action_id=action_id,
        safe_to_execute=safe,
        risk_level=risk_level,
        recommended_action=recommended,
        confidence_score=round(overall_confidence, 4),
        blocking_reasons=blocking_reasons,
        verified_claims=verified_claims,
        unverified_claims=unverified_claims,
        agent_trust=trust_decision,
        financial_exposure=financial_exposure,
        latency_ms=latency,
    )


# ---------------------------------------------------------------------------
# Multi-Agent Arbitration
# ---------------------------------------------------------------------------

@router.post("/arbitrate", response_model=ArbitrateResponse)
async def arbitrate_agents(
    payload: ArbitrateRequest,
    api_key: Optional[ApiKeyRecord] = Depends(validate_api_key),
    db: Session = Depends(get_db),
) -> ArbitrateResponse:
    """
    When multiple agents disagree on a decision, Groundr arbitrates.
    Uses agent trust scores + evidence grounding to pick the winner.
    """
    if len(payload.agents) < 2:
        raise HTTPException(status_code=400, detail="At least 2 agents required for arbitration")

    arbitration_id = f"arb_{uuid.uuid4().hex[:12]}"

    # Score each agent's recommendation
    scored = []
    for agent_entry in payload.agents:
        agent_id = agent_entry.get("agent_id", "unknown")
        recommendation = agent_entry.get("recommendation", "")
        reasoning = agent_entry.get("reasoning", "")

        # Get trust score
        trust_record = get_or_create_agent_trust(db, agent_id, payload.domain)
        trust_score = trust_record.trust_score or 0.5

        # Quick evidence check on reasoning
        evidence_score = 0.0
        try:
            evidence = await evidence_gatherer.gather(
                reasoning[:200], domain=payload.domain, max_sources=2
            )
            if evidence:
                evidence_score = sum(e.effective_reliability for e in evidence) / len(evidence)
        except Exception:
            pass

        # Combined score: 40% trust + 60% evidence (the Groundr formula)
        combined = (trust_score * 0.4) + (evidence_score * 0.6)

        scored.append({
            "agent_id": agent_id,
            "recommendation": recommendation,
            "reasoning": reasoning,
            "trust_score": trust_score,
            "evidence_score": round(evidence_score, 4),
            "combined_score": round(combined, 4),
        })

    # Pick winner
    scored.sort(key=lambda x: x["combined_score"], reverse=True)
    winner = scored[0]
    dissenters = scored[1:]

    risk_class = risk_class_for_domain(payload.domain)

    return ArbitrateResponse(
        arbitration_id=arbitration_id,
        winning_recommendation=winner["recommendation"],
        winning_agent=winner["agent_id"],
        confidence=winner["combined_score"],
        reasoning=f"Agent '{winner['agent_id']}' has the strongest combination of trust history ({winner['trust_score']:.2f}) and evidence grounding ({winner['evidence_score']:.2f}).",
        dissenting_agents=[
            {
                "agent_id": d["agent_id"],
                "recommendation": d["recommendation"],
                "score": d["combined_score"],
            }
            for d in dissenters
        ],
        risk_level=risk_class.value,
    )


# ---------------------------------------------------------------------------
# Trust Profile & Feedback
# ---------------------------------------------------------------------------

@router.get("/{agent_id}/trust", response_model=List[AgentTrustProfile])
async def get_agent_trust(
    agent_id: str,
    db: Session = Depends(get_db),
) -> List[AgentTrustProfile]:
    """Get an agent's trust profile across all domains."""
    records = (
        db.query(AgentTrustRecord)
        .filter(AgentTrustRecord.agent_id == agent_id)
        .all()
    )

    if not records:
        raise HTTPException(status_code=404, detail=f"No trust records for agent '{agent_id}'")

    return [
        AgentTrustProfile(
            agent_id=r.agent_id,
            domain=r.domain,
            trust_score=round(r.trust_score or 0.5, 4),
            autonomy_level=get_trust_decision(db, r.agent_id, r.domain, "MEDIUM")["autonomy_level"],
            actions_submitted=r.actions_submitted or 0,
            actions_approved=r.actions_approved or 0,
            actions_blocked=r.actions_blocked or 0,
            false_approval_rate=round(
                (r.false_approvals or 0) / max(1, r.actions_submitted or 1), 4
            ),
            created_at=r.created_at.isoformat() if r.created_at else None,
        )
        for r in records
    ]


@router.post("/{agent_id}/feedback")
async def agent_feedback(
    agent_id: str,
    payload: FeedbackRequest,
    db: Session = Depends(get_db),
    api_key: Optional[ApiKeyRecord] = Depends(validate_api_key),
) -> dict:
    """Report whether an approved agent action was correct (feedback loop)."""
    record = update_agent_trust(
        db, agent_id, payload.domain,
        was_approved=True,
        was_correct=payload.was_correct,
    )
    return {
        "agent_id": agent_id,
        "domain": payload.domain,
        "new_trust_score": round(record.trust_score, 4),
        "feedback_recorded": True,
    }
