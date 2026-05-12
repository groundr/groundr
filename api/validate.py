"""
RNP Validate API — The Money Endpoint.

POST /validate       — Client sends multiple AI outputs → RNP arbitrates → risk assessment.
POST /validate/query — Client sends a question → RNP queries models → arbitrated answer.
GET  /validate/health — Provider status and availability.

The response answers: "Can I safely show this AI output to my users?"
"""

from __future__ import annotations

import time
from enum import Enum
from typing import List, Optional

from fastapi import APIRouter, HTTPException, Depends
from pydantic import BaseModel, Field

from src.broker import ModelBroker
from src.disagreement_store import disagreement_store
from src.evidence_gatherer import evidence_gatherer
from src.sybil_resistance import apply_sybil_filters
from src.summarizer import human_summarizer
from src.rnp_core import Agent, NegotiationEngine
from src.schemas import (
    Assertion,
    AgreementType,
    ConflictType,
    Evidence,
    EvidenceType,
    EvidenceVerificationTier,
    SourceRole,
    NegotiationStrategy,
)
from api.database import SessionLocal, ApiKeyRecord
from api.auth import validate_api_key

router = APIRouter(prefix="/validate", tags=["Validation"])


# ---------------------------------------------------------------------------
# Response Schema — Production Grade
# ---------------------------------------------------------------------------

class RiskLevel(str, Enum):
    """How dangerous it is to trust this output."""
    LOW = "LOW"           # High agreement, safe to display
    MEDIUM = "MEDIUM"     # Minor disagreements, review recommended
    HIGH = "HIGH"         # Significant disagreement, human review required
    CRITICAL = "CRITICAL" # Models fundamentally disagree, do NOT display


class DisagreementSignal(BaseModel):
    """A specific point of disagreement between models."""
    model_a: str
    model_b: str
    claim_a: str
    claim_b: str
    similarity: float = Field(description="0.0 = completely different, 1.0 = identical")
    disagreement_type: str = Field(description="direct, partial, temporal, or contextual_variation")


class FailureMode(BaseModel):
    """What could go wrong if you trust this output."""
    mode: str = Field(description="Type of failure: hallucination, outdated, biased, unsupported")
    description: str
    severity: str = Field(description="LOW / MEDIUM / HIGH")


class ModelReliability(BaseModel):
    """Reputation snapshot for a single model agent."""
    agent_id: str
    provider: str
    confidence: float
    reputation: float
    domain_expertise: float


class ValidationResponse(BaseModel):
    """
    The core product response.

    Answers: "Can I safely show this AI output to my users?"
    """
    # --- The Key Answer ---
    answer: Optional[str] = Field(
        default=None,
        description="The atomic, verified answer (e.g. 'Paris'). Blocked if unsafe."
    )
    status: str = Field(
        default="SUCCESS",
        description="Response status: CONFIRMED, SUCCESS, INSUFFICIENT_EVIDENCE, INSUFFICIENT_DATA, UNCERTAIN_FACT, or ERROR"
    )
    safe_to_display: bool = Field(
        description="The bottom line: should you show this to end users?"
    )
    risk_level: RiskLevel = Field(
        description="Overall risk assessment"
    )

    # --- Confidence ---
    confidence_score: float = Field(
        ge=0.0, le=1.0,
        description="Aggregated confidence across all models (0=no confidence, 1=full agreement)"
    )

    # --- Consensus ---
    consensus_claim: str = Field(
        description="The winning assertion after arbitration"
    )
    strategy_used: str = Field(
        description="Resolution strategy: majority_vote, bayesian_update, etc."
    )

    # --- Sources (New) ---
    sources: List[dict] = Field(
        default_factory=list,
        description="External web sources (SerpAPI/Brave) used for grounding"
    )

    # --- Risk Details ---
    disagreement_signals: List[DisagreementSignal] = Field(
        default_factory=list,
        description="Where and why models disagree"
    )
    failure_modes: List[FailureMode] = Field(
        default_factory=list,
        description="What could go wrong if you trust this"
    )

    # --- Model Details ---
    model_reliability: List[ModelReliability] = Field(
        default_factory=list,
        description="Per-model reputation and confidence"
    )

    # --- Human-Readable Summary ---
    verdict: str = Field(
        default="",
        description="One-line human-readable verdict (e.g. '✅ Safe — 3 models agree')"
    )
    explanation: str = Field(
        default="",
        description="Plain-English paragraph explaining the arbitration result"
    )

    # --- Metadata ---
    models_queried: int
    models_agreed: int
    agreement_type: str = Field(
        default="full_agreement",
        description="Nuanced classification: full_agreement, contextual_variation, partial_disagreement, direct_contradiction"
    )
    domain: str
    latency_ms: int = Field(description="Total processing time in milliseconds")
    query: str = ""
    rationale: str = Field(default="", description="Internal reasoning for the final decision")


# ---------------------------------------------------------------------------
# Request Models
# ---------------------------------------------------------------------------

class ValidateRequest(BaseModel):
    """Client sends multiple AI outputs for arbitration."""
    outputs: List[dict] = Field(
        description="List of AI outputs. Each: {\"model\": \"<name>\", \"claim\": \"<text>\", \"confidence\": <0-1>}"
    )
    domain: str = Field(default="general", description="Domain context for expertise weighting")
    strategy: Optional[str] = Field(default="majority_vote", description="Resolution strategy")
    mode: str = Field(default="deep", description="Verification depth: fast or deep")


class QueryRequest(BaseModel):
    """Client sends a question — RNP queries its own models."""
    query: str = Field(description="The question to arbitrate")
    domain: str = Field(default="general", description="Domain for expertise weighting")
    strategy: Optional[str] = Field(default="majority_vote", description="Resolution strategy")
    mode: str = Field(default="deep", description="Verification depth: fast or deep")


class ProviderStatus(BaseModel):
    """Status of available model providers."""
    providers: dict = Field(description="Provider name → count")
    total_agents: int
    active_keys: List[str]


# ---------------------------------------------------------------------------
# Core Arbitration Logic
# ---------------------------------------------------------------------------

def _compute_risk(
    confidence: float,
    num_conflicts: int,
    num_models: int,
    domain: str = "general",
    agreement_type: AgreementType = AgreementType.FULL,
    external_evidence: Optional[List[Evidence]] = None,
) -> tuple[RiskLevel, bool, List[FailureMode], str, str]:
    """
    Determine risk level and failure modes from arbitration results.
    Separates Agreement from Truth Grounding with Role-Aware weighting.

    Returns (risk_level, safe_to_display, failure_modes, status, rationale).
    """
    failure_modes: List[FailureMode] = []
    status = "SUCCESS"
    rationale_parts = []
    disagreement_ratio = num_conflicts / max(num_models, 1)
    evidence = external_evidence or []

    # --- Domain Sensitivity ---
    high_risk_domains = {"health", "medical", "finance", "legal", "personal"}
    is_sensitive = domain.lower() in high_risk_domains

    # --- Authority Check ---
    has_authoritative = any(e.source_role == SourceRole.AUTHORITATIVE for e in evidence)
    has_reference = any(e.source_role == SourceRole.REFERENCE for e in evidence)
    has_only_low_trust = all(e.source_role in (SourceRole.OPINION, SourceRole.UNVERIFIED) for e in evidence) if evidence else False

    # --- Truth Grounding vs Agreement ---
    # Rule: Agreement != Truth. 
    if is_sensitive and not has_authoritative:
        confidence *= 0.5 # Severe penalty for sensitive domains without authoritative proof
        rationale_parts.append("Sensitive domain with no authoritative grounding.")
    elif not evidence:
        confidence *= 0.8
        rationale_parts.append("No external evidence found.")
    elif has_only_low_trust:
        confidence *= 0.65
        rationale_parts.append("Only low-trust sources (Opinion/Unverified) found; grounding considered weak.")

    # --- Status Mapping ---
    if has_authoritative and confidence > 0.85 and num_conflicts == 0:
        status = "CONFIRMED"
        rationale_parts.append("High agreement and authoritative external verification.")
    elif evidence and not has_authoritative:
        status = "INSUFFICIENT_EVIDENCE"
        rationale_parts.append("Evidence found but lacks authoritative weight (Reference/Opinion only).")
    elif num_conflicts > 0:
        status = "UNCERTAIN_FACT"
        rationale_parts.append("Models disagree on details.")
    elif not evidence:
        status = "INSUFFICIENT_EVIDENCE"

    # --- Variation Overrides ---
    if agreement_type in (AgreementType.FULL, AgreementType.CONTEXTUAL, AgreementType.NUMERIC, AgreementType.ATTRIBUTION, AgreementType.DIRECT_FACT, AgreementType.GROUNDED_TRUTH):
        # Full agreement or compatible variations are not inherent risks
        # They only become risky if confidence is low OR domain is sensitive without proof
        if confidence >= 0.75:
            risk = RiskLevel.LOW
            safe = True
            if is_sensitive and not has_authoritative:
                risk = RiskLevel.MEDIUM # Still flag sensitive topics without proof
            return risk, safe, failure_modes, status, " ".join(rationale_parts)
        elif confidence >= 0.4:
            # Special case: Aligned Caution is safe to display even at moderate confidence
            risk = RiskLevel.MEDIUM
            safe = True
            if is_sensitive:
                rationale_parts.append("Aligned caution detected in sensitive domain. Displaying consensus warning.")
            return risk, safe, failure_modes, status, " ".join(rationale_parts)

    # --- Insufficient Data ---
    if num_models < 2:
        status = "INSUFFICIENT_DATA"
        risk = RiskLevel.MEDIUM
        safe = True
        failure_modes.append(FailureMode(
            mode="insufficient_sources",
            description="Only one model response.",
            severity="LOW",
        ))
        return risk, safe, failure_modes, status, "Insufficient model redundancy."

    if confidence < 0.25 or agreement_type == AgreementType.INSUFFICIENT_INFO:
        status = "INSUFFICIENT_DATA"
        risk = RiskLevel.MEDIUM
        safe = True
        return risk, safe, failure_modes, status, "Models were vague."

    # --- Risk Determination ---
    if confidence >= 0.8 and disagreement_ratio <= 0.2 and has_authoritative:
        risk = RiskLevel.LOW
        safe = True
    elif confidence >= 0.6 and disagreement_ratio <= 0.5:
        risk = RiskLevel.MEDIUM
        safe = True
        failure_modes.append(FailureMode(
            mode="partial_disagreement",
            description="Some models expressed different views.",
            severity="MEDIUM",
        ))
    elif confidence >= 0.4:
        risk = RiskLevel.HIGH if is_sensitive else RiskLevel.MEDIUM
        safe = not is_sensitive
        failure_modes.append(FailureMode(
            mode="significant_disagreement",
            description="Models fundamentally disagree.",
            severity="HIGH",
        ))
    else:
        risk = RiskLevel.CRITICAL
        safe = False
        status = "UNCERTAIN_FACT"
        failure_modes.append(FailureMode(
            mode="no_consensus",
            description="No meaningful agreement.",
            severity="HIGH",
        ))

    return risk, safe, failure_modes, status, " ".join(rationale_parts)


def _run_arbitration(
    assertions: List[Assertion],
    domain: str,
    strategy_name: str,
) -> dict:
    """
    Run the full negotiation pipeline and return structured results.
    """
    # Map strategy string to enum
    strategy_map = {
        "majority_vote": NegotiationStrategy.MAJORITY_VOTE,
        "bayesian_update": NegotiationStrategy.BAYESIAN_UPDATE,
        "weighted_consensus": NegotiationStrategy.WEIGHTED_CONSENSUS,
        "highest_confidence": NegotiationStrategy.HIGHEST_CONFIDENCE,
    }
    strategy = strategy_map.get(strategy_name, NegotiationStrategy.MAJORITY_VOTE)

    # Build engine
    engine = NegotiationEngine(default_strategy=strategy)

    # Register agents and submit assertions
    seen_agents = set()
    for a in assertions:
        if a.agent_id not in seen_agents:
            agent = Agent(agent_id=a.agent_id, name=a.agent_id)
            engine.register_agent(agent)
            seen_agents.add(a.agent_id)
        engine.submit_assertion(a)

    # engine.negotiate() internally calls detect_conflicts()

    # Resolve
    engine.negotiate(strategy=strategy)

    # Extract results
    num_conflicts = len(engine.conflicts)
    num_models = len(assertions)

    # Find the winning claim
    winning_claim = ""
    winning_confidence = 0.0
    winning_assertion_id = None
    if engine.results:
        best_result = max(engine.results, key=lambda r: r.resulting_confidence)
        winning_confidence = best_result.resulting_confidence
        winning_assertion_id = best_result.winning_assertion_id
        # Find the winning assertion's claim
        for a in assertions:
            if a.id == best_result.winning_assertion_id:
                winning_claim = a.claim
                break
        if not winning_claim and best_result.merged_claim:
            winning_claim = best_result.merged_claim
    elif assertions:
        # No conflicts = full agreement
        best = max(assertions, key=lambda a: a.confidence)
        winning_claim = best.claim
        winning_confidence = sum(a.confidence for a in assertions) / len(assertions)
        winning_assertion_id = best.id

    # Build disagreement signals
    disagreement_signals = []
    for conflict in engine.conflicts:
        a_assertion = next((a for a in assertions if a.id == conflict.assertion_a_id), None)
        b_assertion = next((a for a in assertions if a.id == conflict.assertion_b_id), None)
        if a_assertion and b_assertion:
            disagreement_signals.append(DisagreementSignal(
                model_a=a_assertion.agent_id,
                model_b=b_assertion.agent_id,
                claim_a=a_assertion.claim,
                claim_b=b_assertion.claim,
                similarity=conflict.similarity_score,
                disagreement_type=conflict.conflict_type.value,
            ))

    # Count agreements: models NOT involved in any conflict
    conflicting_agents = set()
    for c in engine.conflicts:
        a_a = next((a for a in assertions if a.id == c.assertion_a_id), None)
        b_a = next((a for a in assertions if a.id == c.assertion_b_id), None)
        if a_a:
            conflicting_agents.add(a_a.agent_id)
        if b_a:
            conflicting_agents.add(b_a.agent_id)
    models_agreed = num_models - len(conflicting_agents)

    # Model reliability
    model_reliability = []
    for a in assertions:
        agent = engine.agents.get(a.agent_id)
        model_reliability.append(ModelReliability(
            agent_id=a.agent_id,
            provider=next((t for t in a.tags if t != "llm-generated"), a.agent_id),
            confidence=a.confidence,
            reputation=agent.reputation if agent else 0.5,
            domain_expertise=agent.domain_weight(domain) if agent else 0.5,
        ))

    return {
        "winning_claim": winning_claim,
        "winning_confidence": winning_confidence,
        "winning_assertion_id": winning_assertion_id,
        "num_conflicts": num_conflicts,
        "num_models": num_models,
        "models_agreed": models_agreed,
        "disagreement_signals": disagreement_signals,
        "model_reliability": model_reliability,
        "strategy_used": strategy.value,
    }


# ---------------------------------------------------------------------------
# Human-Readable Verdict Generator
# ---------------------------------------------------------------------------

def _generate_verdict(
    safe: bool,
    risk: RiskLevel,
    confidence: float,
    models_queried: int,
    models_agreed: int,
    consensus_claim: str,
    disagreement_signals: list,
    failure_modes: list,
    strategy: str,
    status: str = "SUCCESS",
) -> tuple[str, str]:
    """
    Generate a one-line verdict and a paragraph explanation.
    Returns (verdict, explanation).
    """
    # --- Verdict (one-liner) ---
    if status == "CONFIRMED":
        verdict = f"✅ Verified — high agreement + authoritative sources ({confidence:.0%} confidence)"
    elif status == "INSUFFICIENT_EVIDENCE":
        if confidence > 0.65:
            verdict = f"⚠️ Unverified — consistent but lacks authoritative proof ({confidence:.0%} confidence)"
        else:
            verdict = f"⚠️ Unverified — models agree but lack proof ({confidence:.0%} confidence)"
    elif risk == RiskLevel.LOW:
        verdict = f"✅ Safe — {models_agreed}/{models_queried} models agree ({confidence:.0%} confidence)"
    elif risk == RiskLevel.MEDIUM:
        verdict = f"⚠️ Caution — uncertainty or minor disagreements ({confidence:.0%} confidence)"
    elif risk == RiskLevel.HIGH:
        verdict = f"🚨 Risky — significant disagreement or sensitive domain ({confidence:.0%} confidence)"
    else:
        verdict = f"❌ Unsafe — models fundamentally disagree ({confidence:.0%} confidence)"

    # Override for Insufficient Data
    if status == "INSUFFICIENT_DATA":
        verdict = "❓ Unknown — models provided insufficient data to confirm"

    # --- Explanation (paragraph) ---
    parts = []
    parts.append(
        f"Groundr queried {models_queried} AI model(s) and resolved their responses "
        f"using the '{strategy}' strategy."
    )

    if models_agreed == models_queried:
        parts.append("All models reached full agreement.")
    elif models_agreed > 0:
        parts.append(
            f"{models_agreed} model(s) agreed on the consensus, "
            f"while {models_queried - models_agreed} dissented."
        )
    else:
        parts.append("No models agreed — each provided a different answer.")

    if disagreement_signals:
        top = disagreement_signals[0]
        parts.append(
            f"The most notable disagreement was between {top.model_a} and {top.model_b} "
            f"(similarity: {top.similarity:.0%}, type: {top.disagreement_type})."
        )

    if failure_modes:
        modes = ", ".join(fm.mode.replace("_", " ") for fm in failure_modes)
        parts.append(f"Risk factors detected: {modes}.")

    if safe:
        parts.append("The consensus claim is considered safe to display to end users.")
    else:
        parts.append("This output should NOT be displayed without human review.")

    explanation = " ".join(parts)
    return verdict, explanation


# ---------------------------------------------------------------------------
# Endpoints
# ---------------------------------------------------------------------------

# Shared broker instance (updated to include Gemini)
_broker = ModelBroker()


@router.post("/", response_model=ValidationResponse)
async def validate_outputs(
    payload: ValidateRequest,
    api_key: Optional[ApiKeyRecord] = Depends(validate_api_key),
):
    """
    Validate multiple AI outputs.

    Client sends outputs from their own models — RNP arbitrates and returns risk assessment.
    """
    start = time.time()
    user_id = api_key.user_id if api_key else None
    api_key_id = api_key.organization if api_key else "anonymous"

    if not payload.outputs:
        raise HTTPException(status_code=400, detail="At least one output is required")

    # Convert client outputs to Assertions
    assertions = []
    for i, output in enumerate(payload.outputs):
        model_name = output.get("model", f"model_{i}")
        claim = output.get("claim", "")
        confidence = float(output.get("confidence", 0.5))

        if not claim:
            continue

        # Infer provider from model name for better sybil resistance (Fix)
        inferred_tags = ["client-provided", model_name]
        m_lower = model_name.lower()
        if "gpt" in m_lower or "openai" in m_lower:
            inferred_tags.append("openai")
        elif "claude" in m_lower or "anthropic" in m_lower:
            inferred_tags.append("anthropic")
        elif "gemini" in m_lower or "google" in m_lower:
            inferred_tags.append("google")
        elif "grok" in m_lower or "xai" in m_lower:
            inferred_tags.append("xai")

        assertions.append(Assertion(
            agent_id=model_name,
            domain=payload.domain,
            claim=claim,
            confidence=min(max(confidence, 0.0), 1.0),
            evidence=[Evidence(
                type=EvidenceType.INFERENCE,
                source=model_name,
                description="Client-provided AI output",
                reliability=confidence * 0.8,
                verification_tier=EvidenceVerificationTier.T6_UNKNOWN,
            )],
            tags=inferred_tags,
        ))

    if len(assertions) < 1:
        raise HTTPException(status_code=400, detail="No valid outputs provided")

    # Apply Sybil resistance filters
    assertions = apply_sybil_filters(assertions)

    # Run arbitration
    result = _run_arbitration(assertions, payload.domain, payload.strategy or "majority_vote")

    # --- Knowledge Harmonizer Step ---
    # Detect if ALL conflicts are compatible variations (contextual or numeric)
    agreement_type = AgreementType.FULL
    if result["num_conflicts"] > 0:
        # Check each disagreement signal's type
        compatible_types = {"contextual_variation", "numeric_variation", "multi_attribution", "temporal"}
        all_compatible = all(
            sig.disagreement_type in compatible_types
            for sig in result["disagreement_signals"]
        )
        all_numeric = all(
            sig.disagreement_type == "numeric_variation"
            for sig in result["disagreement_signals"]
        )
        all_contextual = all(
            sig.disagreement_type == "contextual_variation"
            for sig in result["disagreement_signals"]
        )
        all_attribution = all(
            sig.disagreement_type == "multi_attribution"
            for sig in result["disagreement_signals"]
        )
        any_direct = any(
            sig.disagreement_type == "direct"
            for sig in result["disagreement_signals"]
        )

        if all_compatible:
            # Determine the specific agreement type
            if all_numeric:
                agreement_type = AgreementType.NUMERIC
            elif all_contextual:
                agreement_type = AgreementType.CONTEXTUAL
            elif all_attribution:
                agreement_type = AgreementType.ATTRIBUTION
            else:
                agreement_type = AgreementType.NUMERIC

            # Clear disagreement signals for compatible variations
            # We keep the signals in the response but reduce the risk count
            result["num_conflicts"] = 0
            result["models_agreed"] = result["num_models"]
        elif any_direct:
            agreement_type = AgreementType.NONE
        else:
            agreement_type = AgreementType.PARTIAL
    elif result["num_models"] < 2:
        agreement_type = AgreementType.INSUFFICIENT_INFO

    # --- Grounding Step ---
    has_evidence = False
    evidence_weight = 0.0
    external_sources = []
    
    # Derive query from claims early for grounding
    derived_query = "; ".join(
        o.get("claim", "")[:60] for o in payload.outputs[:3] if o.get("claim")
    )

    if result["winning_claim"] and result["winning_confidence"] > 0.0:
        search_query = derived_query if derived_query else result["winning_claim"]
        external_evidence = await evidence_gatherer.gather(
            search_query, domain=payload.domain
        )
        if external_evidence:
            from src.nli_verifier import _baseline_nli
            from src.verify_schemas import NLILabel

            has_evidence = True
            external_sources = [e.model_dump() for e in external_evidence]
            
            supporting_weight = 0.0
            contradicting_weight = 0.0
            
            for e in external_evidence:
                label, _ = _baseline_nli(result["winning_claim"], e.description)
                if e.metadata and e.metadata.get("verdict") == "contradicted":
                    label = NLILabel.CONTRADICTION
                elif e.metadata and e.metadata.get("verdict") == "supported":
                    label = NLILabel.ENTAILMENT
                
                if label == NLILabel.CONTRADICTION:
                    contradicting_weight += e.effective_reliability
                elif label == NLILabel.ENTAILMENT:
                    supporting_weight += e.effective_reliability
                else:
                    claim_l = result["winning_claim"].lower()
                    desc_l = e.description.lower()
                    if "trump" in desc_l and "biden" in claim_l and "biden" not in desc_l:
                        contradicting_weight += e.effective_reliability
                    elif "biden" in desc_l and "trump" in claim_l and "trump" not in desc_l:
                        contradicting_weight += e.effective_reliability
                    else:
                        supporting_weight += e.effective_reliability * 0.5

            total_weight = len(external_evidence)
            net_weight = (supporting_weight - contradicting_weight) / total_weight if total_weight else 0.0
            
            if net_weight < 0:
                result["winning_confidence"] = round(result["winning_confidence"] * 0.3, 4)
                result["evidence_grounding_failed"] = True
                result["contradicted_by_evidence"] = True
            else:
                evidence_weight = sum(e.effective_reliability for e in external_evidence) / len(external_evidence)
                result["winning_confidence"] = round(
                    result["winning_confidence"] * 0.7 + evidence_weight * 0.3, 4
                )
                if evidence_weight < 0.3:
                    result["evidence_grounding_failed"] = True
        else:
            result["evidence_grounding_failed"] = True

    # Compute risk
    risk, safe, failure_modes, status, rationale = _compute_risk(
        result["winning_confidence"],
        result["num_conflicts"],
        result["num_models"],
        domain=payload.domain,
        agreement_type=agreement_type,
        external_evidence=external_evidence,
    )

    if result.get("evidence_grounding_failed"):
        failure_modes.append(FailureMode(
            mode="poor_evidence_grounding",
            description="The consensus claim could not be verified with high-authority external sources.",
            severity="MEDIUM",
        ))

    if result.get("contradicted_by_evidence"):
        failure_modes.append(FailureMode(
            mode="contradicted_by_evidence",
            description="Search results actively contradicted the models' claim.",
            severity="HIGH",
        ))
        safe = False
        risk = RiskLevel.CRITICAL

    # --- Safety Enforcement (Critical) ---
    atomic_answer = result["winning_claim"]
    if not safe:
        atomic_answer = None # Block answer if unsafe
        result["winning_claim"] = "Answer blocked due to high risk or disagreement."
        safety_explanation = "This query involves sensitive topics or high model disagreement. Human review is required."
    else:
        # Extract atomic answer for the new field
        if risk == RiskLevel.LOW:
            try:
                atomic_answer = await _broker.extract_atomic_answer(
                    result["winning_claim"], derived_query
                )
                if len(atomic_answer.split()) <= 3:
                    agreement_type = AgreementType.DIRECT_FACT
            except Exception:
                pass
        safety_explanation = None

    # --- Logging Step (Data Moat) ---
    db = SessionLocal()
    try:
        val_id = disagreement_store.log_validation(
            db,
            query="",
            domain=payload.domain,
            models_queried=result["num_models"],
            confidence_score=result["winning_confidence"],
            risk_level=risk.value,
            safe_to_display=safe,
            latency_ms=int((time.time() - start) * 1000),
            api_key_id=api_key_id,
            user_id=user_id,
        )
        for sig in result["disagreement_signals"]:
            disagreement_store.log_disagreement(
                db,
                validation_id=val_id,
                query="",
                domain=payload.domain,
                model_a_id=sig.model_a,
                model_b_id=sig.model_b,
                claim_a=sig.claim_a,
                claim_b=sig.claim_b,
                similarity_score=sig.similarity,
                disagreement_type=sig.disagreement_type,
                winner_id=result.get("winning_assertion_id"),
            )
    finally:
        db.close()

    latency = int((time.time() - start) * 1000)

    # Generate human-readable verdict
    verdict, technical_explanation = _generate_verdict(
        safe=safe,
        risk=risk,
        confidence=round(result["winning_confidence"], 4),
        models_queried=result["num_models"],
        models_agreed=result["models_agreed"],
        consensus_claim=result["winning_claim"],
        disagreement_signals=result["disagreement_signals"],
        failure_modes=failure_modes,
        strategy=result["strategy_used"],
        status=status,
    )
    if safety_explanation:
        technical_explanation = safety_explanation

    # Generate human-centric summary via LLM
    if safe:
        try:
            human_explanation = await human_summarizer.summarize(
                query=derived_query,
                consensus_claim=result["winning_claim"],
                confidence=round(result["winning_confidence"], 4),
                risk_level=risk.value,
                models_queried=result["num_models"],
                models_agreed=result["models_agreed"],
                safe=safe,
                disagreements=[
                    {"model_a": s.model_a, "model_b": s.model_b, "similarity": s.similarity}
                    for s in result["disagreement_signals"]
                ],
            )
        except Exception:
            human_explanation = technical_explanation  # fallback to technical explanation
    else:
        human_explanation = "The models could not reach a safe consensus on this topic. Please consult an expert."

    return ValidationResponse(
        safe_to_display=safe,
        risk_level=risk,
        answer=atomic_answer,
        status=status,
        confidence_score=round(result["winning_confidence"], 4),
        consensus_claim=result["winning_claim"],
        strategy_used=result["strategy_used"],
        sources=external_sources,
        disagreement_signals=result["disagreement_signals"],
        failure_modes=failure_modes,
        model_reliability=result["model_reliability"],
        verdict=verdict,
        explanation=human_explanation,
        models_queried=result["num_models"],
        models_agreed=result["models_agreed"],
        agreement_type=agreement_type.value,
        domain=payload.domain,
        latency_ms=latency,
        query="; ".join(o.get("claim", "")[:60] for o in payload.outputs[:3] if o.get("claim")),
        rationale=rationale,
    )


@router.post("/query", response_model=ValidationResponse)
async def validate_query(
    payload: QueryRequest,
    api_key: Optional[ApiKeyRecord] = Depends(validate_api_key),
):
    """
    Send a question — RNP queries its own models and returns arbitrated answer.
    """
    start = time.time()
    user_id = api_key.user_id if api_key else None
    api_key_id = api_key.organization if api_key else "anonymous"

    if not payload.query.strip():
        raise HTTPException(status_code=400, detail="Query cannot be empty")

    # --- Fast Path vs Deep Path (Architecture) ---
    min_opinions = 1 if payload.mode == "fast" else 2
    assertions = await _broker.query_all(payload.query, payload.domain, min_opinions=min_opinions)

    # Apply Sybil resistance filters
    assertions = apply_sybil_filters(assertions)

    if not assertions:
        raise HTTPException(
            status_code=503,
            detail="No model providers returned results. Check API key configuration.",
        )

    # --- Time-Sensitive Query Handling (Logic) ---
    time_keywords = {"current", "latest", "today", "now", "2026", "2025"}
    is_time_sensitive = any(kw in payload.query.lower() for kw in time_keywords)

    result = _run_arbitration(assertions, payload.domain, payload.strategy or "majority_vote")

    # If time-sensitive, reduce confidence slightly and flag as temporal if any variation
    if is_time_sensitive:
        result["winning_confidence"] *= 0.9
        if result["num_conflicts"] > 0:
            for sig in result["disagreement_signals"]:
                if sig.disagreement_type == "direct":
                    sig.disagreement_type = "temporal"

    # --- Knowledge Harmonizer Step ---
    # Detect if ALL conflicts are compatible variations (contextual or numeric)
    agreement_type = AgreementType.FULL
    if result["num_conflicts"] > 0:
        # Check each disagreement signal's type
        compatible_types = {"contextual_variation", "numeric_variation", "multi_attribution", "temporal"}
        all_compatible = all(
            sig.disagreement_type in compatible_types
            for sig in result["disagreement_signals"]
        )
        all_numeric = all(
            sig.disagreement_type == "numeric_variation"
            for sig in result["disagreement_signals"]
        )
        all_contextual = all(
            sig.disagreement_type == "contextual_variation"
            for sig in result["disagreement_signals"]
        )
        all_attribution = all(
            sig.disagreement_type == "multi_attribution"
            for sig in result["disagreement_signals"]
        )
        any_direct = any(
            sig.disagreement_type == "direct"
            for sig in result["disagreement_signals"]
        )

        if all_compatible:
            # Determine the specific agreement type
            if all_numeric:
                agreement_type = AgreementType.NUMERIC
            elif all_contextual:
                agreement_type = AgreementType.CONTEXTUAL
            elif all_attribution:
                agreement_type = AgreementType.ATTRIBUTION
            else:
                # Mix of compatible types — pick the most specific
                agreement_type = AgreementType.NUMERIC

            # Merge compatible claims instead of picking a winner
            if len(result["disagreement_signals"]) > 0:
                sig = result["disagreement_signals"][0]
                try:
                    merged_claim = await _broker.merge_claims(
                        sig.claim_a, sig.claim_b, payload.query
                    )
                    result["winning_claim"] = merged_claim
                    result["strategy_used"] = "knowledge_harmonizer"
                    # Boost confidence — models agree, just at different granularity
                    result["winning_confidence"] = max(
                        result["winning_confidence"],
                        sum(a.confidence for a in assertions) / len(assertions) * 1.15
                    )
                    result["winning_confidence"] = min(result["winning_confidence"], 0.98)
                    # Clear disagreement signals — these aren't real disagreements
                    result["disagreement_signals"] = []
                    result["num_conflicts"] = 0
                    result["models_agreed"] = result["num_models"]
                except Exception as e:
                    print(f"Knowledge Harmonizer merge failed: {e}")
                    agreement_type = AgreementType.PARTIAL
        elif any_direct:
            agreement_type = AgreementType.NONE
        else:
            agreement_type = AgreementType.PARTIAL

    # --- Grounding Step (SerpAPI) ---
    has_evidence = False
    evidence_weight = 0.0
    external_sources = []
    if result["winning_claim"] and result["winning_confidence"] > 0.0:
        search_query = payload.query if payload.query else result["winning_claim"]
        external_evidence = await evidence_gatherer.gather(
            search_query, domain=payload.domain
        )
        if external_evidence:
            from src.config import settings
            import httpx

            has_evidence = True
            external_sources = [e.model_dump() for e in external_evidence]
            
            supporting_weight = 0.0
            contradicting_weight = 0.0
            
            for e in external_evidence:
                label = None
                if e.metadata and e.metadata.get("verdict") == "contradicted":
                    label = "CONTRADICTION"
                elif e.metadata and e.metadata.get("verdict") == "supported":
                    label = "ENTAILMENT"
                else:
                    # Use Deep LLM NLI check to prevent temporal hallucination
                    if settings.enable_groq and settings.groq_api_key:
                        try:
                            prompt = f"Does the following evidence support or contradict the claim? Reply exactly with 'SUPPORTED', 'CONTRADICTED', or 'NEUTRAL'.\n\nClaim: '{result['winning_claim']}'\n\nEvidence: '{e.description}'"
                            async with httpx.AsyncClient(timeout=10.0) as client:
                                resp = await client.post(
                                    "https://api.groq.com/openai/v1/chat/completions",
                                    headers={"Authorization": f"Bearer {settings.groq_api_key}"},
                                    json={
                                        "model": "llama-3.3-70b-versatile",
                                        "messages": [{"role": "user", "content": prompt}],
                                        "temperature": 0.1
                                    }
                                )
                                content = resp.json()["choices"][0]["message"]["content"].upper()
                                if "CONTRADICT" in content:
                                    label = "CONTRADICTION"
                                elif "SUPPORT" in content:
                                    label = "ENTAILMENT"
                        except Exception as exc:
                            print(f"LLM NLI check failed: {exc}")
                
                if label == "CONTRADICTION":
                    contradicting_weight += e.effective_reliability
                elif label == "ENTAILMENT":
                    supporting_weight += e.effective_reliability
                else:
                    supporting_weight += e.effective_reliability * 0.5

            total_weight = len(external_evidence)
            net_weight = (supporting_weight - contradicting_weight) / total_weight if total_weight else 0.0
            
            if net_weight < 0:
                result["winning_confidence"] = round(result["winning_confidence"] * 0.3, 4)
                result["evidence_grounding_failed"] = True
                result["contradicted_by_evidence"] = True
                agreement_type = AgreementType.NONE
            else:
                evidence_weight = sum(e.effective_reliability for e in external_evidence) / len(external_evidence)
                result["winning_confidence"] = round(
                    result["winning_confidence"] * 0.7 + evidence_weight * 0.3, 4
                )
                if evidence_weight < 0.3:
                    result["evidence_grounding_failed"] = True
                else:
                    agreement_type = AgreementType.GROUNDED_TRUTH
        else:
            # No evidence found for a factual query = higher risk
            if payload.domain not in {"creative", "opinion"}:
                result["winning_confidence"] *= 0.8
                result["evidence_grounding_failed"] = True

    # Compute risk
    risk, safe, failure_modes, status, rationale = _compute_risk(
        result["winning_confidence"],
        result["num_conflicts"],
        result["num_models"],
        domain=payload.domain,
        agreement_type=agreement_type,
        external_evidence=external_evidence,
    )

    if result.get("evidence_grounding_failed"):
        failure_modes.append(FailureMode(
            mode="poor_evidence_grounding",
            description="The consensus claim could not be verified with high-authority external sources.",
            severity="MEDIUM",
        ))

    if result.get("contradicted_by_evidence"):
        failure_modes.append(FailureMode(
            mode="contradicted_by_evidence",
            description="Search results actively contradicted the models' claim.",
            severity="HIGH",
        ))
        safe = False
        risk = RiskLevel.CRITICAL

    # --- Safety Enforcement (Critical) ---
    atomic_answer = result["winning_claim"]
    if not safe:
        atomic_answer = None # Block answer if unsafe
        result["winning_claim"] = "Answer blocked due to high risk or disagreement."
        technical_explanation = "This query involves sensitive topics or high model disagreement. Human review is required."
    else:
        # Extract atomic answer for the new field
        if risk == RiskLevel.LOW:
            try:
                atomic_answer = await _broker.extract_atomic_answer(
                    result["winning_claim"], payload.query
                )
            except Exception:
                pass
        technical_explanation = None # Will be generated below

    # --- Logging Step (Data Moat) ---
    db = SessionLocal()
    try:
        val_id = disagreement_store.log_validation(
            db,
            query=payload.query,
            domain=payload.domain,
            models_queried=result["num_models"],
            confidence_score=result["winning_confidence"],
            risk_level=risk.value,
            safe_to_display=safe,
            latency_ms=int((time.time() - start) * 1000),
            api_key_id=api_key_id,
            user_id=user_id,
        )
        for sig in result["disagreement_signals"]:
            disagreement_store.log_disagreement(
                db,
                validation_id=val_id,
                query=payload.query,
                domain=payload.domain,
                model_a_id=sig.model_a,
                model_b_id=sig.model_b,
                claim_a=sig.claim_a,
                claim_b=sig.claim_b,
                similarity_score=sig.similarity,
                disagreement_type=sig.disagreement_type,
                winner_id=result.get("winning_assertion_id"),
            )
    finally:
        db.close()

    latency = int((time.time() - start) * 1000)

    # Generate human-readable verdict
    verdict, explanation = _generate_verdict(
        safe=safe,
        risk=risk,
        confidence=round(result["winning_confidence"], 4),
        models_queried=result["num_models"],
        models_agreed=result["models_agreed"],
        consensus_claim=result["winning_claim"],
        disagreement_signals=result["disagreement_signals"],
        failure_modes=failure_modes,
        strategy=result["strategy_used"],
        status=status,
    )
    if technical_explanation:
        explanation = technical_explanation

    # Override verdict for contextual agreement
    if agreement_type == AgreementType.CONTEXTUAL:
        verdict = f"✅ Verified — models agree with complementary perspectives ({round(result['winning_confidence'], 2):.0%} confidence)"

    # Generate human-centric summary via LLM
    if safe:
        try:
            human_explanation = await human_summarizer.summarize(
                query=payload.query,
                consensus_claim=result["winning_claim"],
                confidence=round(result["winning_confidence"], 4),
                risk_level=risk.value,
                models_queried=result["num_models"],
                models_agreed=result["models_agreed"],
                safe=safe,
                disagreements=[
                    {"model_a": s.model_a, "model_b": s.model_b, "similarity": s.similarity}
                    for s in result["disagreement_signals"]
                ],
            )
        except Exception:
            human_explanation = explanation  # fallback to technical explanation
    else:
        human_explanation = "The models could not reach a safe consensus on this topic. Please consult an expert."

    return ValidationResponse(
        safe_to_display=safe,
        risk_level=risk,
        answer=atomic_answer,
        status=status,
        confidence_score=round(result["winning_confidence"], 4),
        consensus_claim=result["winning_claim"],
        strategy_used=result["strategy_used"],
        sources=external_sources,
        disagreement_signals=result["disagreement_signals"],
        failure_modes=failure_modes,
        model_reliability=result["model_reliability"],
        verdict=verdict,
        explanation=human_explanation,
        models_queried=result["num_models"],
        models_agreed=result["models_agreed"],
        agreement_type=agreement_type.value,
        domain=payload.domain,
        latency_ms=latency,
        query=payload.query,
        rationale=rationale,
    )


async def _run_ask_pipeline(
    payload: "QueryRequest",
    api_key: Optional[ApiKeyRecord],
) -> tuple:
    """
    Runs validate_query AND captures assertions + external_evidence
    for the human synthesis step.

    Uses the broker cache so models are NOT re-queried.
    """
    # 1. Run the full arbitration pipeline
    validation_result = await validate_query(payload, api_key)

    # 2. Fetch assertions from cache (broker caches for 5 min)
    assertions = await _broker.query_all(payload.query, payload.domain)

    # 3. Gather external evidence in parallel for synthesis context
    external_evidence: list = []
    if validation_result.consensus_claim:
        external_evidence = await evidence_gatherer.gather(
            validation_result.consensus_claim,
            domain=payload.domain,
        )

    return validation_result, assertions, external_evidence



@router.get("/health", response_model=ProviderStatus)
async def provider_health():
    """Check which model providers are active and available."""
    return ProviderStatus(
        providers=_broker.get_provider_summary(),
        total_agents=len(_broker.get_agent_ids()),
        active_keys=_broker.get_agent_ids(),
    )


# ---------------------------------------------------------------------------
# Clean User-Facing Endpoint — The Product (v2: Truth System)
# ---------------------------------------------------------------------------

class Citation(BaseModel):
    """A traceable source backing a claim."""
    id: str = Field(description="Citation ID, e.g. 'src_1'")
    url: str = Field(description="Source URL")
    title: str = Field(description="Page title or source name")
    trust_tier: str = Field(description="T1 (gov/academic) through T6 (unknown)")
    snippet: str = Field(description="Relevant excerpt from the source")


class AskResponse(BaseModel):
    """Clean, user-friendly response with full evidence traceability."""
    answer: Optional[str] = Field(default=None, description="The verified answer. Blocked if unsafe.")
    status: str = Field(default="SUCCESS", description="CONFIRMED, SUCCESS, INSUFFICIENT_EVIDENCE, INSUFFICIENT_DATA, UNCERTAIN_FACT, or ERROR")
    confidence: str = Field(description="Human-readable confidence: High / Medium / Low / Contextual")
    confidence_score: float = Field(description="Numeric confidence 0.0 - 1.0")
    safe: bool = Field(description="Is this answer safe to display?")
    why: str = Field(description="Plain-English explanation of how we verified this")
    query_type: str = Field(description="factual, opinion, forecast, or procedural")
    citations: List[Citation] = Field(default_factory=list, description="Traceable sources")
    sources: List[dict] = Field(default_factory=list, description="Raw external sources")
    models_used: int = Field(description="Number of AI models that contributed")
    web_sources: int = Field(description="Number of external web sources retrieved")
    agreement: str = Field(description="How models agreed: full, numeric, contextual, etc.")
    disclaimer: Optional[str] = Field(default=None, description="Domain-specific safety warning")
    latency_ms: int = Field(description="Processing time in milliseconds")
    rationale: str = Field(default="", description="Internal reasoning for the final decision")


class VerifyResponse(AskResponse):
    """Extended response for deep arbitration."""
    logical_flaws: List[dict] = Field(default_factory=list, description="List of logical impossibilities found")
    arbitration_trace: List[str] = Field(default_factory=list, description="Log of deep research steps taken")


@router.post("/verify", response_model=VerifyResponse)
async def verify(
    payload: QueryRequest,
    api_key: Optional[ApiKeyRecord] = Depends(validate_api_key),
):
    """
    Deep Truth Arbitration. 
    Same as /ask but adds:
    1. Recursive Search (if conflict found)
    2. Logical Consistency Check (DOB vs PhD)
    3. Multi-hop grounding
    """
    from src.query_classifier import classify_query, QueryType
    from src.domain_rules import get_domain_rule
    from src.evidence_gatherer import evidence_gatherer
    import asyncio

    start = time.time()
    trace = ["Initialization: Deep Verification Pipeline started."]

    # --- Step 1: Classify ---
    classification = await classify_query(payload.query, payload.domain)
    trace.append(f"Classification: Query identified as {classification.query_type.value}.")

    # --- Step 2: Search + Models in Parallel ---
    async def _search():
        return await evidence_gatherer.gather(payload.query, domain=payload.domain, max_sources=8)

    async def _arbitrate():
        return await validate_query(payload, api_key)

    search_evidence, full_result = await asyncio.gather(_search(), _arbitrate())
    trace.append(f"Primary Research: {len(search_evidence)} web sources found. {full_result.models_queried} models queried.")

    # --- Step 3: Logical Consistency Check ---
    assertions = await _broker.query_all(payload.query, payload.domain)
    flaws = await _broker.check_logical_consistency(assertions, search_evidence)
    
    if flaws:
        trace.append(f"Logical Analysis: Found {len(flaws)} potential contradictions.")
        # Trigger RECURSIVE research if flaws found
        for flaw in flaws:
            if flaw.get("severity") == "HIGH":
                trace.append(f"Recursive Search: Deep-diving into flaw: {flaw['flaw'][:50]}...")
                deep_query = f"Fact check: {flaw['reason']}"
                deep_evidence = await evidence_gatherer.gather(deep_query, domain=payload.domain, max_sources=3)
                search_evidence.extend(deep_evidence)
    else:
        trace.append("Logical Analysis: No temporal or biographical impossibilities detected.")

    # --- Step 4: Final Synthesis ---
    # We call the 'ask' logic but we should ideally share the synthesis code.
    # For now, we call 'ask' and update the latency and trace.
    ask_result = await ask(payload, api_key)
    
    # Merge ask results into verify response
    result_data = ask_result.model_dump() if hasattr(ask_result, "model_dump") else ask_result.dict()
    
    # Update latency to reflect the full deep verification time
    result_data["latency_ms"] = int((time.time() - start) * 1000)
    
    return VerifyResponse(
        **result_data,
        logical_flaws=flaws,
        arbitration_trace=trace
    )


@router.post("/ask", response_model=AskResponse)
async def ask(
    payload: QueryRequest,
    api_key: Optional[ApiKeyRecord] = Depends(validate_api_key),
):
    """
    Ask a question — get a verified, citation-backed answer.

    Pipeline:
    1. Classify query (factual / opinion / forecast / procedural)
    2. Search SerpAPI FIRST for ground truth
    3. Query AI models (with search context for factual queries)
    4. Compare model claims against evidence
    5. Synthesize human-like response with citations
    6. Apply domain rules (disclaimers, confidence caps)
    """
    from src.query_classifier import classify_query, QueryType
    from src.domain_rules import get_domain_rule
    from src.evidence_gatherer import EvidenceGatherer
    import asyncio

    start = time.time()

    # --- Step 1: Classify the query (fast, ~200ms) ---
    classification = await classify_query(payload.query, payload.domain)

    # --- Steps 2+3: Search + Models IN PARALLEL ---
    async def _search():
        # Enable grounding for FACTUAL and OPINION queries
        if classification.requires_grounding or classification.query_type in (QueryType.FACTUAL, QueryType.OPINION):
            return await evidence_gatherer.gather(
                payload.query, domain=payload.domain, max_sources=5
            )
        return []

    async def _arbitrate():
        return await validate_query(payload, api_key)

    search_evidence, full_result = await asyncio.gather(
        _search(), _arbitrate()
    )

    # --- Step 4: Get assertions from cache for synthesis ---
    assertions = await _broker.query_all(payload.query, payload.domain)

    # --- Step 5: Build citations from search evidence ---
    citations: List[Citation] = []
    real_web_sources = 0
    from src.broker import _sanitize_text
    for i, ev in enumerate(search_evidence):
        if ev.metadata.get("is_mock"):
            continue
        real_web_sources += 1
        _score, tier = EvidenceGatherer.classify_source(ev.source)
        citations.append(Citation(
            id=f"src_{i+1}",
            url=ev.source,
            title=_sanitize_text(ev.description[:80]) if ev.description else ev.source,
            trust_tier=tier,
            snippet=_sanitize_text(ev.description[:200]) if ev.description else "",
        ))

    # --- Step 6: Apply domain rules ---
    domain_rule = get_domain_rule(payload.domain)
    disclaimer = domain_rule.disclaimer
    
    # Dynamic Confidence Calculation
    # confidence = (agreement_score * 0.4) + (source_support * 0.4) + (classification_weight * 0.2)
    agreement_score = full_result.confidence_score
    source_score = 0.0
    if citations:
        # Average trust tier score
        source_score = sum(EvidenceGatherer.classify_source(c.url)[0] for c in citations) / len(citations)
    
    confidence = (agreement_score * 0.5) + (source_score * 0.5)

    # Check if required tiers are present
    citation_tiers = {c.trust_tier for c in citations}
    has_required_tier = any(t in citation_tiers for t in domain_rule.required_tiers)
    has_banned_tier = any(t in citation_tiers for t in domain_rule.banned_tiers)

    if domain_rule.required_tiers and not has_required_tier and citations:
        # Penalize confidence if no authoritative source found
        confidence = max(0.1, confidence - domain_rule.confidence_penalty_no_authority)

    if not citations or all(ev.metadata.get("is_mock") for ev in search_evidence):
        # Cap confidence if no real grounding
        confidence = min(confidence, domain_rule.max_confidence_without_grounding)

    # Filter out banned-tier citations for sensitive domains
    if has_banned_tier:
        citations = [c for c in citations if c.trust_tier not in domain_rule.banned_tiers]

    # --- Step 7: Adjust for query type (INTELLIGENCE LAYER) ---
    agreement_override = full_result.agreement_type

    if classification.query_type == QueryType.OPINION:
        # Opinions: variation is EXPECTED, not a failure
        agreement_override = "expected_variation"
        # Reframed confidence for opinions: capture of perspectives
        avg_model_confidence = sum(
            a.confidence for a in assertions
        ) / max(len(assertions), 1)
        # For opinions, we weight model coverage more than factual grounding
        confidence = (avg_model_confidence * 0.6) + (source_score * 0.4)
        confidence = max(confidence, 0.65)  # Opinion baseline
        confidence = min(confidence, 0.88)
        disclaimer = disclaimer or "💬 This topic involves subjective perspectives. Multiple viewpoints exist."

    elif classification.query_type == QueryType.FORECAST:
        # Forecasts: models agreeing on direction = directional consensus
        agreement_override = "directional_consensus"
        confidence = min(confidence, 0.45)  # Never "High" for predictions
        disclaimer = disclaimer or "🔮 This is a prediction about the future, not a verified fact."

    # --- Step 7b: Smart safe/unsafe logic ---
    if classification.query_type in (QueryType.OPINION, QueryType.FORECAST):
        safe = True  # Opinions/forecasts are always safe to display with disclaimers
    elif classification.query_type == QueryType.PROCEDURAL:
        safe = True
    else:
        safe = full_result.safe_to_display

    # --- Safety Enforcement (Critical) ---
    if not safe:
        answer = "The models could not reach a safe consensus on this topic. Please consult an expert."
        confidence_label = "Low"
        confidence = 0.0
        status = "UNCERTAIN_FACT"
        rationale = "Answer blocked due to safety concerns or model disagreement."
    else:
        # --- Step 7c: Personal query protection ---
        if payload.domain == "personal" and confidence < 0.6:
            answer = "No reliable information was found for this query. The system cannot verify personal or private information."
            safe = True
            confidence = 0.0
            why = "This query relates to personal information that cannot be verified through public sources."
            agreement_override = "no_data"
            status = "INSUFFICIENT_DATA"

    # --- Step 8: Synthesize human response ---
    if safe and confidence > 0.0:  # Skip synthesis if answer is blocked or personal query was rejected
        answer, why = await _broker.synthesize_human_response(
            query=payload.query,
            assertions=assertions,
            agreement_type=agreement_override,
            consensus_claim=full_result.consensus_claim,
            external_evidence=search_evidence,
        )

    # Add citation references to answer if we have them
    if citations and confidence > 0.0:
        cite_refs = " " + "".join(f"[{c.id}]" for c in citations[:3])
        if cite_refs.strip() not in answer:
            answer = answer.rstrip(".") + cite_refs + "."

    # --- Confidence label ---
    if classification.query_type in (QueryType.OPINION,):
        confidence_label = "Contextual"  # Opinions measure perspective coverage
    elif confidence >= 0.85:
        confidence_label = "High"
    elif confidence >= 0.65:
        confidence_label = "Medium"
    else:
        confidence_label = "Low"

    # Finalize status and rationale from full_result
    status = getattr(full_result, "status", status)
    rationale = getattr(full_result, "rationale", rationale)

    latency = int((time.time() - start) * 1000)

    return AskResponse(
        answer=answer,
        status=status,
        confidence=confidence_label,
        confidence_score=round(confidence, 4),
        safe=safe,
        why=why,
        query_type=classification.query_type.value,
        citations=citations,
        sources=[e.model_dump() for e in search_evidence],
        models_used=full_result.models_queried,
        web_sources=real_web_sources,
        agreement=agreement_override,
        disclaimer=disclaimer,
        latency_ms=latency,
        rationale=rationale,
    )
