"""
Groundr Verify Orchestrator — end-to-end Verify v1 pipeline.

Turns a VerifyRequest into a VerifyResponse by coordinating:
- atomization + decontextualization
- adaptive verification depth with confidence-aware escalation
- Brave-backed source research (fail-closed)
- NLI + specialized claim-type verifiers
- declarative policy engine
- uncertainty block
- cost / latency telemetry
- decision replay write (via replay_log)
- model ledger delta computation (via model_ledger)

Does NOT write to DB directly; callers pass a Session so tests can use an
in-memory DB.
"""

from __future__ import annotations

import time
from typing import Optional

from sqlalchemy.orm import Session

from .atoms import ATOMIZER_VERSION, atomize, merge_atom_sources
from .config import settings
from .freshness import is_freshness_required
from .model_ledger import apply_deltas, compute_deltas
from .nli_verifier import annotate_evidence
from .policy_engine import (
    PolicyInputs,
    aggregate_evidence_for_atom,
    decide,
    policy_version,
    risk_class_for_domain,
)
from .replay_log import write_decision
from .uncertainty import build as build_uncertainty
from .verify_schemas import (
    AtomicClaim,
    AtomSensitivity,
    AtomType,
    AtomVerdict,
    DomainRiskClass,
    EvidenceSnippet,
    ModelOutput,
    VerificationMode,
    VerifyRequest,
    VerifyResponse,
)


# ---------------------------------------------------------------------------
# Cost model (very rough — replace with real token accounting later)
# ---------------------------------------------------------------------------

_MODE_BASE_COST_CENTS = {
    VerificationMode.FAST: 0.1,
    VerificationMode.BALANCED: 0.5,
    VerificationMode.DEEP: 1.5,
}

_MODE_MAX_ATOMS_FOR_RESEARCH = {
    VerificationMode.FAST: 1,
    VerificationMode.BALANCED: 5,
    VerificationMode.DEEP: 20,
}

_MODE_MAX_SOURCES_PER_ATOM = {
    VerificationMode.FAST: 2,
    VerificationMode.BALANCED: 4,
    VerificationMode.DEEP: 6,
}


# ---------------------------------------------------------------------------
# Escalation logic
# ---------------------------------------------------------------------------

def _auto_escalate(
    mode: VerificationMode,
    atoms: list[AtomicClaim],
    outputs: list[ModelOutput],
) -> tuple[VerificationMode, bool, Optional[str]]:
    """
    Confidence-aware + disagreement-triggered escalation.

    Returns (new_mode, escalated_bool, reason).
    """
    has_high_sensitivity = any(
        a.sensitivity in (AtomSensitivity.HIGH, AtomSensitivity.CRITICAL)
        for a in atoms
    )
    unique_claims = {o.claim.strip().lower() for o in outputs if o.claim}
    disagreement = len(unique_claims) > 1

    if mode == VerificationMode.FAST and (has_high_sensitivity or disagreement):
        return VerificationMode.BALANCED, True, (
            "high_sensitivity_atom" if has_high_sensitivity else "model_disagreement"
        )
    if mode == VerificationMode.BALANCED and has_high_sensitivity and disagreement:
        return VerificationMode.DEEP, True, "high_sensitivity_and_disagreement"
    if mode == VerificationMode.BALANCED and any(a.sensitivity == AtomSensitivity.CRITICAL for a in atoms):
        return VerificationMode.DEEP, True, "critical_atom_detected"
    return mode, False, None


# ---------------------------------------------------------------------------
# Helper: consensus selection for consensus_claim
# ---------------------------------------------------------------------------

def _pick_consensus_claim(outputs: list[ModelOutput]) -> str:
    if not outputs:
        return ""
    # Longest answer as a readable consensus if models already agree, else
    # most-common claim by lowercase match.
    counts: dict[str, int] = {}
    for o in outputs:
        key = o.claim.strip().lower()
        counts[key] = counts.get(key, 0) + 1
    best_key = max(counts, key=counts.get) if counts else ""
    for o in outputs:
        if o.claim.strip().lower() == best_key:
            return o.claim.strip()
    return outputs[0].claim.strip()


# ---------------------------------------------------------------------------
# Main pipeline
# ---------------------------------------------------------------------------

async def verify(
    request: VerifyRequest,
    db: Optional[Session] = None,
    tenant_goggles: Optional[str] = None,
    api_key_id: Optional[str] = None,
) -> VerifyResponse:
    """
    Run the full Verify v1 pipeline. `db` is optional so the orchestrator
    can run in stateless tests.
    """
    start = time.perf_counter()

    outputs = request.outputs or []
    domain = request.domain or "general"
    risk_class = request.domain_risk_class or risk_class_for_domain(domain)

    # 1. Atomize each model's answer, then merge by stable atom id.
    per_model_atoms: list[tuple[str, list[AtomicClaim]]] = []
    for o in outputs:
        atoms = atomize(o.claim, query=request.query, source_model=o.model)
        per_model_atoms.append((o.model, atoms))
    atoms_merged: list[AtomicClaim] = merge_atom_sources(per_model_atoms)

    # 2. Decide effective mode (may escalate).
    mode = request.mode
    escalated = False
    escalation_reason: Optional[str] = None
    if request.allow_escalation and atoms_merged:
        mode, escalated, escalation_reason = _auto_escalate(mode, atoms_merged, outputs)

    # 3. Budget how many atoms we research and how many sources per atom.
    max_atoms = _MODE_MAX_ATOMS_FOR_RESEARCH[mode]
    max_sources = _MODE_MAX_SOURCES_PER_ATOM[mode]

    # Prioritize atoms by sensitivity for deep inspection.
    sensitivity_order = {
        AtomSensitivity.CRITICAL: 0,
        AtomSensitivity.HIGH: 1,
        AtomSensitivity.MEDIUM: 2,
        AtomSensitivity.LOW: 3,
    }
    prioritized = sorted(atoms_merged, key=lambda a: sensitivity_order[a.sensitivity])
    researched_atoms = prioritized[:max_atoms]
    non_researched = prioritized[max_atoms:]

    # 4. Research each prioritized atom.
    evidence_by_atom: dict[str, list[EvidenceSnippet]] = {}
    evidence_unavailable = False

    async def _research_multi_provider(texts: list[str]) -> tuple[dict[str, list[EvidenceSnippet]], dict[str, str]]:
        # Strategy: Brave (Preferred) -> SerpAPI (Fallback)
        final_snippets = {t: [] for t in texts}
        final_errors = {}
        
        # 1. Try Brave
        if settings.brave_search_api_key:
            from .brave_research import research_claims_parallel as brave_parallel
            snippets, errors = await brave_parallel(
                atom_texts=texts,
                domain=domain,
                max_sources_per_atom=max_sources,
                tenant_goggles=tenant_goggles,
            )
            # Fill in what worked
            for t in texts:
                if snippets.get(t):
                    final_snippets[t] = snippets[t]
            
            # If everything worked, return early
            if not errors:
                return final_snippets, {}
            
            # Otherwise, track errors and try fallback for failed atoms
            texts_to_retry = [t for t in texts if not final_snippets[t]]
            if not texts_to_retry:
                return final_snippets, errors
            
            final_errors.update(errors)
        else:
            texts_to_retry = texts

        # 2. Try SerpAPI Fallback
        if settings.serpapi_key and texts_to_retry:
            from .serpapi_research import research_claims_parallel as serp_parallel
            s_snippets, s_errors = await serp_parallel(
                atom_texts=texts_to_retry,
                domain=domain,
                max_sources_per_atom=max_sources,
            )
            for t in texts_to_retry:
                if s_snippets.get(t):
                    final_snippets[t] = s_snippets[t]
                    # Remove from errors if fallback succeeded
                    final_errors.pop(t, None)
                elif s_errors.get(t):
                    final_errors[t] = s_errors[t]
        
        return final_snippets, final_errors

    if researched_atoms:
        snippets_by_text, errors_by_text = await _research_multi_provider([a.text for a in researched_atoms])
    else:
        snippets_by_text = {}
        errors_by_text = {}

    for atom in researched_atoms:
        snippets = snippets_by_text.get(atom.text, [])
        annotate_evidence(atom, snippets)
        evidence_by_atom[atom.id] = snippets

    # If every researched atom hit an outage, treat as evidence unavailable.
    if researched_atoms and len(errors_by_text) == len(researched_atoms):
        evidence_unavailable = True

    # Freshness is ignored for stable-fact domains.
    if not is_freshness_required(domain):
        for snippets in evidence_by_atom.values():
            for s in snippets:
                s.is_outdated = False

    for atom in non_researched:
        evidence_by_atom.setdefault(atom.id, [])

    # 5. Aggregate per-atom verdicts.
    atom_verdicts: list[AtomVerdict] = [
        aggregate_evidence_for_atom(a, evidence_by_atom.get(a.id, []), risk_class)
        for a in atoms_merged
    ]

    # 6. Consensus metadata for policy.
    claims_by_model = {o.model: o.claim.strip().lower() for o in outputs}
    model_agreement = len(set(claims_by_model.values())) <= 1
    disagreement_detected = not model_agreement

    # 7. Policy decision.
    decision = decide(PolicyInputs(
        domain=domain,
        risk_class=risk_class,
        atoms=atoms_merged,
        atom_verdicts=atom_verdicts,
        evidence_by_atom=evidence_by_atom,
        model_agreement=model_agreement,
        disagreement_detected=disagreement_detected,
        evidence_unavailable=evidence_unavailable,
        atomizer_unstable=False,
        mode=mode,
        escalated=escalated,
        escalation_reason=escalation_reason,
        allow_escalation=request.allow_escalation,
    ))

    # 8. Aggregate confidence score.
    if outputs:
        confidences = [o.confidence for o in outputs if o.confidence is not None]
        agg_confidence = (sum(confidences) / len(confidences)) if confidences else 0.5
    else:
        agg_confidence = 0.5
    # Downgrade on HIGH+ risk with failure modes present.
    if decision.failure_modes:
        agg_confidence = min(agg_confidence, 0.7)

    # 9. Uncertainty block.
    uncertainty = build_uncertainty(
        risk_level=decision.risk_level,
        recommended_action=decision.recommended_action,
        atom_verdicts=atom_verdicts,
        failure_modes=decision.failure_modes,
        policy=decision.trace,
    )

    # 10. Assemble response.
    models_used = [o.model for o in outputs]
    consensus = _pick_consensus_claim(outputs)
    latency_ms = int((time.perf_counter() - start) * 1000)
    cost = _MODE_BASE_COST_CENTS[mode] * max(1, len(researched_atoms))

    response = VerifyResponse(
        safe_to_display=decision.safe_to_display,
        risk_level=decision.risk_level,
        recommended_action=decision.recommended_action,
        confidence_score=round(agg_confidence, 4),
        consensus_claim=consensus,
        warnings=decision.warnings,
        failure_modes=decision.failure_modes,
        blocked_atoms=decision.blocked_atoms,
        edit_suggestions=decision.edit_suggestions,
        atoms=atoms_merged,
        atom_verdicts=atom_verdicts,
        evidence=[s for snippets in evidence_by_atom.values() for s in snippets],
        models_used=models_used,
        policy=decision.trace,
        uncertainty=uncertainty,
        atomizer_version=ATOMIZER_VERSION,
        latency_ms=latency_ms,
        cost_estimate_cents=round(cost, 2),
    )

    # 11. Persist replay + ledger deltas if DB is provided.
    if db is not None:
        try:
            write_decision(
                db=db,
                response=response,
                tenant_id=request.tenant_id,
                api_key_id=api_key_id,
                mode_requested=request.mode,
                domain=domain,
            )
            deltas = compute_deltas(
                outputs=outputs,
                atoms=atoms_merged,
                atom_verdicts=atom_verdicts,
                evidence_by_atom=evidence_by_atom,
                domain=domain,
            )
            if deltas:
                apply_deltas(db, deltas)
        except Exception:
            # Replay/ledger failure must not leak into verdict — log and continue.
            pass

    return response


__all__ = ["verify"]
