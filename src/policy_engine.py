"""
Groundr Policy Engine — Declarative, versioned trust decisions.

Loads `config/policy.yaml` and turns each verification run into a structured
verdict: `safe_to_display`, `risk_level`, `recommended_action`, list of
`failure_modes`, and the set of `rules_fired` (for replay/audit).

The engine never derives decisions from model outputs directly; model
signals are inputs, the matrix is the authority.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from typing import Optional

import yaml

from .verify_schemas import (
    AtomicClaim,
    AtomSensitivity,
    AtomVerdict,
    AuthorityTier,
    DomainRiskClass,
    EvidenceSnippet,
    EvidenceStatus,
    FailureMode,
    FailureModeKind,
    NLILabel,
    PolicyTrace,
    RecommendedAction,
    RiskLevel,
    VerificationMode,
)
from .source_authority import summarize_diversity


DEFAULT_POLICY_PATH = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
    "config",
    "policy.yaml",
)

_TIER_ORDER = {
    AuthorityTier.TIER_1: 1,
    AuthorityTier.TIER_2: 2,
    AuthorityTier.TIER_3: 3,
    AuthorityTier.TIER_4: 4,
    AuthorityTier.UNKNOWN: 5,
}

_SENSITIVITY_RANK = {
    AtomSensitivity.LOW: 0,
    AtomSensitivity.MEDIUM: 1,
    AtomSensitivity.HIGH: 2,
    AtomSensitivity.CRITICAL: 3,
}

_ACTION_ORDER = [
    RecommendedAction.SHOW,
    RecommendedAction.SHOW_WITH_WARNING,
    RecommendedAction.EDIT_SUGGESTED,
    RecommendedAction.HUMAN_REVIEW,
    RecommendedAction.BLOCK,
]

_RISK_FROM_ACTION = {
    RecommendedAction.SHOW: RiskLevel.LOW,
    RecommendedAction.SHOW_WITH_WARNING: RiskLevel.MEDIUM,
    RecommendedAction.EDIT_SUGGESTED: RiskLevel.HIGH,
    RecommendedAction.HUMAN_REVIEW: RiskLevel.HIGH,
    RecommendedAction.BLOCK: RiskLevel.CRITICAL,
}


def _escalate(current: RecommendedAction, target: RecommendedAction) -> RecommendedAction:
    if _ACTION_ORDER.index(target) > _ACTION_ORDER.index(current):
        return target
    return current


# ---------------------------------------------------------------------------
# Policy loading
# ---------------------------------------------------------------------------

_DEFAULT_POLICY: dict = {
    "version": "1.0.0",
    "domain_risk_class": {
        "general": "LOW",
        "medical": "HIGH",
        "legal": "HIGH",
        "pricing": "HIGH",
        "policy": "HIGH",
        "finance": "HIGH",
        "medication": "CRITICAL",
    },
    "matrix": {
        "LOW": {
            "min_sources_per_atom": 1,
            "min_tier_for_sources": "tier_3",
            "require_nli": False,
            "require_specialized_verifier": False,
            "min_diversity_groups": 1,
            "contradictions_from_tier_1_2_blocks": False,
            "outage_action": "SHOW_WITH_WARNING",
            "default_action_when_supported": "SHOW",
            "default_action_when_weak": "SHOW_WITH_WARNING",
        },
        "MEDIUM": {
            "min_sources_per_atom": 2,
            "min_tier_for_sources": "tier_2",
            "require_nli": True,
            "require_specialized_verifier": True,
            "min_diversity_groups": 1,
            "contradictions_from_tier_1_2_blocks": True,
            "outage_action": "HUMAN_REVIEW",
            "default_action_when_supported": "SHOW_WITH_WARNING",
            "default_action_when_weak": "EDIT_SUGGESTED",
        },
        "HIGH": {
            "min_sources_per_atom": 2,
            "min_tier_for_sources": "tier_2",
            "require_nli": True,
            "require_specialized_verifier": True,
            "min_diversity_groups": 2,
            "contradictions_from_tier_1_2_blocks": True,
            "outage_action": "HUMAN_REVIEW",
            "default_action_when_supported": "SHOW_WITH_WARNING",
            "default_action_when_weak": "EDIT_SUGGESTED",
        },
        "CRITICAL": {
            "min_sources_per_atom": 2,
            "min_tier_for_sources": "tier_1",
            "require_nli": True,
            "require_specialized_verifier": True,
            "min_diversity_groups": 2,
            "require_distinct_ownership": True,
            "contradictions_from_tier_1_2_blocks": True,
            "outage_action": "BLOCK",
            "default_action_when_supported": "HUMAN_REVIEW",
            "default_action_when_weak": "BLOCK",
        },
    },
}


def _load(path: Optional[str] = None) -> dict:
    path = path or DEFAULT_POLICY_PATH
    if not path or not os.path.exists(path):
        return _DEFAULT_POLICY
    try:
        with open(path, "r", encoding="utf-8") as fh:
            loaded = yaml.safe_load(fh) or {}
        # Shallow merge matrix+risk class with defaults.
        merged = dict(_DEFAULT_POLICY)
        if "version" in loaded:
            merged["version"] = loaded["version"]
        if "domain_risk_class" in loaded:
            merged["domain_risk_class"] = {**_DEFAULT_POLICY["domain_risk_class"], **loaded["domain_risk_class"]}
        if "matrix" in loaded:
            merged_matrix: dict = {}
            for k in ("LOW", "MEDIUM", "HIGH", "CRITICAL"):
                default_row = _DEFAULT_POLICY["matrix"][k]
                override_row = loaded["matrix"].get(k, {}) or {}
                merged_matrix[k] = {**default_row, **override_row}
            merged["matrix"] = merged_matrix
        return merged
    except Exception:
        return _DEFAULT_POLICY


_POLICY = _load()


def reload_policy(path: Optional[str] = None) -> None:
    global _POLICY
    _POLICY = _load(path)


def policy_version() -> str:
    return _POLICY.get("version", "0.0.0")


# ---------------------------------------------------------------------------
# Domain mapping
# ---------------------------------------------------------------------------

def risk_class_for_domain(domain: str) -> DomainRiskClass:
    mapping = _POLICY.get("domain_risk_class", {})
    value = mapping.get(domain, "LOW")
    try:
        return DomainRiskClass(value.upper())
    except Exception:
        return DomainRiskClass.LOW


# ---------------------------------------------------------------------------
# Atom-level evidence aggregation
# ---------------------------------------------------------------------------

def aggregate_evidence_for_atom(
    atom: AtomicClaim,
    snippets: list[EvidenceSnippet],
    risk_class: DomainRiskClass,
    policy: Optional[dict] = None,
) -> AtomVerdict:
    policy = policy or _POLICY
    matrix = policy["matrix"][risk_class.value]
    min_tier_label: str = matrix.get("min_tier_for_sources", "tier_3")
    try:
        min_tier = AuthorityTier(min_tier_label)
    except Exception:
        min_tier = AuthorityTier.TIER_3

    authority_summary = {"tier_1": 0, "tier_2": 0, "tier_3": 0, "tier_4": 0}
    nli_summary = {"entailment": 0, "contradiction": 0, "neutral": 0}
    tier_1_2_contradictions = 0
    qualifying_sources = 0

    for s in snippets:
        if s.authority_tier == AuthorityTier.TIER_1:
            authority_summary["tier_1"] += 1
        elif s.authority_tier == AuthorityTier.TIER_2:
            authority_summary["tier_2"] += 1
        elif s.authority_tier == AuthorityTier.TIER_3:
            authority_summary["tier_3"] += 1
        elif s.authority_tier == AuthorityTier.TIER_4:
            authority_summary["tier_4"] += 1

        if _TIER_ORDER[s.authority_tier] <= _TIER_ORDER[min_tier]:
            qualifying_sources += 1

        if s.nli_label == NLILabel.ENTAILMENT:
            nli_summary["entailment"] += 1
        elif s.nli_label == NLILabel.CONTRADICTION:
            nli_summary["contradiction"] += 1
            if _TIER_ORDER[s.authority_tier] <= _TIER_ORDER[AuthorityTier.TIER_2]:
                tier_1_2_contradictions += 1
        else:
            nli_summary["neutral"] += 1

    diversity = summarize_diversity([(s.url, s.title, s.snippet) for s in snippets])
    freshness_ok = not any(s.is_outdated for s in snippets)

    # Determine status
    status = EvidenceStatus.UNSUPPORTED
    notes: list[str] = []

    if tier_1_2_contradictions > 0:
        status = EvidenceStatus.CONFLICTING
        notes.append(f"{tier_1_2_contradictions} high-authority contradiction(s)")
    elif any(s.is_outdated for s in snippets) and nli_summary["entailment"] > 0:
        status = EvidenceStatus.OUTDATED
        notes.append("supporting evidence is outdated for this domain")
    elif (
        nli_summary["entailment"] >= 2
        and (authority_summary["tier_1"] + authority_summary["tier_2"]) >= 2
    ):
        status = EvidenceStatus.STRONGLY_SUPPORTED
    elif nli_summary["entailment"] >= 1 and qualifying_sources >= 1:
        status = EvidenceStatus.WEAKLY_SUPPORTED
    elif nli_summary["entailment"] >= 1:
        status = EvidenceStatus.WEAKLY_SUPPORTED
    else:
        status = EvidenceStatus.UNSUPPORTED

    return AtomVerdict(
        atom_id=atom.id,
        status=status,
        authority_summary=authority_summary,
        nli_summary=nli_summary,
        diversity_groups=diversity.unique_groups,
        freshness_ok=freshness_ok,
        notes=notes,
    )


# ---------------------------------------------------------------------------
# Full verdict assembly
# ---------------------------------------------------------------------------

@dataclass
class PolicyInputs:
    domain: str
    risk_class: Optional[DomainRiskClass] = None
    atoms: list[AtomicClaim] = field(default_factory=list)
    atom_verdicts: list[AtomVerdict] = field(default_factory=list)
    evidence_by_atom: dict[str, list[EvidenceSnippet]] = field(default_factory=dict)
    model_agreement: bool = True
    disagreement_detected: bool = False
    evidence_unavailable: bool = False
    atomizer_unstable: bool = False
    mode: VerificationMode = VerificationMode.BALANCED
    escalated: bool = False
    escalation_reason: Optional[str] = None
    allow_escalation: bool = True


@dataclass
class PolicyDecision:
    safe_to_display: bool
    risk_level: RiskLevel
    recommended_action: RecommendedAction
    failure_modes: list[FailureMode]
    warnings: list[str]
    blocked_atoms: list[str]
    edit_suggestions: list[dict]
    trace: PolicyTrace


def decide(inputs: PolicyInputs) -> PolicyDecision:
    """
    Apply the matrix + named rules to build a final decision.
    Never short-circuits; all applicable rules fire so the replay log
    contains the full reasoning trail.
    """
    risk_class = inputs.risk_class or risk_class_for_domain(inputs.domain)
    matrix = _POLICY["matrix"][risk_class.value]
    rules_fired: list[str] = []
    failure_modes: list[FailureMode] = []
    warnings: list[str] = []
    blocked_atoms: list[str] = []
    edit_suggestions: list[dict] = []

    action = RecommendedAction(matrix["default_action_when_supported"])

    # Search outage is the highest-priority gate.
    if inputs.evidence_unavailable:
        rules_fired.append("evidence.search_outage")
        action = _escalate(action, RecommendedAction(matrix["outage_action"]))
        failure_modes.append(FailureMode(
            kind=FailureModeKind.SEARCH_OUTAGE,
            description="External evidence could not be retrieved; policy applied fail-safe action.",
            severity="HIGH",
        ))

    if inputs.atomizer_unstable:
        rules_fired.append("atomizer.unstable")
        action = _escalate(action, RecommendedAction.HUMAN_REVIEW)
        failure_modes.append(FailureMode(
            kind=FailureModeKind.ATOMIZER_UNSTABLE,
            description="Atomizer produced unstable output on this input.",
            severity="HIGH",
        ))

    # Per-atom gates
    for atom, verdict in zip(inputs.atoms, inputs.atom_verdicts):
        evidence = inputs.evidence_by_atom.get(atom.id, [])

        if verdict.status == EvidenceStatus.CONFLICTING and matrix.get("contradictions_from_tier_1_2_blocks", False):
            rules_fired.append("evidence.contradiction_high_authority")
            failure_modes.append(FailureMode(
                kind=FailureModeKind.CONTRADICTION_HIGH_AUTHORITY,
                description=f"High-authority contradiction on atom {atom.id}.",
                severity="HIGH",
                related_atom_ids=[atom.id],
            ))
            blocked_atoms.append(atom.id)
            edit_suggestions.append({
                "atom_id": atom.id,
                "suggestion": "Revise or remove this claim; authoritative sources disagree.",
            })
            action = _escalate(action, RecommendedAction.EDIT_SUGGESTED)

        if len(evidence) < int(matrix["min_sources_per_atom"]):
            rules_fired.append("evidence.insufficient_sources")
            failure_modes.append(FailureMode(
                kind=FailureModeKind.INSUFFICIENT_SOURCES,
                description=f"Atom {atom.id} has {len(evidence)} sources; policy requires {matrix['min_sources_per_atom']}.",
                severity="MEDIUM",
                related_atom_ids=[atom.id],
            ))
            action = _escalate(action, RecommendedAction(matrix["default_action_when_weak"]))

        if len(evidence) == 0 and inputs.model_agreement:
            rules_fired.append("evidence.consensus_without_evidence")
            failure_modes.append(FailureMode(
                kind=FailureModeKind.CONSENSUS_WITHOUT_EVIDENCE,
                description=f"Models agree on atom {atom.id} but external evidence is missing.",
                severity="HIGH" if risk_class in (DomainRiskClass.HIGH, DomainRiskClass.CRITICAL) else "MEDIUM",
                related_atom_ids=[atom.id],
            ))
            # LOW-risk stable-fact domains must not be auto-escalated to HUMAN_REVIEW
            # just because we have no Brave evidence; that is the over-blocking case.
            if risk_class == DomainRiskClass.LOW:
                action = _escalate(action, RecommendedAction(matrix["default_action_when_weak"]))
            else:
                action = _escalate(action, RecommendedAction.HUMAN_REVIEW)

        if verdict.diversity_groups < int(matrix["min_diversity_groups"]):
            rules_fired.append("evidence.insufficient_diversity")
            failure_modes.append(FailureMode(
                kind=FailureModeKind.INSUFFICIENT_DIVERSITY,
                description=f"Atom {atom.id} has {verdict.diversity_groups} diversity group(s); policy requires {matrix['min_diversity_groups']}.",
                severity="MEDIUM",
                related_atom_ids=[atom.id],
            ))
            action = _escalate(action, RecommendedAction(matrix["default_action_when_weak"]))

        if matrix.get("require_distinct_ownership"):
            diversity = summarize_diversity([(s.url, s.title, s.snippet) for s in evidence])
            if diversity.shared_ownership:
                rules_fired.append("evidence.shared_ownership")
                failure_modes.append(FailureMode(
                    kind=FailureModeKind.INSUFFICIENT_DIVERSITY,
                    description=f"Atom {atom.id} has sources with shared ownership; CRITICAL requires distinct ownership groups.",
                    severity="HIGH",
                    related_atom_ids=[atom.id],
                ))
                action = _escalate(action, RecommendedAction.HUMAN_REVIEW)

        if verdict.status == EvidenceStatus.OUTDATED:
            rules_fired.append("evidence.outdated")
            failure_modes.append(FailureMode(
                kind=FailureModeKind.OUTDATED_EVIDENCE,
                description=f"Atom {atom.id} is supported only by outdated evidence for this domain.",
                severity="MEDIUM",
                related_atom_ids=[atom.id],
            ))
            action = _escalate(action, RecommendedAction(matrix["default_action_when_weak"]))

        if verdict.status == EvidenceStatus.UNSUPPORTED and risk_class in (DomainRiskClass.HIGH, DomainRiskClass.CRITICAL):
            action = _escalate(action, RecommendedAction.EDIT_SUGGESTED)
            warnings.append(f"Atom {atom.id} is unsupported in a {risk_class.value}-risk domain.")

    # Sensitivity escalation (mode-level)
    max_sensitivity = max(
        (_SENSITIVITY_RANK[a.sensitivity] for a in inputs.atoms),
        default=0,
    )
    if max_sensitivity >= _SENSITIVITY_RANK[AtomSensitivity.HIGH] and inputs.mode != VerificationMode.DEEP:
        rules_fired.append("atom.sensitivity_escalation")

    if inputs.disagreement_detected and inputs.allow_escalation:
        rules_fired.append("disagreement.escalate")

    # Deduplicate rules_fired while preserving order.
    seen: set[str] = set()
    deduped: list[str] = []
    for r in rules_fired:
        if r not in seen:
            seen.add(r)
            deduped.append(r)

    safe = action in (RecommendedAction.SHOW, RecommendedAction.SHOW_WITH_WARNING)
    risk = _RISK_FROM_ACTION[action]
    trace = PolicyTrace(
        version=policy_version(),
        rules_fired=deduped,
        domain_risk_class=risk_class,
        mode_used=inputs.mode,
        escalated=inputs.escalated,
        escalation_reason=inputs.escalation_reason,
    )

    return PolicyDecision(
        safe_to_display=safe,
        risk_level=risk,
        recommended_action=action,
        failure_modes=failure_modes,
        warnings=warnings,
        blocked_atoms=blocked_atoms,
        edit_suggestions=edit_suggestions,
        trace=trace,
    )


__all__ = [
    "PolicyInputs",
    "PolicyDecision",
    "aggregate_evidence_for_atom",
    "decide",
    "risk_class_for_domain",
    "policy_version",
    "reload_policy",
]
