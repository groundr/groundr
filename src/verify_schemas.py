"""
Groundr Verify v1 — Frozen Public Contract.

These Pydantic models define the exact shape of Verify v1 requests, atoms,
evidence, and verdicts. Nothing here may change without bumping the
`VERIFY_API_VERSION` major number and releasing a migration note.

This is deliberately separate from `src/schemas.py` (legacy RNP assertion
types) so the v1 contract can be frozen independently while the legacy
`/validate` endpoints continue to operate.
"""

from __future__ import annotations

import uuid
from datetime import datetime, timezone
from enum import Enum
from typing import Any, Optional

from pydantic import BaseModel, ConfigDict, Field

VERIFY_API_VERSION = "v1"
VERIFY_SCHEMA_VERSION = "1.0.0"


# ---------------------------------------------------------------------------
# Enums
# ---------------------------------------------------------------------------

class DomainRiskClass(str, Enum):
    """How much damage a wrong answer in this domain can cause."""
    LOW = "LOW"
    MEDIUM = "MEDIUM"
    HIGH = "HIGH"
    CRITICAL = "CRITICAL"


class VerificationMode(str, Enum):
    """Requested depth — engine may auto-escalate."""
    FAST = "fast"
    BALANCED = "balanced"
    DEEP = "deep"


class AtomType(str, Enum):
    """Kind of claim; drives which specialized verifier runs."""
    FACT = "fact"
    NUMERIC = "numeric"
    TEMPORAL = "temporal"
    CONDITIONAL = "conditional"
    ENTITY = "entity"
    PROCEDURAL = "procedural"


class AtomSensitivity(str, Enum):
    """How carefully this atom must be verified regardless of overall mode."""
    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"
    CRITICAL = "critical"


class AuthorityTier(str, Enum):
    """Source authority tier. Parsed from hostname + curated map."""
    TIER_1 = "tier_1"   # government, peer-reviewed, standards bodies
    TIER_2 = "tier_2"   # major institutions, established media, regulators
    TIER_3 = "tier_3"   # specialist press, industry analysts
    TIER_4 = "tier_4"   # blogs, forums, social
    UNKNOWN = "unknown"


class NLILabel(str, Enum):
    """Relationship between evidence snippet and atom."""
    ENTAILMENT = "entailment"
    CONTRADICTION = "contradiction"
    NEUTRAL = "neutral"


class EvidenceStatus(str, Enum):
    """Atom-level aggregated evidence status."""
    STRONGLY_SUPPORTED = "strongly_supported"
    WEAKLY_SUPPORTED = "weakly_supported"
    CONFLICTING = "conflicting"
    UNSUPPORTED = "unsupported"
    OUTDATED = "outdated"


class RiskLevel(str, Enum):
    LOW = "LOW"
    MEDIUM = "MEDIUM"
    HIGH = "HIGH"
    CRITICAL = "CRITICAL"


class RecommendedAction(str, Enum):
    """Host product is expected to enforce one of these."""
    SHOW = "SHOW"
    SHOW_WITH_WARNING = "SHOW_WITH_WARNING"
    EDIT_SUGGESTED = "EDIT_SUGGESTED"
    HUMAN_REVIEW = "HUMAN_REVIEW"
    BLOCK = "BLOCK"


class FailureModeKind(str, Enum):
    CONSENSUS_WITHOUT_EVIDENCE = "consensus_without_evidence"
    CONTRADICTION_HIGH_AUTHORITY = "contradiction_high_authority"
    INSUFFICIENT_DIVERSITY = "insufficient_diversity"
    OUTDATED_EVIDENCE = "outdated_evidence"
    SEARCH_OUTAGE = "search_outage"
    ATOMIZER_UNSTABLE = "atomizer_unstable"
    FABRICATED_SOURCE = "fabricated_source"
    LOW_CONFIDENCE_NLI = "low_confidence_nli"
    INSUFFICIENT_SOURCES = "insufficient_sources"


# ---------------------------------------------------------------------------
# Request models
# ---------------------------------------------------------------------------

class ModelOutput(BaseModel):
    """One model's draft answer about the user's question."""
    model_config = ConfigDict(protected_namespaces=())

    model: str = Field(..., description="Identifier, e.g. 'gpt-4o', 'claude-3-5-sonnet'")
    provider: Optional[str] = Field(
        default=None,
        description="'openai' | 'anthropic' | 'google' | 'xai' | 'meta' | 'byok:<name>'",
    )
    claim: str = Field(..., description="The free-text answer the model produced")
    confidence: Optional[float] = Field(default=None, ge=0.0, le=1.0)
    cited_sources: list[str] = Field(
        default_factory=list,
        description="Any URLs the model itself cited; will be verified via Brave.",
    )


class VerifyRequest(BaseModel):
    """Input to POST /v1/verify."""
    model_config = ConfigDict(protected_namespaces=())

    query: Optional[str] = Field(
        default=None,
        description="The user's original question; used by the atomizer for context.",
    )
    domain: str = Field(default="general")
    domain_risk_class: Optional[DomainRiskClass] = Field(
        default=None,
        description=(
            "Override for the domain→risk mapping. If omitted, policy engine "
            "derives this from `domain`."
        ),
    )
    outputs: list[ModelOutput] = Field(
        default_factory=list,
        description="Model drafts to arbitrate. If empty, the broker queries models itself.",
    )
    mode: VerificationMode = Field(default=VerificationMode.BALANCED)
    tenant_id: Optional[str] = Field(default=None)
    allow_escalation: bool = Field(
        default=True,
        description="Engine may escalate to a deeper mode on disagreement.",
    )
    policy_overrides: dict[str, Any] = Field(
        default_factory=dict,
        description="Per-tenant policy knobs; applied on top of the frozen matrix.",
    )


# ---------------------------------------------------------------------------
# Atomic claim + evidence
# ---------------------------------------------------------------------------

class AtomicClaim(BaseModel):
    """One verifiable unit extracted from the model answer."""
    id: str = Field(default_factory=lambda: f"a_{uuid.uuid4().hex[:10]}")
    text: str = Field(..., description="Self-contained, decontextualized claim text.")
    type: AtomType = AtomType.FACT
    sensitivity: AtomSensitivity = AtomSensitivity.MEDIUM
    source_models: list[str] = Field(
        default_factory=list,
        description="Models that asserted this atom (directly or via aggregation).",
    )

    # SROM (Subject-Relation-Object-Modifier) breakdown; optional for UI display.
    subject: Optional[str] = None
    relation: Optional[str] = None
    object: Optional[str] = None
    modifier: Optional[str] = None


class EvidenceSnippet(BaseModel):
    """A single supporting or contradicting snippet collected from Brave research."""
    id: str = Field(default_factory=lambda: f"e_{uuid.uuid4().hex[:10]}")
    url: str
    hostname: str
    authority_tier: AuthorityTier = AuthorityTier.UNKNOWN
    diversity_group: str = Field(
        default="unknown",
        description="eTLD+1 or curated ownership group. Used for diversity enforcement.",
    )
    title: str = ""
    snippet: str = ""
    published_at: Optional[datetime] = None
    freshness_days: Optional[int] = None
    relevance: float = Field(default=0.0, ge=0.0, le=1.0)
    nli_label: NLILabel = NLILabel.NEUTRAL
    nli_confidence: float = Field(default=0.0, ge=0.0, le=1.0)
    is_outdated: bool = False
    metadata: dict[str, Any] = Field(default_factory=dict)


class AtomVerdict(BaseModel):
    """Aggregated evidence outcome for a single atom."""
    atom_id: str
    status: EvidenceStatus
    authority_summary: dict[str, int] = Field(
        default_factory=lambda: {"tier_1": 0, "tier_2": 0, "tier_3": 0, "tier_4": 0},
    )
    nli_summary: dict[str, int] = Field(
        default_factory=lambda: {"entailment": 0, "contradiction": 0, "neutral": 0},
    )
    diversity_groups: int = 0
    freshness_ok: bool = True
    notes: list[str] = Field(default_factory=list)


# ---------------------------------------------------------------------------
# Policy + verdict
# ---------------------------------------------------------------------------

class FailureMode(BaseModel):
    kind: FailureModeKind
    description: str
    severity: str = "MEDIUM"
    related_atom_ids: list[str] = Field(default_factory=list)


class PolicyTrace(BaseModel):
    """Exactly which policy version + rules produced this verdict."""
    version: str
    rules_fired: list[str] = Field(default_factory=list)
    domain_risk_class: DomainRiskClass = DomainRiskClass.LOW
    mode_used: VerificationMode = VerificationMode.BALANCED
    escalated: bool = False
    escalation_reason: Optional[str] = None


class UncertaintyBlock(BaseModel):
    """Enforces visible uncertainty — required on every response."""
    disclaimer: str = (
        "Groundr reduces risk by arbitrating AI outputs and checking sources; "
        "it does not guarantee factual truth. Use the recommended action as guidance."
    )
    notes: list[str] = Field(default_factory=list)


class VerifyResponse(BaseModel):
    """Output of POST /v1/verify — the frozen trust verdict."""
    schema_version: str = VERIFY_SCHEMA_VERSION
    run_id: str = Field(default_factory=lambda: f"v_{uuid.uuid4().hex[:12]}")
    created_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))

    safe_to_display: bool = False
    risk_level: RiskLevel = RiskLevel.HIGH
    recommended_action: RecommendedAction = RecommendedAction.HUMAN_REVIEW
    confidence_score: float = Field(default=0.0, ge=0.0, le=1.0)

    consensus_claim: str = ""
    warnings: list[str] = Field(default_factory=list)
    failure_modes: list[FailureMode] = Field(default_factory=list)
    blocked_atoms: list[str] = Field(default_factory=list)
    edit_suggestions: list[dict[str, Any]] = Field(default_factory=list)

    atoms: list[AtomicClaim] = Field(default_factory=list)
    atom_verdicts: list[AtomVerdict] = Field(default_factory=list)
    evidence: list[EvidenceSnippet] = Field(default_factory=list)

    models_used: list[str] = Field(default_factory=list)
    policy: PolicyTrace = Field(default_factory=PolicyTrace)
    uncertainty: UncertaintyBlock = Field(default_factory=UncertaintyBlock)

    atomizer_version: str = ""
    latency_ms: int = 0
    cost_estimate_cents: float = 0.0


__all__ = [
    "VERIFY_API_VERSION",
    "VERIFY_SCHEMA_VERSION",
    "DomainRiskClass",
    "VerificationMode",
    "AtomType",
    "AtomSensitivity",
    "AuthorityTier",
    "NLILabel",
    "EvidenceStatus",
    "RiskLevel",
    "RecommendedAction",
    "FailureModeKind",
    "ModelOutput",
    "VerifyRequest",
    "AtomicClaim",
    "EvidenceSnippet",
    "AtomVerdict",
    "FailureMode",
    "PolicyTrace",
    "UncertaintyBlock",
    "VerifyResponse",
]
