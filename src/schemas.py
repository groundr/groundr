"""
RNP Schemas — Pydantic models for Assertions, Evidence, and Negotiation Results.

These models define the structured format that all agents must use to
communicate beliefs about reality within the Reality Negotiation Protocol.
"""

from __future__ import annotations

import uuid
from datetime import datetime, timezone
from enum import Enum
from typing import Optional

from pydantic import BaseModel, Field, field_validator


# ---------------------------------------------------------------------------
# Enums
# ---------------------------------------------------------------------------

class AssertionStatus(str, Enum):
    """Lifecycle status of an assertion."""
    PENDING = "pending"
    ACCEPTED = "accepted"
    CONTESTED = "contested"
    REJECTED = "rejected"
    SUPERSEDED = "superseded"


class EvidenceType(str, Enum):
    """Classification of evidence backing an assertion."""
    OBSERVATION = "observation"       # Direct sensor or measurement data
    INFERENCE = "inference"           # Derived from reasoning over other data
    EXTERNAL_SOURCE = "external"      # From a third-party API, database, etc.
    CONSENSUS = "consensus"           # Agreed upon by multiple agents previously
    HISTORICAL = "historical"         # Based on past assertion history


class EvidenceVerificationTier(str, Enum):
    """The authority level of an evidence source."""
    T1_PRIMARY = "T1"         # Gov, Official Registries, Academic Journals
    T2_AUTHORITATIVE = "T2"  # Major News, Official Org sites
    T3_REFERENCE = "T3"     # Wikipedia, Curated Encyclopedias
    T4_SECONDARY = "T4"      # Niche blogs, industry analysis
    T5_COMMUNITY = "T5"      # Reddit, StackOverflow, Quora
    T6_UNKNOWN = "T6"        # Personal sites, Weebly, random forums


class SourceRole(str, Enum):
    """The functional role of a source in the verification pipeline."""
    AUTHORITATIVE = "authoritative"  # Can confirm a fact as truth
    REFERENCE = "reference"          # Provides context/summary but not final proof
    OPINION = "opinion"              # Subjective perspective
    UNVERIFIED = "unverified"        # Low-trust or unknown origin


# Tier weight multipliers — authoritative evidence counts more
TIER_WEIGHTS: dict[EvidenceVerificationTier, float] = {
    EvidenceVerificationTier.T1_PRIMARY: 1.0,
    EvidenceVerificationTier.T2_AUTHORITATIVE: 0.9,
    EvidenceVerificationTier.T3_REFERENCE: 0.7,
    EvidenceVerificationTier.T4_SECONDARY: 0.4,
    EvidenceVerificationTier.T5_COMMUNITY: 0.2,
    EvidenceVerificationTier.T6_UNKNOWN: 0.1,
}


class ConflictType(str, Enum):
    """How two assertions relate when they differ."""
    DIRECT = "direct"                 # Mutually exclusive claims
    PARTIAL = "partial"               # Overlapping but not fully contradictory
    TEMPORAL = "temporal"             # Same claim, different time validity
    CONTEXTUAL_VARIATION = "contextual_variation"  # Same core fact, different scope/granularity
    NUMERIC_VARIATION = "numeric_variation"  # Same number expressed differently or minor statistical spread
    MULTI_ATTRIBUTION = "multi_attribution"  # Same event/invention, different contributors emphasized


class NegotiationStrategy(str, Enum):
    """Algorithm used to resolve a conflict."""
    BAYESIAN_UPDATE = "bayesian_update"
    WEIGHTED_CONSENSUS = "weighted_consensus"
    MAJORITY_VOTE = "majority_vote"
    HIGHEST_CONFIDENCE = "highest_confidence"
    KNOWLEDGE_HARMONIZER = "knowledge_harmonizer"


class SystemStatus(str, Enum):
    """Execution status and truth grounding result."""
    CONFIRMED = "CONFIRMED"                      # High agreement + High evidence
    SUCCESS = "SUCCESS"                          # General successful execution
    INSUFFICIENT_EVIDENCE = "INSUFFICIENT_EVIDENCE" # Models agree but no web proof
    INSUFFICIENT_DATA = "INSUFFICIENT_DATA"      # Models don't know or are vague
    UNCERTAIN_FACT = "UNCERTAIN_FACT"            # Models disagree or evidence is mixed
    ERROR = "ERROR"                              # System or provider failure


class AgreementType(str, Enum):
    """Nuanced classification of how models relate to each other."""
    FULL = "full_agreement"                    # All models say the same thing
    CONTEXTUAL = "contextual_variation"        # Same core fact, different scope/granularity
    NUMERIC = "numeric_variation"              # Same number, different precision/year
    ATTRIBUTION = "multi_attribution"           # Same event, different contributors emphasized
    EXPECTED_VARIATION = "expected_variation"   # Opinion/subjective — models vary as expected
    DIRECTIONAL_CONSENSUS = "directional_consensus"  # Forecast — models agree on direction
    PARTIAL = "partial_disagreement"           # Models partially conflict
    NONE = "direct_contradiction"              # Models give mutually exclusive answers
    CONFIDENCE_GAP = "confidence_gap"          # Models agree but have very low confidence
    INSUFFICIENT_INFO = "insufficient_info"    # Models are too vague or skip the question
    DIRECT_FACT = "direct_fact"                # All models agree on a simple atomic fact
    GROUNDED_TRUTH = "grounded_truth"          # Models agree AND external evidence confirms


# ---------------------------------------------------------------------------
# Evidence
# ---------------------------------------------------------------------------

class Evidence(BaseModel):
    """A single piece of evidence supporting an assertion."""
    id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    type: EvidenceType
    source: str = Field(
        ...,
        description="Origin of the evidence (URL, sensor ID, model name, etc.)"
    )
    description: str
    reliability: float = Field(
        ...,
        ge=0.0,
        le=1.0,
        description="Reliability score of this evidence source (0 = untrusted, 1 = fully trusted)"
    )
    verification_tier: EvidenceVerificationTier = Field(
        default=EvidenceVerificationTier.T6_UNKNOWN,
        description="Trust tier — T1-T6 ranking"
    )
    source_role: SourceRole = Field(
        default=SourceRole.UNVERIFIED,
        description="Role: authoritative, reference, etc."
    )
    is_truth_anchor: bool = Field(
        default=False,
        description="If True, this evidence is from an authoritative ground-truth source"
    )
    timestamp: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    metadata: dict = Field(default_factory=dict)

    @property
    def effective_reliability(self) -> float:
        """Reliability adjusted by verification tier weight and truth-anchor bonus."""
        tier_weight = TIER_WEIGHTS.get(self.verification_tier, 0.5)
        base = self.reliability * tier_weight
        if self.is_truth_anchor:
            base = min(1.0, base * 1.5)  # 50% bonus for ground-truth sources
        return round(base, 4)


# ---------------------------------------------------------------------------
# Assertion
# ---------------------------------------------------------------------------

class Assertion(BaseModel):
    """
    A structured claim about reality submitted by an agent.

    Every assertion carries a confidence score, supporting evidence,
    and a domain tag so the negotiation engine can match and compare
    related claims.
    """
    id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    agent_id: str = Field(..., description="ID of the agent making the claim")
    domain: str = Field(
        ...,
        description="Topic domain (e.g. 'weather', 'traffic', 'stock_price')"
    )
    claim: str = Field(..., description="The actual assertion text")
    confidence: float = Field(
        ...,
        ge=0.0,
        le=1.0,
        description="Agent's confidence in this claim (0–1)"
    )
    evidence: list[Evidence] = Field(default_factory=list)
    status: AssertionStatus = Field(default=AssertionStatus.PENDING)
    timestamp: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    valid_until: Optional[datetime] = Field(
        default=None,
        description="Expiry time — confidence decays after this point"
    )
    supersedes: Optional[str] = Field(
        default=None,
        description="ID of a previous assertion this one replaces"
    )
    tags: list[str] = Field(default_factory=list)

    @field_validator("confidence")
    @classmethod
    def round_confidence(cls, v: float) -> float:
        return round(v, 4)

    @property
    def evidence_weight(self) -> float:
        """Aggregate reliability of all attached evidence (tier-adjusted)."""
        if not self.evidence:
            return 0.0
        return sum(e.effective_reliability for e in self.evidence) / len(self.evidence)

    @property
    def is_expired(self) -> bool:
        """True if the assertion has passed its valid_until time."""
        if self.valid_until is None:
            return False
        return datetime.now(timezone.utc) > self.valid_until

    def decayed_confidence(self, max_validity_hours: float = 24.0) -> float:
        """
        Confidence score with temporal decay applied.

        If valid_until is set and in the past, confidence decays based on
        how long ago it expired. If valid_until is not set, uses elapsed
        time since creation with a much softer decay.
        """
        now = datetime.now(timezone.utc)

        if self.valid_until is not None:
            if now <= self.valid_until:
                return self.confidence  # Still valid, no decay
            hours_past = (now - self.valid_until).total_seconds() / 3600.0
        else:
            hours_past = (now - self.timestamp).total_seconds() / 3600.0
            max_validity_hours *= 4  # Much softer decay when no explicit expiry

        decay = max(0.3, 1.0 - (hours_past / max_validity_hours))
        return round(self.confidence * decay, 4)

    @property
    def effective_score(self) -> float:
        """Combined score: evidence weight prioritised over raw model confidence.

        Formula: 40% decayed confidence + 60% evidence weight.
        This ensures claims backed by verifiable evidence outrank
        high-confidence assertions with no supporting proof.
        """
        return round(self.decayed_confidence() * 0.4 + self.evidence_weight * 0.6, 4)


# ---------------------------------------------------------------------------
# Conflict
# ---------------------------------------------------------------------------

class Conflict(BaseModel):
    """Represents a detected disagreement between two assertions."""
    id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    assertion_a_id: str
    assertion_b_id: str
    domain: str
    conflict_type: ConflictType
    similarity_score: float = Field(
        default=0.0,
        ge=0.0,
        le=1.0,
        description="Semantic similarity between the two claims (0 = totally different, 1 = identical)"
    )
    description: str = ""
    detected_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))


# ---------------------------------------------------------------------------
# Negotiation Result
# ---------------------------------------------------------------------------

class NegotiationResult(BaseModel):
    """Outcome produced by the negotiation engine for a single conflict."""
    conflict_id: str
    winning_assertion_id: Optional[str] = None
    merged_claim: Optional[str] = None
    strategy_used: NegotiationStrategy
    resulting_confidence: float = Field(ge=0.0, le=1.0)
    rationale: str = ""
    timestamp: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))


# ---------------------------------------------------------------------------
# Shared Reality State
# ---------------------------------------------------------------------------

class SharedReality(BaseModel):
    """
    The negotiated consensus — the best collective understanding
    of a domain at a given point in time.
    """
    id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    domain: str
    resolved_claims: list[NegotiationResult] = Field(default_factory=list)
    active_assertions: list[str] = Field(
        default_factory=list,
        description="IDs of assertions currently accepted as part of reality"
    )
    last_updated: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    version: int = 1
