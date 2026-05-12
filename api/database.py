"""
RNP Database — SQLAlchemy models for persistent storage.

Includes:
  - Original tables: Agents, Assertions, Evidence, Conflicts, Results
  - Phase 2 tables: DisagreementLog, ValidationLog
  - Phase 4 tables: ApiKey (for auth/billing)

Usage:
    Set DATABASE_URL env var or defaults to sqlite:///rnp_local.db
"""

from __future__ import annotations

import json
import os
from datetime import datetime, timezone
from typing import Optional

from sqlalchemy import (
    Boolean,
    Column,
    DateTime,
    Float,
    ForeignKey,
    Integer,
    String,
    Text,
    create_engine,
)
from sqlalchemy.orm import (
    DeclarativeBase,
    Session,
    relationship,
    sessionmaker,
)

# ---------------------------------------------------------------------------
# Connection
# ---------------------------------------------------------------------------

DATABASE_URL = os.getenv("DATABASE_URL", "sqlite:///rnp_local.db")

db_engine = create_engine(DATABASE_URL, echo=False)
SessionLocal = sessionmaker(bind=db_engine, autocommit=False, autoflush=False)


class Base(DeclarativeBase):
    pass


# ---------------------------------------------------------------------------
# ORM Models — Core (Phase 0)
# ---------------------------------------------------------------------------

class AgentRecord(Base):
    __tablename__ = "agents"

    id = Column(Integer, primary_key=True, autoincrement=True)
    agent_id = Column(String(128), unique=True, nullable=False, index=True)
    name = Column(String(256), nullable=False)
    expertise_json = Column(Text, default="{}")
    reputation = Column(Float, default=0.5)
    wins = Column(Integer, default=0)
    losses = Column(Integer, default=0)
    created_at = Column(DateTime, default=lambda: datetime.now(timezone.utc))

    assertions = relationship("AssertionRecord", back_populates="agent")


class EvidenceRecord(Base):
    __tablename__ = "evidence"

    id = Column(Integer, primary_key=True, autoincrement=True)
    evidence_id = Column(String(64), unique=True, nullable=False, index=True)
    assertion_id = Column(String(64), ForeignKey("assertions.assertion_id"), nullable=False)
    type = Column(String(32), nullable=False)
    source = Column(Text, nullable=False)
    description = Column(Text, default="")
    reliability = Column(Float, nullable=False)
    verification_tier = Column(String(32), default="self_reported")
    is_truth_anchor = Column(Boolean, default=False)
    timestamp = Column(DateTime, default=lambda: datetime.now(timezone.utc))

    assertion = relationship("AssertionRecord", back_populates="evidence")


class AssertionRecord(Base):
    __tablename__ = "assertions"

    id = Column(Integer, primary_key=True, autoincrement=True)
    assertion_id = Column(String(64), unique=True, nullable=False, index=True)
    agent_id = Column(String(128), ForeignKey("agents.agent_id"), nullable=False)
    domain = Column(String(128), nullable=False, index=True)
    claim = Column(Text, nullable=False)
    confidence = Column(Float, nullable=False)
    status = Column(String(32), default="pending")
    timestamp = Column(DateTime, default=lambda: datetime.now(timezone.utc))
    valid_until = Column(DateTime, nullable=True)
    supersedes = Column(String(64), nullable=True)
    tags_json = Column(Text, default="[]")

    agent = relationship("AgentRecord", back_populates="assertions")
    evidence = relationship("EvidenceRecord", back_populates="assertion")


class ConflictRecord(Base):
    __tablename__ = "conflicts"

    id = Column(Integer, primary_key=True, autoincrement=True)
    conflict_id = Column(String(64), unique=True, nullable=False, index=True)
    assertion_a_id = Column(String(64), nullable=False)
    assertion_b_id = Column(String(64), nullable=False)
    domain = Column(String(128), nullable=False)
    conflict_type = Column(String(32), nullable=False)
    similarity_score = Column(Float, default=0.0)
    description = Column(Text, default="")
    detected_at = Column(DateTime, default=lambda: datetime.now(timezone.utc))


class NegotiationResultRecord(Base):
    __tablename__ = "negotiation_results"

    id = Column(Integer, primary_key=True, autoincrement=True)
    conflict_id = Column(String(64), nullable=False)
    winning_assertion_id = Column(String(64), nullable=True)
    merged_claim = Column(Text, nullable=True)
    strategy_used = Column(String(32), nullable=False)
    resulting_confidence = Column(Float, nullable=False)
    rationale = Column(Text, default="")
    timestamp = Column(DateTime, default=lambda: datetime.now(timezone.utc))


# ---------------------------------------------------------------------------
# ORM Models — Phase 2 (Data Moat)
# ---------------------------------------------------------------------------

class ValidationLog(Base):
    """Tracks every /validate call for billing and analytics."""
    __tablename__ = "validation_logs"

    id = Column(Integer, primary_key=True, autoincrement=True)
    user_id = Column(Integer, ForeignKey("users.id"), nullable=True)  # Link to user
    query = Column(Text, nullable=False)
    domain = Column(String(128), nullable=False, index=True)
    models_queried = Column(Integer, nullable=False)
    confidence_score = Column(Float, nullable=False)
    risk_level = Column(String(16), nullable=False, index=True)
    safe_to_display = Column(Boolean, nullable=False)
    latency_ms = Column(Integer, nullable=False)
    api_key_id = Column(String(128), default="anonymous", index=True)
    timestamp = Column(DateTime, default=lambda: datetime.now(timezone.utc), index=True)

    user = relationship("UserRecord", back_populates="validations")


class DisagreementLog(Base):
    """Every model disagreement. This is the Data Moat."""
    __tablename__ = "disagreement_logs"

    id = Column(Integer, primary_key=True, autoincrement=True)
    validation_id = Column(Integer, ForeignKey("validation_logs.id"), nullable=False)
    query = Column(Text, nullable=False)
    domain = Column(String(128), nullable=False, index=True)
    model_a_id = Column(String(128), nullable=False, index=True)
    model_b_id = Column(String(128), nullable=False, index=True)
    claim_a = Column(Text, nullable=False)
    claim_b = Column(Text, nullable=False)
    similarity_score = Column(Float, nullable=False)
    disagreement_type = Column(String(32), nullable=False)
    winner_id = Column(String(128), nullable=True)
    timestamp = Column(DateTime, default=lambda: datetime.now(timezone.utc), index=True)


# ---------------------------------------------------------------------------
# ORM Models — Phase 4 (Auth & Users)
# ---------------------------------------------------------------------------

class UserRecord(Base):
    """Registered users of the Groundr platform."""
    __tablename__ = "users"

    id = Column(Integer, primary_key=True, autoincrement=True)
    email = Column(String(255), unique=True, nullable=False, index=True)
    hashed_password = Column(String(255), nullable=True)  # Nullable for OTP/Google Auth
    full_name = Column(String(255), nullable=True)
    is_verified = Column(Boolean, default=False)  # Email OTP verification status
    tier = Column(String(32), default="free")  # free, pro, enterprise
    created_at = Column(DateTime, default=lambda: datetime.now(timezone.utc))

    api_keys = relationship("ApiKeyRecord", back_populates="user")
    validations = relationship("ValidationLog", back_populates="user")


class OtpCodeRecord(Base):
    """Stores one-time passwords for email verification/login."""
    __tablename__ = "otp_codes"

    id = Column(Integer, primary_key=True, autoincrement=True)
    email = Column(String(255), nullable=False, index=True)
    code_hash = Column(String(256), nullable=False)
    expires_at = Column(DateTime, nullable=False)
    is_used = Column(Boolean, default=False)
    created_at = Column(DateTime, default=lambda: datetime.now(timezone.utc))


class ApiKeyRecord(Base):
    """API keys for authentication and billing."""
    __tablename__ = "api_keys"

    id = Column(Integer, primary_key=True, autoincrement=True)
    user_id = Column(Integer, ForeignKey("users.id"), nullable=True)  # Link to user
    key_hash = Column(String(256), unique=True, nullable=False, index=True)
    organization = Column(String(256), nullable=False)
    tier = Column(String(32), default="free")  # free, pro, enterprise
    rate_limit = Column(Integer, default=100)  # requests per minute
    requests_this_month = Column(Integer, default=0)
    is_active = Column(Boolean, default=True)
    created_at = Column(DateTime, default=lambda: datetime.now(timezone.utc))
    last_used = Column(DateTime, nullable=True)

    user = relationship("UserRecord", back_populates="api_keys")


# ---------------------------------------------------------------------------
# ORM Models — Phase 5 (Model Registry)
# ---------------------------------------------------------------------------

class ModelRegistryRecord(Base):
    """Registry for latest model versions (Grok, GPT, etc.)."""
    __tablename__ = "model_registry"

    id = Column(Integer, primary_key=True, autoincrement=True)
    provider_name = Column(String(64), nullable=False, index=True)  # openai, anthropic, xai, etc.
    model_name = Column(String(128), nullable=False)  # gpt-4o, grok-2, etc.
    is_active = Column(Boolean, default=True)
    last_updated = Column(DateTime, default=lambda: datetime.now(timezone.utc), onupdate=lambda: datetime.now(timezone.utc))


# ---------------------------------------------------------------------------
# ORM Models — Verify v1 (Decision Replay + Model Ledger)
# ---------------------------------------------------------------------------

class VerificationDecisionRecord(Base):
    """Immutable audit row for every /v1/verify call. Do NOT update in place."""
    __tablename__ = "verification_decisions"

    id = Column(Integer, primary_key=True, autoincrement=True)
    run_id = Column(String(64), unique=True, nullable=False, index=True)
    tenant_id = Column(String(128), nullable=True, index=True)
    api_key_id = Column(String(128), nullable=True, index=True)
    timestamp = Column(DateTime, default=lambda: datetime.now(timezone.utc), index=True)

    schema_version = Column(String(32), nullable=False)
    policy_version = Column(String(32), nullable=False)
    atomizer_version = Column(String(32), nullable=False)

    domain = Column(String(128), nullable=False, index=True)
    risk_class = Column(String(16), nullable=False, index=True)
    mode_requested = Column(String(16), nullable=False)
    mode_used = Column(String(16), nullable=False)
    escalated = Column(Boolean, default=False)

    safe_to_display = Column(Boolean, nullable=False, index=True)
    risk_level = Column(String(16), nullable=False, index=True)
    recommended_action = Column(String(32), nullable=False, index=True)

    atoms_json = Column(Text, default="[]")
    atom_verdicts_json = Column(Text, default="[]")
    evidence_json = Column(Text, default="[]")
    rules_fired_json = Column(Text, default="[]")
    failure_modes_json = Column(Text, default="[]")
    models_used_json = Column(Text, default="[]")

    latency_ms = Column(Integer, default=0)
    cost_estimate_cents = Column(Float, default=0.0)

    # User override tracking (populated later via feedback endpoint)
    user_action_taken = Column(String(32), nullable=True, index=True)
    override_noted_at = Column(DateTime, nullable=True)


class ModelPerformanceRecord(Base):
    """
    Rolling per-(provider, model, domain, atom_type) performance ledger.

    INTERNAL-only shape. The provider-facing schema is produced by the
    ReportBuilder's export guard; do NOT expose this table directly.
    """
    __tablename__ = "model_performance_ledger"

    id = Column(Integer, primary_key=True, autoincrement=True)
    provider = Column(String(64), nullable=False, index=True)
    model_name = Column(String(128), nullable=False, index=True)
    model_version = Column(String(64), default="")
    domain = Column(String(128), nullable=False, index=True)
    atom_type = Column(String(32), nullable=False, index=True)

    wins = Column(Integer, default=0)
    losses = Column(Integer, default=0)
    entailments = Column(Integer, default=0)
    contradictions_tier1 = Column(Integer, default=0)
    outdated_hits = Column(Integer, default=0)
    fabricated_sources = Column(Integer, default=0)
    sample_count = Column(Integer, default=0)

    calibration_score = Column(Float, default=0.0)
    reputation_score = Column(Float, default=0.5)
    reputation_trend = Column(Float, default=0.0)
    last_updated = Column(DateTime, default=lambda: datetime.now(timezone.utc), onupdate=lambda: datetime.now(timezone.utc))


class ProviderTokenRecord(Base):
    """Per-provider auth token for reading ONLY their own external report."""
    __tablename__ = "provider_tokens"

    id = Column(Integer, primary_key=True, autoincrement=True)
    provider = Column(String(64), unique=True, nullable=False, index=True)
    token_hash = Column(String(256), unique=True, nullable=False, index=True)
    contact_email = Column(String(255), nullable=True)
    is_active = Column(Boolean, default=True)
    created_at = Column(DateTime, default=lambda: datetime.now(timezone.utc))
    last_used = Column(DateTime, nullable=True)


# ---------------------------------------------------------------------------
# Utilities
# ---------------------------------------------------------------------------

def create_tables() -> None:
    """Create all tables in the database."""
    Base.metadata.create_all(bind=db_engine)


def get_db():
    """FastAPI dependency: yield a DB session and close after use."""
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()


# ---------------------------------------------------------------------------
# CRUD Helpers
# ---------------------------------------------------------------------------

def save_agent(db: Session, agent_id: str, name: str, expertise: dict, reputation: float = 0.5) -> AgentRecord:
    """Save or update an agent record."""
    existing = db.query(AgentRecord).filter(AgentRecord.agent_id == agent_id).first()
    if existing:
        existing.name = name
        existing.expertise_json = json.dumps(expertise)
        existing.reputation = reputation
        db.commit()
        return existing
    record = AgentRecord(
        agent_id=agent_id,
        name=name,
        expertise_json=json.dumps(expertise),
        reputation=reputation,
    )
    db.add(record)
    db.commit()
    db.refresh(record)
    return record


def update_agent_reputation(db: Session, agent_id: str, reputation: float, wins: int, losses: int) -> None:
    """Update an agent's reputation and win/loss stats."""
    record = db.query(AgentRecord).filter(AgentRecord.agent_id == agent_id).first()
    if record:
        record.reputation = reputation
        record.wins = wins
        record.losses = losses
        db.commit()


def save_assertion(db: Session, assertion) -> AssertionRecord:
    """Save an assertion and its evidence to the database."""
    existing = db.query(AssertionRecord).filter(AssertionRecord.assertion_id == assertion.id).first()
    if existing:
        existing.status = assertion.status.value if hasattr(assertion.status, 'value') else assertion.status
        existing.confidence = assertion.confidence
        db.commit()
        return existing

    record = AssertionRecord(
        assertion_id=assertion.id,
        agent_id=assertion.agent_id,
        domain=assertion.domain,
        claim=assertion.claim,
        confidence=assertion.confidence,
        status=assertion.status.value if hasattr(assertion.status, 'value') else assertion.status,
        timestamp=assertion.timestamp,
        valid_until=assertion.valid_until,
        supersedes=assertion.supersedes,
        tags_json=json.dumps(assertion.tags),
    )
    db.add(record)
    db.commit()
    db.refresh(record)

    # Save evidence
    for ev in assertion.evidence:
        ev_record = EvidenceRecord(
            evidence_id=ev.id,
            assertion_id=assertion.id,
            type=ev.type.value if hasattr(ev.type, 'value') else ev.type,
            source=ev.source,
            description=ev.description,
            reliability=ev.reliability,
            verification_tier=ev.verification_tier.value if hasattr(ev.verification_tier, 'value') else ev.verification_tier,
            is_truth_anchor=ev.is_truth_anchor,
            timestamp=ev.timestamp,
        )
        db.add(ev_record)
    db.commit()
    return record


def save_conflict(db: Session, conflict) -> ConflictRecord:
    """Save a conflict record to the database."""
    record = ConflictRecord(
        conflict_id=conflict.id,
        assertion_a_id=conflict.assertion_a_id,
        assertion_b_id=conflict.assertion_b_id,
        domain=conflict.domain,
        conflict_type=conflict.conflict_type.value if hasattr(conflict.conflict_type, 'value') else conflict.conflict_type,
        similarity_score=conflict.similarity_score,
        description=conflict.description,
        detected_at=conflict.detected_at,
    )
    db.add(record)
    db.commit()
    db.refresh(record)
    return record


def save_result(db: Session, result) -> NegotiationResultRecord:
    """Save a negotiation result to the database."""
    record = NegotiationResultRecord(
        conflict_id=result.conflict_id,
        winning_assertion_id=result.winning_assertion_id,
        merged_claim=result.merged_claim,
        strategy_used=result.strategy_used.value if hasattr(result.strategy_used, 'value') else result.strategy_used,
        resulting_confidence=result.resulting_confidence,
        rationale=result.rationale,
        timestamp=result.timestamp,
    )
    db.add(record)
    db.commit()
    db.refresh(record)
    return record


def load_all_agents(db: Session) -> list[dict]:
    """Load all agents from the database."""
    records = db.query(AgentRecord).all()
    return [
        {
            "agent_id": r.agent_id,
            "name": r.name,
            "expertise": json.loads(r.expertise_json) if r.expertise_json else {},
            "reputation": r.reputation or 0.5,
            "wins": r.wins or 0,
            "losses": r.losses or 0,
        }
        for r in records
    ]


# ---------------------------------------------------------------------------
# CRUD Helpers — Users & Registry
# ---------------------------------------------------------------------------

def save_user(db: Session, email: str, hashed_password: str, full_name: Optional[str] = None) -> UserRecord:
    """Create a new user record."""
    record = UserRecord(
        email=email,
        hashed_password=hashed_password,
        full_name=full_name,
    )
    db.add(record)
    db.commit()
    db.refresh(record)
    return record


def get_user_by_email(db: Session, email: str) -> Optional[UserRecord]:
    """Retrieve a user by email."""
    return db.query(UserRecord).filter(UserRecord.email == email).first()


def update_model_registry(db: Session, provider_name: str, model_name: str) -> ModelRegistryRecord:
    """Update or create a model registry entry."""
    existing = db.query(ModelRegistryRecord).filter(ModelRegistryRecord.provider_name == provider_name).first()
    if existing:
        existing.model_name = model_name
        db.commit()
        return existing
    
    record = ModelRegistryRecord(
        provider_name=provider_name,
        model_name=model_name,
    )
    db.add(record)
    db.commit()
    db.refresh(record)
    return record


def get_latest_model(db: Session, provider_name: str) -> Optional[str]:
    """Get the latest active model name for a provider."""
    record = db.query(ModelRegistryRecord).filter(
        ModelRegistryRecord.provider_name == provider_name,
        ModelRegistryRecord.is_active == True
    ).first()
    return record.model_name if record else None
