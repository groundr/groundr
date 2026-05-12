"""
Groundr Agent Trust — Persistent reputation tracking for AI agents.

Unlike model-level tracking (model_ledger.py), this tracks individual
AGENTS — specific deployments or instances that use Groundr for
verification. An agent that has been accurate 500 times earns more
autonomy than a new one.

Schema:
  agent_trust_ledger table — rolling per-(agent_id, domain) trust scores
"""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Optional

from sqlalchemy import (
    Boolean,
    Column,
    DateTime,
    Float,
    Integer,
    String,
    Text,
)
from sqlalchemy.orm import Session

from api.database import Base, db_engine


# ---------------------------------------------------------------------------
# ORM Model
# ---------------------------------------------------------------------------

class AgentTrustRecord(Base):
    """Persistent trust score for a specific AI agent."""
    __tablename__ = "agent_trust_ledger"

    id = Column(Integer, primary_key=True, autoincrement=True)
    agent_id = Column(String(256), nullable=False, index=True)
    domain = Column(String(128), nullable=False, index=True)

    trust_score = Column(Float, default=0.5)
    actions_submitted = Column(Integer, default=0)
    actions_approved = Column(Integer, default=0)
    actions_blocked = Column(Integer, default=0)
    false_approvals = Column(Integer, default=0)
    correct_blocks = Column(Integer, default=0)

    # Thresholds — agents below this score require human review
    auto_approve_threshold = Column(Float, default=0.8)
    auto_block_threshold = Column(Float, default=0.3)

    created_at = Column(DateTime, default=lambda: datetime.now(timezone.utc))
    last_updated = Column(DateTime, default=lambda: datetime.now(timezone.utc))


# Create the table
Base.metadata.create_all(bind=db_engine)


# ---------------------------------------------------------------------------
# Trust Scoring Logic
# ---------------------------------------------------------------------------

def get_or_create_agent_trust(
    db: Session, agent_id: str, domain: str
) -> AgentTrustRecord:
    """Get or create a trust record for an agent in a domain."""
    record = (
        db.query(AgentTrustRecord)
        .filter(
            AgentTrustRecord.agent_id == agent_id,
            AgentTrustRecord.domain == domain,
        )
        .first()
    )
    if record is None:
        record = AgentTrustRecord(agent_id=agent_id, domain=domain)
        db.add(record)
        db.commit()
        db.refresh(record)
    return record


def update_agent_trust(
    db: Session,
    agent_id: str,
    domain: str,
    was_approved: bool,
    was_correct: Optional[bool] = None,
) -> AgentTrustRecord:
    """
    Update an agent's trust score after a verification decision.

    Args:
        was_approved: Whether the action was approved by Groundr
        was_correct: If known, whether the approval/block was correct (feedback)
    """
    record = get_or_create_agent_trust(db, agent_id, domain)

    record.actions_submitted = (record.actions_submitted or 0) + 1

    if was_approved:
        record.actions_approved = (record.actions_approved or 0) + 1
    else:
        record.actions_blocked = (record.actions_blocked or 0) + 1

    if was_correct is not None:
        if was_approved and not was_correct:
            record.false_approvals = (record.false_approvals or 0) + 1
        elif not was_approved and was_correct:
            record.correct_blocks = (record.correct_blocks or 0) + 1

    # Recalculate trust score with smoothing
    total = max(1, record.actions_submitted)
    false_rate = (record.false_approvals or 0) / total
    correct_block_rate = (record.correct_blocks or 0) / max(1, record.actions_blocked or 1)

    # Trust = base approval rate, penalized for false approvals
    approval_rate = (record.actions_approved or 0) / total
    record.trust_score = round(
        max(0.0, min(1.0, approval_rate * (1.0 - false_rate * 2))),
        4,
    )

    record.last_updated = datetime.now(timezone.utc)
    db.commit()
    return record


def get_trust_decision(
    db: Session, agent_id: str, domain: str, risk_level: str
) -> dict:
    """
    Determine what level of autonomy an agent has based on trust.

    Returns:
        {
            "trust_score": 0.85,
            "autonomy_level": "auto_approve" | "human_review" | "auto_block",
            "reason": "..."
        }
    """
    record = get_or_create_agent_trust(db, agent_id, domain)

    # New agents always require human review
    if (record.actions_submitted or 0) < 10:
        return {
            "trust_score": record.trust_score,
            "autonomy_level": "human_review",
            "reason": f"Agent is new — only {record.actions_submitted} actions recorded. Minimum 10 required for auto-approve.",
        }

    # High-risk domains always require more trust
    risk_multiplier = {
        "LOW": 1.0,
        "MEDIUM": 1.1,
        "HIGH": 1.3,
        "CRITICAL": 1.5,
    }.get(risk_level, 1.0)

    adjusted_threshold = min(0.95, (record.auto_approve_threshold or 0.8) * risk_multiplier)

    if record.trust_score >= adjusted_threshold:
        return {
            "trust_score": record.trust_score,
            "autonomy_level": "auto_approve",
            "reason": f"Agent trust ({record.trust_score:.2f}) exceeds threshold ({adjusted_threshold:.2f}) for {risk_level}-risk domain.",
        }
    elif record.trust_score <= (record.auto_block_threshold or 0.3):
        return {
            "trust_score": record.trust_score,
            "autonomy_level": "auto_block",
            "reason": f"Agent trust ({record.trust_score:.2f}) is below block threshold. Too many false approvals or insufficient history.",
        }
    else:
        return {
            "trust_score": record.trust_score,
            "autonomy_level": "human_review",
            "reason": f"Agent trust ({record.trust_score:.2f}) is between thresholds. Human review required for {risk_level}-risk actions.",
        }
