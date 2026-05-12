"""
RNP Disagreement Store — The Data Moat.

Every time models disagree, the disagreement is logged here. Over time,
this builds a proprietary dataset of "where AI fails" — the Disagreement Map.

This is the most defensible part of the business.
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional

from sqlalchemy.orm import Session

from api.database import DisagreementLog, ValidationLog, SessionLocal


class DisagreementStore:
    """
    Records and queries model disagreements for analytics.

    Every call to /validate that produces conflicts is logged here.
    The accumulated data becomes the proprietary "Disagreement Map".
    """

    def log_validation(
        self,
        db: Session,
        query: str,
        domain: str,
        models_queried: int,
        confidence_score: float,
        risk_level: str,
        safe_to_display: bool,
        latency_ms: int,
        api_key_id: Optional[str] = None,
        user_id: Optional[int] = None,
    ) -> int:
        """Log a validation request for billing and analytics."""
        record = ValidationLog(
            query=query,
            domain=domain,
            models_queried=models_queried,
            confidence_score=confidence_score,
            risk_level=risk_level,
            safe_to_display=safe_to_display,
            latency_ms=latency_ms,
            api_key_id=api_key_id or "anonymous",
            user_id=user_id,
        )
        db.add(record)
        db.commit()
        db.refresh(record)
        return record.id

    def log_disagreement(
        self,
        db: Session,
        validation_id: int,
        query: str,
        domain: str,
        model_a_id: str,
        model_b_id: str,
        claim_a: str,
        claim_b: str,
        similarity_score: float,
        disagreement_type: str,
        winner_id: Optional[str] = None,
    ) -> int:
        """Log a specific model disagreement."""
        record = DisagreementLog(
            validation_id=validation_id,
            query=query,
            domain=domain,
            model_a_id=model_a_id,
            model_b_id=model_b_id,
            claim_a=claim_a,
            claim_b=claim_b,
            similarity_score=similarity_score,
            disagreement_type=disagreement_type,
            winner_id=winner_id,
        )
        db.add(record)
        db.commit()
        db.refresh(record)
        return record.id

    def get_disagreements(
        self,
        db: Session,
        domain: Optional[str] = None,
        limit: int = 100,
        offset: int = 0,
    ) -> List[Dict[str, Any]]:
        """Query disagreement history, optionally filtered by domain."""
        q = db.query(DisagreementLog)
        if domain:
            q = q.filter(DisagreementLog.domain == domain)
        q = q.order_by(DisagreementLog.timestamp.desc()).offset(offset).limit(limit)

        return [
            {
                "id": r.id,
                "validation_id": r.validation_id,
                "query": r.query,
                "domain": r.domain,
                "model_a": r.model_a_id,
                "model_b": r.model_b_id,
                "claim_a": r.claim_a,
                "claim_b": r.claim_b,
                "similarity": r.similarity_score,
                "type": r.disagreement_type,
                "winner": r.winner_id,
                "timestamp": r.timestamp.isoformat() if r.timestamp else None,
            }
            for r in q.all()
        ]

    def get_analytics_summary(
        self, db: Session, domain: Optional[str] = None
    ) -> Dict[str, Any]:
        """
        Return aggregate analytics across all logged disagreements.

        This is the "intelligence layer" — insights about where AI fails.
        """
        from sqlalchemy import func

        base_q = db.query(DisagreementLog)
        val_q = db.query(ValidationLog)
        if domain:
            base_q = base_q.filter(DisagreementLog.domain == domain)
            val_q = val_q.filter(ValidationLog.domain == domain)

        total_disagreements = base_q.count()
        total_validations = val_q.count()

        # Average similarity in disagreements (lower = more severe)
        avg_similarity = db.query(
            func.avg(DisagreementLog.similarity_score)
        ).filter(
            DisagreementLog.domain == domain if domain else True
        ).scalar() or 0.0

        # Most common disagreement domains
        domain_counts = (
            db.query(
                DisagreementLog.domain,
                func.count(DisagreementLog.id).label("count"),
            )
            .group_by(DisagreementLog.domain)
            .order_by(func.count(DisagreementLog.id).desc())
            .limit(10)
            .all()
        )

        # Most unreliable model pairs
        pair_counts = (
            db.query(
                DisagreementLog.model_a_id,
                DisagreementLog.model_b_id,
                func.count(DisagreementLog.id).label("count"),
            )
            .group_by(DisagreementLog.model_a_id, DisagreementLog.model_b_id)
            .order_by(func.count(DisagreementLog.id).desc())
            .limit(10)
            .all()
        )

        # Average risk level
        risk_distribution = (
            db.query(
                ValidationLog.risk_level,
                func.count(ValidationLog.id).label("count"),
            )
            .group_by(ValidationLog.risk_level)
            .all()
        )

        return {
            "total_validations": total_validations,
            "total_disagreements": total_disagreements,
            "disagreement_rate": round(
                total_disagreements / max(total_validations, 1), 4
            ),
            "average_similarity_in_conflicts": round(float(avg_similarity), 4),
            "top_conflict_domains": [
                {"domain": d, "count": c} for d, c in domain_counts
            ],
            "top_conflicting_pairs": [
                {"model_a": a, "model_b": b, "count": c} for a, b, c in pair_counts
            ],
            "risk_distribution": {
                r: c for r, c in risk_distribution
            },
            "filter_domain": domain,
        }


# Singleton
disagreement_store = DisagreementStore()
