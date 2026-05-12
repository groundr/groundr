"""
Groundr Model Reliability API — Public intelligence from the Data Moat.

Surfaces model performance data as a free, public product that drives
traffic and positions Groundr as the authority on AI trust.

Endpoints:
  GET /reliability/models                 → All models, ranked by domain
  GET /reliability/models/{provider}      → Single provider breakdown
  GET /reliability/domains/{domain}       → Best model for this domain
  GET /reliability/trends                 → Reliability over time
  GET /reliability/summary                → Aggregate stats for landing page
"""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from typing import Any, List, Optional

from fastapi import APIRouter, Depends, Query
from pydantic import BaseModel, Field
from sqlalchemy.orm import Session

from api.database import (
    ModelPerformanceRecord,
    ValidationLog,
    DisagreementLog,
    get_db,
)

router = APIRouter(prefix="/reliability", tags=["Model Reliability"])


# ---------------------------------------------------------------------------
# Response Schemas
# ---------------------------------------------------------------------------

class ModelReliabilityProfile(BaseModel):
    """Public-facing reliability profile for a single model."""
    provider: str
    model_name: str
    domain: str
    reliability_score: float = Field(description="0.0–1.0 composite reliability")
    win_rate: float = Field(description="Fraction of claims verified by evidence")
    hallucination_rate: float = Field(description="Fraction of claims contradicted")
    calibration_score: float = Field(description="How well confidence matches reality")
    sample_count: int = Field(description="Number of verification runs")
    strengths: List[str] = Field(default_factory=list)
    weaknesses: List[str] = Field(default_factory=list)


class DomainLeaderboard(BaseModel):
    """Which model is most reliable in a specific domain."""
    domain: str
    rankings: List[dict] = Field(default_factory=list)
    total_verifications: int = 0


class ReliabilityTrend(BaseModel):
    """Reliability change over time for a provider."""
    provider: str
    model_name: str
    trend: str = Field(description="improving, stable, or degrading")
    reputation_score: float
    reputation_trend: float
    sample_count: int


class PublicStats(BaseModel):
    """Aggregate stats for the landing page counter."""
    total_verifications: int = 0
    total_disagreements_caught: int = 0
    models_tracked: int = 0
    domains_covered: int = 0
    active_providers: int = 0
    uptime_status: str = "operational"


# ---------------------------------------------------------------------------
# Endpoints
# ---------------------------------------------------------------------------

@router.get("/models", response_model=List[ModelReliabilityProfile])
async def all_model_profiles(
    min_samples: int = Query(default=5, ge=1, description="Minimum sample count to include"),
    db: Session = Depends(get_db),
) -> List[ModelReliabilityProfile]:
    """Get reliability profiles for all tracked models across all domains."""
    rows = (
        db.query(ModelPerformanceRecord)
        .filter(ModelPerformanceRecord.sample_count >= min_samples)
        .order_by(ModelPerformanceRecord.reputation_score.desc())
        .all()
    )
    return [_row_to_profile(r) for r in rows]


@router.get("/models/{provider}", response_model=List[ModelReliabilityProfile])
async def provider_profile(
    provider: str,
    db: Session = Depends(get_db),
) -> List[ModelReliabilityProfile]:
    """Get reliability breakdown for a specific provider (e.g., 'openai', 'anthropic')."""
    rows = (
        db.query(ModelPerformanceRecord)
        .filter(ModelPerformanceRecord.provider == provider.lower())
        .order_by(ModelPerformanceRecord.reputation_score.desc())
        .all()
    )
    return [_row_to_profile(r) for r in rows]


@router.get("/domains/{domain}", response_model=DomainLeaderboard)
async def domain_leaderboard(
    domain: str,
    db: Session = Depends(get_db),
) -> DomainLeaderboard:
    """Get the model leaderboard for a specific domain (e.g., 'finance', 'health')."""
    rows = (
        db.query(ModelPerformanceRecord)
        .filter(ModelPerformanceRecord.domain == domain.lower())
        .filter(ModelPerformanceRecord.sample_count >= 3)
        .order_by(ModelPerformanceRecord.reputation_score.desc())
        .all()
    )

    rankings = []
    for i, r in enumerate(rows):
        total = max(1, (r.wins or 0) + (r.losses or 0))
        rankings.append({
            "rank": i + 1,
            "provider": r.provider,
            "model_name": r.model_name,
            "reliability_score": round((r.reputation_score or 0.5), 4),
            "win_rate": round((r.wins or 0) / total, 4),
            "hallucination_rate": round((r.contradictions_tier1 or 0) / max(1, r.sample_count or 1), 4),
            "sample_count": r.sample_count or 0,
        })

    total_vf = sum(r.sample_count or 0 for r in rows)
    return DomainLeaderboard(domain=domain, rankings=rankings, total_verifications=total_vf)


@router.get("/trends", response_model=List[ReliabilityTrend])
async def reliability_trends(
    db: Session = Depends(get_db),
) -> List[ReliabilityTrend]:
    """Get reliability trends — which models are improving or degrading."""
    rows = (
        db.query(ModelPerformanceRecord)
        .filter(ModelPerformanceRecord.sample_count >= 5)
        .order_by(ModelPerformanceRecord.reputation_trend.desc())
        .all()
    )

    trends = []
    for r in rows:
        trend_val = r.reputation_trend or 0.0
        if trend_val > 0.02:
            trend_label = "improving"
        elif trend_val < -0.02:
            trend_label = "degrading"
        else:
            trend_label = "stable"

        trends.append(ReliabilityTrend(
            provider=r.provider,
            model_name=r.model_name,
            trend=trend_label,
            reputation_score=round(r.reputation_score or 0.5, 4),
            reputation_trend=round(trend_val, 4),
            sample_count=r.sample_count or 0,
        ))

    return trends


@router.get("/summary", response_model=PublicStats)
async def public_summary(db: Session = Depends(get_db)) -> PublicStats:
    """Aggregate stats for the landing page — total verifications, disagreements, etc."""
    total_verifications = db.query(ValidationLog).count()
    total_disagreements = db.query(DisagreementLog).count()

    perf_rows = db.query(ModelPerformanceRecord).all()
    providers = set()
    domains = set()
    models = set()
    for r in perf_rows:
        providers.add(r.provider)
        domains.add(r.domain)
        models.add(f"{r.provider}/{r.model_name}")

    return PublicStats(
        total_verifications=total_verifications,
        total_disagreements_caught=total_disagreements,
        models_tracked=len(models),
        domains_covered=len(domains),
        active_providers=len(providers),
        uptime_status="operational",
    )


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _row_to_profile(r: ModelPerformanceRecord) -> ModelReliabilityProfile:
    """Convert a DB row to a public reliability profile."""
    total = max(1, (r.wins or 0) + (r.losses or 0))
    win_rate = (r.wins or 0) / total
    hallucination_rate = (r.contradictions_tier1 or 0) / max(1, r.sample_count or 1)
    fabrication_rate = (r.fabricated_sources or 0) / max(1, r.sample_count or 1)

    # Build strengths/weaknesses
    strengths = []
    weaknesses = []

    if win_rate >= 0.8:
        strengths.append(f"High accuracy in {r.domain} ({win_rate:.0%} win rate)")
    if (r.calibration_score or 0) >= 0.8:
        strengths.append("Well-calibrated confidence estimates")
    if hallucination_rate == 0 and (r.sample_count or 0) >= 10:
        strengths.append("Zero high-authority contradictions detected")

    if hallucination_rate > 0.1:
        weaknesses.append(f"Contradicted by authoritative sources in {hallucination_rate:.0%} of cases")
    if fabrication_rate > 0:
        weaknesses.append(f"Cited sources that could not be corroborated ({r.fabricated_sources} instances)")
    if (r.outdated_hits or 0) > 0:
        weaknesses.append(f"Relied on outdated evidence {r.outdated_hits} times")
    if (r.calibration_score or 0) < 0.5:
        weaknesses.append("Confidence estimates poorly calibrated against outcomes")

    return ModelReliabilityProfile(
        provider=r.provider,
        model_name=r.model_name,
        domain=r.domain,
        reliability_score=round(r.reputation_score or 0.5, 4),
        win_rate=round(win_rate, 4),
        hallucination_rate=round(hallucination_rate, 4),
        calibration_score=round(r.calibration_score or 0.0, 4),
        sample_count=r.sample_count or 0,
        strengths=strengths,
        weaknesses=weaknesses,
    )
