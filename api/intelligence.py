"""
Groundr Disagreement Intelligence API — The Data Moat, exposed.

Turns raw disagreement logs into actionable intelligence about where
and why AI models fail. This is the data that frontier labs cannot
replicate — it requires running models AGAINST each other at scale.

Endpoints:
  GET /intelligence/hotspots          → Domains with highest disagreement rates
  GET /intelligence/failure-patterns  → Recurring hallucination types
  GET /intelligence/model-pairs       → Which model pairs disagree most
  GET /intelligence/temporal          → How reliability changes over time
"""

from __future__ import annotations

from collections import Counter, defaultdict
from datetime import datetime, timedelta, timezone
from typing import Any, Dict, List, Optional

from fastapi import APIRouter, Depends, Query
from pydantic import BaseModel, Field
from sqlalchemy import func
from sqlalchemy.orm import Session

from api.database import (
    DisagreementLog,
    ValidationLog,
    get_db,
)

router = APIRouter(prefix="/intelligence", tags=["Disagreement Intelligence"])


# ---------------------------------------------------------------------------
# Response Schemas
# ---------------------------------------------------------------------------

class HotspotDomain(BaseModel):
    """A domain where AI models frequently disagree."""
    domain: str
    total_queries: int
    total_disagreements: int
    disagreement_rate: float = Field(description="Fraction of queries with disagreement")
    most_common_type: str = Field(description="Most frequent disagreement type")
    risk_assessment: str = Field(description="LOW / MEDIUM / HIGH based on rate")


class FailurePattern(BaseModel):
    """A recurring type of model failure."""
    pattern_type: str
    occurrence_count: int
    affected_domains: List[str]
    example_query: Optional[str] = None
    description: str


class ModelPairConflict(BaseModel):
    """How often two specific models disagree."""
    model_a: str
    model_b: str
    total_conflicts: int
    avg_similarity: float = Field(description="Average semantic similarity when they disagree")
    most_conflicted_domain: str
    conflict_types: Dict[str, int] = Field(default_factory=dict)


class TemporalInsight(BaseModel):
    """How model reliability changes over time."""
    period: str
    total_verifications: int
    total_disagreements: int
    disagreement_rate: float
    top_failing_models: List[str]


# ---------------------------------------------------------------------------
# Endpoints
# ---------------------------------------------------------------------------

@router.get("/hotspots", response_model=List[HotspotDomain])
async def disagreement_hotspots(
    since_days: int = Query(default=30, ge=1, le=365),
    db: Session = Depends(get_db),
) -> List[HotspotDomain]:
    """Which domains have the highest AI disagreement rates?"""
    since = datetime.now(timezone.utc) - timedelta(days=since_days)

    # Count validations per domain
    val_counts = dict(
        db.query(ValidationLog.domain, func.count(ValidationLog.id))
        .filter(ValidationLog.timestamp >= since)
        .group_by(ValidationLog.domain)
        .all()
    )

    # Count disagreements per domain
    dis_counts_raw = (
        db.query(DisagreementLog.domain, DisagreementLog.disagreement_type, func.count(DisagreementLog.id))
        .filter(DisagreementLog.timestamp >= since)
        .group_by(DisagreementLog.domain, DisagreementLog.disagreement_type)
        .all()
    )

    # Aggregate
    domain_disagree: Dict[str, int] = defaultdict(int)
    domain_types: Dict[str, Counter] = defaultdict(Counter)
    for domain, dtype, count in dis_counts_raw:
        domain_disagree[domain] += count
        domain_types[domain][dtype] += count

    hotspots = []
    for domain, total_q in val_counts.items():
        total_d = domain_disagree.get(domain, 0)
        rate = total_d / max(1, total_q)
        most_common = domain_types[domain].most_common(1)
        most_common_type = most_common[0][0] if most_common else "none"

        if rate > 0.3:
            risk = "HIGH"
        elif rate > 0.1:
            risk = "MEDIUM"
        else:
            risk = "LOW"

        hotspots.append(HotspotDomain(
            domain=domain,
            total_queries=total_q,
            total_disagreements=total_d,
            disagreement_rate=round(rate, 4),
            most_common_type=most_common_type,
            risk_assessment=risk,
        ))

    hotspots.sort(key=lambda h: h.disagreement_rate, reverse=True)
    return hotspots


@router.get("/failure-patterns", response_model=List[FailurePattern])
async def failure_patterns(
    since_days: int = Query(default=30, ge=1, le=365),
    limit: int = Query(default=10, ge=1, le=50),
    db: Session = Depends(get_db),
) -> List[FailurePattern]:
    """What types of AI failures occur most frequently?"""
    since = datetime.now(timezone.utc) - timedelta(days=since_days)

    rows = (
        db.query(
            DisagreementLog.disagreement_type,
            DisagreementLog.domain,
            DisagreementLog.query,
            func.count(DisagreementLog.id).label("cnt"),
        )
        .filter(DisagreementLog.timestamp >= since)
        .group_by(DisagreementLog.disagreement_type, DisagreementLog.domain)
        .order_by(func.count(DisagreementLog.id).desc())
        .limit(limit * 3)
        .all()
    )

    # Aggregate by type
    type_data: Dict[str, dict] = {}
    for dtype, domain, example_q, cnt in rows:
        if dtype not in type_data:
            type_data[dtype] = {
                "count": 0,
                "domains": set(),
                "example": example_q,
            }
        type_data[dtype]["count"] += cnt
        type_data[dtype]["domains"].add(domain)

    _DESCRIPTIONS = {
        "direct": "Models directly contradict each other on factual claims.",
        "contextual_variation": "Models agree on substance but differ in context or framing.",
        "numeric_variation": "Models cite different numbers for the same metric.",
        "multi_attribution": "Models attribute the same fact to different sources.",
        "temporal": "Models disagree on time-sensitive or recently changed facts.",
    }

    patterns = []
    for dtype, data in sorted(type_data.items(), key=lambda x: x[1]["count"], reverse=True):
        patterns.append(FailurePattern(
            pattern_type=dtype,
            occurrence_count=data["count"],
            affected_domains=sorted(data["domains"]),
            example_query=data["example"][:100] if data["example"] else None,
            description=_DESCRIPTIONS.get(dtype, f"Disagreement type: {dtype}"),
        ))

    return patterns[:limit]


@router.get("/model-pairs", response_model=List[ModelPairConflict])
async def model_pair_conflicts(
    since_days: int = Query(default=30, ge=1, le=365),
    db: Session = Depends(get_db),
) -> List[ModelPairConflict]:
    """Which model pairs disagree with each other most often?"""
    since = datetime.now(timezone.utc) - timedelta(days=since_days)

    rows = (
        db.query(DisagreementLog)
        .filter(DisagreementLog.timestamp >= since)
        .all()
    )

    # Aggregate by model pair
    pair_data: Dict[tuple, dict] = {}
    for r in rows:
        pair_key = tuple(sorted([r.model_a_id, r.model_b_id]))
        if pair_key not in pair_data:
            pair_data[pair_key] = {
                "count": 0,
                "similarities": [],
                "domains": Counter(),
                "types": Counter(),
            }
        pair_data[pair_key]["count"] += 1
        pair_data[pair_key]["similarities"].append(r.similarity_score or 0)
        pair_data[pair_key]["domains"][r.domain] += 1
        pair_data[pair_key]["types"][r.disagreement_type] += 1

    conflicts = []
    for (ma, mb), data in sorted(pair_data.items(), key=lambda x: x[1]["count"], reverse=True):
        avg_sim = sum(data["similarities"]) / max(1, len(data["similarities"]))
        top_domain = data["domains"].most_common(1)
        conflicts.append(ModelPairConflict(
            model_a=ma,
            model_b=mb,
            total_conflicts=data["count"],
            avg_similarity=round(avg_sim, 4),
            most_conflicted_domain=top_domain[0][0] if top_domain else "general",
            conflict_types=dict(data["types"]),
        ))

    return conflicts


@router.get("/temporal", response_model=List[TemporalInsight])
async def temporal_analysis(
    since_days: int = Query(default=90, ge=7, le=365),
    granularity: str = Query(default="weekly", description="weekly or monthly"),
    db: Session = Depends(get_db),
) -> List[TemporalInsight]:
    """How does AI reliability change over time?"""
    since = datetime.now(timezone.utc) - timedelta(days=since_days)

    validations = (
        db.query(ValidationLog)
        .filter(ValidationLog.timestamp >= since)
        .order_by(ValidationLog.timestamp)
        .all()
    )
    disagreements = (
        db.query(DisagreementLog)
        .filter(DisagreementLog.timestamp >= since)
        .order_by(DisagreementLog.timestamp)
        .all()
    )

    if granularity == "monthly":
        bucket_fn = lambda ts: ts.strftime("%Y-%m")
    else:
        bucket_fn = lambda ts: (ts - timedelta(days=ts.weekday())).strftime("%Y-%m-%d")

    val_buckets: Dict[str, int] = Counter()
    for v in validations:
        val_buckets[bucket_fn(v.timestamp)] += 1

    dis_buckets: Dict[str, int] = Counter()
    dis_model_buckets: Dict[str, Counter] = defaultdict(Counter)
    for d in disagreements:
        key = bucket_fn(d.timestamp)
        dis_buckets[key] += 1
        dis_model_buckets[key][d.model_a_id] += 1
        dis_model_buckets[key][d.model_b_id] += 1

    insights = []
    for period in sorted(val_buckets.keys()):
        total_v = val_buckets[period]
        total_d = dis_buckets.get(period, 0)
        top_models = dis_model_buckets[period].most_common(3)
        insights.append(TemporalInsight(
            period=period,
            total_verifications=total_v,
            total_disagreements=total_d,
            disagreement_rate=round(total_d / max(1, total_v), 4),
            top_failing_models=[m for m, _ in top_models],
        ))

    return insights
