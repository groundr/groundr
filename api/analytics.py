"""
RNP Analytics API — Endpoints for the Disagreement Map.

Exposes the data moat as queryable analytics for enterprise dashboards.
"""

from __future__ import annotations

from typing import Optional

from fastapi import APIRouter, Depends, Query
from pydantic import BaseModel, Field

from api.database import get_db, SessionLocal
from src.disagreement_store import disagreement_store

router = APIRouter(prefix="/analytics", tags=["Analytics"])


# ---------------------------------------------------------------------------
# Response Models
# ---------------------------------------------------------------------------

class DisagreementEntry(BaseModel):
    id: int
    validation_id: int
    query: str
    domain: str
    model_a: str
    model_b: str
    claim_a: str
    claim_b: str
    similarity: float
    type: str
    winner: Optional[str]
    timestamp: Optional[str]


class AnalyticsSummary(BaseModel):
    total_validations: int
    total_disagreements: int
    disagreement_rate: float
    average_similarity_in_conflicts: float
    top_conflict_domains: list
    top_conflicting_pairs: list
    risk_distribution: dict
    filter_domain: Optional[str]


# ---------------------------------------------------------------------------
# Endpoints
# ---------------------------------------------------------------------------

@router.get("/disagreements", response_model=list[DisagreementEntry])
async def list_disagreements(
    domain: Optional[str] = Query(None, description="Filter by domain"),
    limit: int = Query(100, ge=1, le=1000),
    offset: int = Query(0, ge=0),
):
    """
    List logged disagreements from the Disagreement Map.

    Each entry represents a specific instance where two models
    fundamentally disagreed on a response.
    """
    db = SessionLocal()
    try:
        results = disagreement_store.get_disagreements(
            db, domain=domain, limit=limit, offset=offset
        )
        return results
    finally:
        db.close()


@router.get("/summary", response_model=AnalyticsSummary)
async def analytics_summary(
    domain: Optional[str] = Query(None, description="Filter by domain"),
):
    """
    Aggregated analytics from the Disagreement Map.

    Shows disagreement rates, top conflict domains, most unreliable
    model pairs, and risk distribution across all validations.
    """
    db = SessionLocal()
    try:
        return disagreement_store.get_analytics_summary(db, domain=domain)
    finally:
        db.close()
