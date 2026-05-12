"""
Groundr Compliance Reporter — Generates downloadable audit reports.

Transforms raw verification_decisions and disagreement_logs into
structured reports that compliance officers can present to regulators.

Public surface:
  GET /compliance/audit            → JSON audit summary
  GET /compliance/audit/export     → CSV download
  GET /compliance/policies         → Available domain policy packs
  GET /compliance/policies/{name}  → View a specific policy pack
"""

from __future__ import annotations

import csv
import io
import os
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

import yaml
from fastapi import APIRouter, Depends, Query
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field
from sqlalchemy import func
from sqlalchemy.orm import Session

from api.database import (
    DisagreementLog,
    ValidationLog,
    VerificationDecisionRecord,
    get_db,
)

router = APIRouter(prefix="/compliance", tags=["Compliance & Audit"])

POLICIES_DIR = Path(__file__).resolve().parent.parent / "config" / "policies"


# ---------------------------------------------------------------------------
# Schemas
# ---------------------------------------------------------------------------

class AuditSummary(BaseModel):
    """High-level compliance audit summary."""
    report_period: str
    generated_at: str
    total_verifications: int = 0
    total_disagreements: int = 0
    total_blocked: int = 0
    total_shown: int = 0
    total_human_review: int = 0
    disagreement_rate: float = 0.0
    block_rate: float = 0.0
    risk_breakdown: Dict[str, int] = Field(default_factory=dict)
    domain_breakdown: Dict[str, int] = Field(default_factory=dict)
    top_failure_domains: List[str] = Field(default_factory=list)
    policy_version: str = "1.0.0"
    compliance_notes: List[str] = Field(default_factory=list)


class PolicyPackInfo(BaseModel):
    """Summary of a domain policy pack."""
    name: str
    filename: str
    version: str
    description: str
    domains_covered: List[str]
    risk_levels: Dict[str, str]
    compliance_notes: List[str] = Field(default_factory=list)


# ---------------------------------------------------------------------------
# Audit Endpoints
# ---------------------------------------------------------------------------

@router.get("/audit", response_model=AuditSummary)
async def audit_summary(
    since_days: int = Query(default=30, ge=1, le=365, description="Report period in days"),
    domain: Optional[str] = Query(default=None, description="Filter by domain"),
    db: Session = Depends(get_db),
) -> AuditSummary:
    """
    Generate a compliance audit summary for the specified period.
    Suitable for regulatory reporting and internal governance review.
    """
    since = datetime.now(timezone.utc) - timedelta(days=since_days)

    # Query validation logs
    val_query = db.query(ValidationLog).filter(ValidationLog.timestamp >= since)
    if domain:
        val_query = val_query.filter(ValidationLog.domain == domain)
    val_logs = val_query.all()

    # Query disagreement logs
    dis_query = db.query(DisagreementLog).filter(DisagreementLog.timestamp >= since)
    if domain:
        dis_query = dis_query.filter(DisagreementLog.domain == domain)
    dis_count = dis_query.count()

    # Query verification decisions (v1 pipeline)
    dec_query = db.query(VerificationDecisionRecord).filter(
        VerificationDecisionRecord.created_at >= since
    )
    decisions = dec_query.all()

    total = len(val_logs)
    blocked = sum(1 for d in decisions if d.recommended_action == "BLOCK")
    shown = sum(1 for d in decisions if d.recommended_action == "SHOW")
    human_review = sum(1 for d in decisions if d.recommended_action == "HUMAN_REVIEW")

    # Risk breakdown
    risk_breakdown: Dict[str, int] = {}
    domain_breakdown: Dict[str, int] = {}
    for v in val_logs:
        risk = v.risk_level or "UNKNOWN"
        risk_breakdown[risk] = risk_breakdown.get(risk, 0) + 1
        dom = v.domain or "general"
        domain_breakdown[dom] = domain_breakdown.get(dom, 0) + 1

    # Top failure domains (highest disagreement rates)
    domain_disagree: Dict[str, int] = {}
    for d in dis_query.all():
        dom = d.domain or "general"
        domain_disagree[dom] = domain_disagree.get(dom, 0) + 1

    top_failures = sorted(domain_disagree.keys(), key=lambda k: domain_disagree[k], reverse=True)[:5]

    period_str = f"{since.strftime('%Y-%m-%d')} to {datetime.now(timezone.utc).strftime('%Y-%m-%d')}"

    return AuditSummary(
        report_period=period_str,
        generated_at=datetime.now(timezone.utc).isoformat(),
        total_verifications=total,
        total_disagreements=dis_count,
        total_blocked=blocked,
        total_shown=shown,
        total_human_review=human_review,
        disagreement_rate=round(dis_count / max(1, total), 4),
        block_rate=round(blocked / max(1, len(decisions)), 4),
        risk_breakdown=risk_breakdown,
        domain_breakdown=domain_breakdown,
        top_failure_domains=top_failures,
        compliance_notes=[
            "All verification decisions are immutable and timestamped.",
            "Disagreement logs include full model outputs for audit review.",
            "Policy version is tracked per decision for reproducibility.",
        ],
    )


@router.get("/audit/export")
async def export_audit_csv(
    since_days: int = Query(default=30, ge=1, le=365),
    domain: Optional[str] = Query(default=None),
    db: Session = Depends(get_db),
):
    """Download the audit trail as a CSV file for regulatory submission."""
    since = datetime.now(timezone.utc) - timedelta(days=since_days)

    val_query = db.query(ValidationLog).filter(ValidationLog.timestamp >= since)
    if domain:
        val_query = val_query.filter(ValidationLog.domain == domain)
    val_logs = val_query.order_by(ValidationLog.timestamp.desc()).all()

    # Build CSV
    output = io.StringIO()
    writer = csv.writer(output)
    writer.writerow([
        "timestamp", "query", "domain", "risk_level", "confidence",
        "models_queried", "sources_found", "safe_to_display", "latency_ms",
    ])

    for v in val_logs:
        writer.writerow([
            v.timestamp.isoformat() if v.timestamp else "",
            (v.query or "")[:100],
            v.domain or "general",
            v.risk_level or "UNKNOWN",
            v.confidence_score or 0.0,
            v.models_queried or 0,
            v.sources_found or 0,
            v.safe_to_display if hasattr(v, "safe_to_display") else "N/A",
            v.latency_ms or 0,
        ])

    output.seek(0)
    filename = f"groundr_audit_{datetime.now(timezone.utc).strftime('%Y%m%d')}.csv"

    return StreamingResponse(
        iter([output.getvalue()]),
        media_type="text/csv",
        headers={"Content-Disposition": f"attachment; filename={filename}"},
    )


# ---------------------------------------------------------------------------
# Policy Pack Endpoints
# ---------------------------------------------------------------------------

@router.get("/policies", response_model=List[PolicyPackInfo])
async def list_policy_packs() -> List[PolicyPackInfo]:
    """List all available domain-specific policy packs."""
    packs = []

    if not POLICIES_DIR.exists():
        return packs

    for yaml_file in sorted(POLICIES_DIR.glob("*.yaml")):
        try:
            with open(yaml_file, "r", encoding="utf-8") as f:
                data = yaml.safe_load(f)

            meta = data.get("metadata", {})
            risk_map = data.get("domain_risk_map", {})

            packs.append(PolicyPackInfo(
                name=meta.get("name", yaml_file.stem),
                filename=yaml_file.name,
                version=meta.get("version", "1.0.0"),
                description=meta.get("description", ""),
                domains_covered=list(risk_map.keys()),
                risk_levels=risk_map,
                compliance_notes=meta.get("compliance_notes", []),
            ))
        except Exception:
            continue

    return packs


@router.get("/policies/{pack_name}")
async def get_policy_pack(pack_name: str) -> dict:
    """View the full configuration of a specific policy pack."""
    # Sanitize filename
    safe_name = pack_name.replace("/", "").replace("\\", "").replace("..", "")
    if not safe_name.endswith(".yaml"):
        safe_name += ".yaml"

    filepath = POLICIES_DIR / safe_name
    if not filepath.exists():
        from fastapi import HTTPException
        raise HTTPException(status_code=404, detail=f"Policy pack '{pack_name}' not found")

    with open(filepath, "r", encoding="utf-8") as f:
        data = yaml.safe_load(f)

    return {"pack_name": pack_name, "config": data}
