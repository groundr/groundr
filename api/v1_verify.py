"""
Groundr /v1 — The public Verify contract.

Endpoints:
  POST /v1/verify                  — Run verification, get structured verdict.
  POST /v1/verify/{run_id}/override — Record the user's action for override KPI.
  GET  /v1/audit/{tenant_id}       — Tenant-scoped audit bundle export.
  GET  /v1/kpis                    — Product KPIs (false-safe, interception, override rate).
  GET  /v1/providers/me/report     — Provider-facing external report (requires provider token).
  GET  /v1/health                  — Health check for the v1 stack.
"""

from __future__ import annotations

import json
from datetime import datetime, timedelta, timezone
from typing import Any, Optional

from fastapi import APIRouter, Depends, HTTPException, Query, Request
from sqlalchemy.orm import Session

from api.auth import validate_api_key, validate_api_key_demo
from api.database import (
    ApiKeyRecord,
    VerificationDecisionRecord,
    get_db,
)
from api.provider_auth import authenticate_provider
from src.byok import resolve_keys
from src.model_ledger import build_external_report
from src.replay_log import note_user_override, tenant_audit_bundle
from src.verify_orchestrator import verify as run_verify
from src.verify_schemas import (
    VERIFY_API_VERSION,
    VERIFY_SCHEMA_VERSION,
    RecommendedAction,
    VerifyRequest,
    VerifyResponse,
)

router = APIRouter(prefix="/v1", tags=["verify-v1"])


# ---------------------------------------------------------------------------
# /v1/verify
# ---------------------------------------------------------------------------

@router.post("/verify", response_model=VerifyResponse)
async def verify_endpoint(
    request: VerifyRequest,
    http_request: Request,
    db: Session = Depends(get_db),
    api_key: Optional[ApiKeyRecord] = Depends(validate_api_key_demo),
) -> VerifyResponse:
    """
    Main Verify contract. Returns a structured trust verdict — the host
    product should enforce `recommended_action` in its UI.
    """
    if not request.outputs:
        raise HTTPException(
            status_code=400,
            detail="outputs[] is required; at least one model draft must be supplied.",
        )
    keys = resolve_keys(http_request)
    try:
        return await run_verify(
            request=request,
            db=db,
            tenant_goggles=keys.goggles,
            api_key_id=(api_key.key_hash if api_key else None),
        )
    except Exception as exc:  # defensive: never leak tracebacks to callers
        import traceback
        traceback.print_exc()
        raise HTTPException(status_code=500, detail=f"verify_failed:{exc.__class__.__name__}") from exc


# ---------------------------------------------------------------------------
# /v1/verify/{run_id}/override
# ---------------------------------------------------------------------------

@router.post("/verify/{run_id}/override")
async def record_user_override(
    run_id: str,
    payload: dict,
    db: Session = Depends(get_db),
    api_key: Optional[ApiKeyRecord] = Depends(validate_api_key_demo),
) -> dict:
    """
    Host apps call this after the user acts on the verdict. Powers the override-rate KPI.

    Body: {"user_action_taken": "<string>"}. Typical values mirror `RecommendedAction` when the user followed
    Groundr: SHOW, SHOW_WITH_WARNING, EDIT_SUGGESTED, HUMAN_REVIEW, BLOCK. Use IGNORED when the user dismissed or
    overrode Groundr's guidance (not a verify response enum, but stored for analytics).
    """
    taken = (payload.get("user_action_taken") or "").upper()
    if not taken:
        raise HTTPException(status_code=400, detail="user_action_taken is required")
    ok = note_user_override(db=db, run_id=run_id, user_action_taken=taken)
    if not ok:
        raise HTTPException(status_code=404, detail="run_id not found")
    return {"run_id": run_id, "user_action_taken": taken, "recorded": True}


# ---------------------------------------------------------------------------
# /v1/audit/{tenant_id}
# ---------------------------------------------------------------------------

@router.get("/audit/{tenant_id}")
async def audit_bundle(
    tenant_id: str,
    since_days: int = Query(default=30, ge=1, le=365),
    db: Session = Depends(get_db),
    api_key: Optional[ApiKeyRecord] = Depends(validate_api_key),
) -> dict:
    """Governance export: everything the policy engine saw for this tenant."""
    since = datetime.now(timezone.utc) - timedelta(days=since_days)
    bundle = tenant_audit_bundle(db=db, tenant_id=tenant_id, since=since)
    return {
        "schema_version": VERIFY_SCHEMA_VERSION,
        "tenant_id": tenant_id,
        "since": since.isoformat(),
        "count": len(bundle),
        "decisions": bundle,
    }


# ---------------------------------------------------------------------------
# /v1/kpis
# ---------------------------------------------------------------------------

@router.get("/kpis")
async def kpis(
    since_days: int = Query(default=30, ge=1, le=365),
    db: Session = Depends(get_db),
    api_key: Optional[ApiKeyRecord] = Depends(validate_api_key_demo),
) -> dict[str, Any]:
    """Aggregate product KPIs for Groundr itself."""
    since = datetime.now(timezone.utc) - timedelta(days=since_days)
    q = db.query(VerificationDecisionRecord).filter(
        VerificationDecisionRecord.timestamp >= since
    )
    rows = q.all()
    total = len(rows)
    if total == 0:
        return {
            "period_days": since_days,
            "total_decisions": 0,
        }
    action_mix: dict[str, int] = {}
    risk_mix: dict[str, int] = {}
    interception = 0
    safe_count = 0
    overrides_recorded = 0
    override_ignored = 0
    false_safe = 0
    latencies: list[int] = []
    for r in rows:
        action_mix[r.recommended_action] = action_mix.get(r.recommended_action, 0) + 1
        risk_mix[r.risk_level] = risk_mix.get(r.risk_level, 0) + 1
        if r.risk_level in ("HIGH", "CRITICAL"):
            interception += 1
        if r.safe_to_display:
            safe_count += 1
        latencies.append(r.latency_ms or 0)
        if r.user_action_taken:
            overrides_recorded += 1
            if r.user_action_taken == "IGNORED":
                override_ignored += 1
            if r.safe_to_display and r.user_action_taken == "EDIT":
                false_safe += 1

    latencies.sort()
    p95 = latencies[int(len(latencies) * 0.95) - 1] if latencies else 0
    return {
        "period_days": since_days,
        "total_decisions": total,
        "safe_count": safe_count,
        "interception_rate": round(interception / total, 4),
        "action_mix": action_mix,
        "risk_mix": risk_mix,
        "latency_p95_ms": p95,
        "override_rate_ignored": round(override_ignored / overrides_recorded, 4) if overrides_recorded else None,
        "false_safe_rate": round(false_safe / safe_count, 4) if safe_count else None,
    }


# ---------------------------------------------------------------------------
# /v1/providers/me/report (provider-isolated feedback)
# ---------------------------------------------------------------------------

@router.get("/providers/me/report")
async def provider_report(
    provider: str = Depends(authenticate_provider),
    db: Session = Depends(get_db),
) -> dict[str, Any]:
    """
    Model-isolated, anonymized feedback for this provider only.
    The token's bound provider scopes the query; cross-provider reads
    are impossible by construction.
    """
    try:
        return build_external_report(db=db, provider=provider)
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"report_failed:{exc.__class__.__name__}") from exc


# ---------------------------------------------------------------------------
# /v1/health
# ---------------------------------------------------------------------------

@router.get("/health")
async def health() -> dict[str, Any]:
    from src.atoms import ATOMIZER_VERSION
    from src.policy_engine import policy_version
    return {
        "status": "ok",
        "api_version": VERIFY_API_VERSION,
        "schema_version": VERIFY_SCHEMA_VERSION,
        "policy_version": policy_version(),
        "atomizer_version": ATOMIZER_VERSION,
    }


__all__ = ["router"]
