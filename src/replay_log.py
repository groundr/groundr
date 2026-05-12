"""
Groundr Decision Replay Log.

Writes an immutable audit row to `verification_decisions` for every
/v1/verify call. Exported JSON bundles per tenant are built from these
rows for governance / regulatory review.

Operational logs (latency, counts, provider identity) live in the main
fields; full atom/evidence payloads live in JSON columns so legal can
retrieve exactly what the policy engine saw at decision time.
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from typing import Any, Optional

from sqlalchemy.orm import Session

from api.database import VerificationDecisionRecord
from .verify_schemas import VerificationMode, VerifyResponse


def _model_list(response: VerifyResponse) -> list[str]:
    return list(response.models_used or [])


def write_decision(
    db: Session,
    response: VerifyResponse,
    tenant_id: Optional[str],
    api_key_id: Optional[str],
    mode_requested: VerificationMode,
    domain: str,
) -> int:
    """Persist an immutable decision record. Returns DB id."""
    record = VerificationDecisionRecord(
        run_id=response.run_id,
        tenant_id=tenant_id,
        api_key_id=api_key_id,
        timestamp=response.created_at or datetime.now(timezone.utc),
        schema_version=response.schema_version,
        policy_version=response.policy.version,
        atomizer_version=response.atomizer_version,
        domain=domain,
        risk_class=response.policy.domain_risk_class.value,
        mode_requested=mode_requested.value,
        mode_used=response.policy.mode_used.value,
        escalated=response.policy.escalated,
        safe_to_display=response.safe_to_display,
        risk_level=response.risk_level.value,
        recommended_action=response.recommended_action.value,
        atoms_json=json.dumps([a.model_dump(mode="json") for a in response.atoms]),
        atom_verdicts_json=json.dumps([v.model_dump(mode="json") for v in response.atom_verdicts]),
        evidence_json=json.dumps([e.model_dump(mode="json") for e in response.evidence]),
        rules_fired_json=json.dumps(response.policy.rules_fired),
        failure_modes_json=json.dumps([f.model_dump(mode="json") for f in response.failure_modes]),
        models_used_json=json.dumps(_model_list(response)),
        latency_ms=response.latency_ms,
        cost_estimate_cents=response.cost_estimate_cents,
    )
    db.add(record)
    db.commit()
    db.refresh(record)
    return record.id


def note_user_override(
    db: Session,
    run_id: str,
    user_action_taken: str,
) -> bool:
    """
    Record whether the user followed or ignored the recommended_action.
    Used by the override-rate KPI.
    """
    row = (
        db.query(VerificationDecisionRecord)
        .filter(VerificationDecisionRecord.run_id == run_id)
        .first()
    )
    if row is None:
        return False
    row.user_action_taken = user_action_taken
    row.override_noted_at = datetime.now(timezone.utc)
    db.commit()
    return True


def tenant_audit_bundle(
    db: Session, tenant_id: str, since: Optional[datetime] = None
) -> list[dict[str, Any]]:
    q = db.query(VerificationDecisionRecord).filter(
        VerificationDecisionRecord.tenant_id == tenant_id,
    )
    if since is not None:
        q = q.filter(VerificationDecisionRecord.timestamp >= since)
    q = q.order_by(VerificationDecisionRecord.timestamp.asc())
    out: list[dict[str, Any]] = []
    for row in q.all():
        out.append({
            "run_id": row.run_id,
            "timestamp": row.timestamp.isoformat() if row.timestamp else None,
            "schema_version": row.schema_version,
            "policy_version": row.policy_version,
            "atomizer_version": row.atomizer_version,
            "domain": row.domain,
            "risk_class": row.risk_class,
            "mode_requested": row.mode_requested,
            "mode_used": row.mode_used,
            "escalated": row.escalated,
            "safe_to_display": row.safe_to_display,
            "risk_level": row.risk_level,
            "recommended_action": row.recommended_action,
            "rules_fired": json.loads(row.rules_fired_json or "[]"),
            "failure_modes": json.loads(row.failure_modes_json or "[]"),
            "atoms": json.loads(row.atoms_json or "[]"),
            "atom_verdicts": json.loads(row.atom_verdicts_json or "[]"),
            "evidence": json.loads(row.evidence_json or "[]"),
            "user_action_taken": row.user_action_taken,
            "override_noted_at": row.override_noted_at.isoformat() if row.override_noted_at else None,
        })
    return out


__all__ = [
    "write_decision",
    "note_user_override",
    "tenant_audit_bundle",
]
