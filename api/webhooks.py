"""
Groundr Webhook System — Keep customers in the operational loop 24/7.

Customers register a URL and get notified when Groundr detects:
  - High-risk verification results
  - Model performance degradation
  - New failure patterns
  - Agent trust changes

Endpoints:
  POST /webhooks/register       → Register a webhook URL
  GET  /webhooks                → List registered webhooks
  DELETE /webhooks/{webhook_id} → Remove a webhook
  POST /webhooks/test           → Send a test event
"""

from __future__ import annotations

import hashlib
import hmac
import json
import uuid
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional

import httpx
from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel, Field
from sqlalchemy import Boolean, Column, DateTime, Integer, String, Text
from sqlalchemy.orm import Session

from api.auth import validate_api_key
from api.database import Base, db_engine, get_db, ApiKeyRecord

router = APIRouter(prefix="/webhooks", tags=["Webhooks"])


# ---------------------------------------------------------------------------
# ORM Model
# ---------------------------------------------------------------------------

class WebhookRecord(Base):
    """Registered webhook endpoint."""
    __tablename__ = "webhooks"

    id = Column(Integer, primary_key=True, autoincrement=True)
    webhook_id = Column(String(64), unique=True, nullable=False, index=True)
    url = Column(Text, nullable=False)
    secret = Column(String(128), nullable=False)
    events_json = Column(Text, default="[]")
    domain_filter = Column(String(128), nullable=True)
    is_active = Column(Boolean, default=True)
    api_key_hash = Column(String(256), nullable=True, index=True)
    created_at = Column(DateTime, default=lambda: datetime.now(timezone.utc))
    last_triggered = Column(DateTime, nullable=True)
    failure_count = Column(Integer, default=0)


# Create the table
Base.metadata.create_all(bind=db_engine)


# ---------------------------------------------------------------------------
# Schemas
# ---------------------------------------------------------------------------

class WebhookRegisterRequest(BaseModel):
    url: str = Field(description="The URL to receive webhook events")
    events: List[str] = Field(
        default_factory=lambda: ["high_risk_detected"],
        description="Events to subscribe to: high_risk_detected, model_degradation, new_failure_pattern, agent_trust_change",
    )
    domain_filter: Optional[str] = Field(
        default=None,
        description="Only receive events for this domain (e.g., 'finance')",
    )


class WebhookResponse(BaseModel):
    webhook_id: str
    url: str
    events: List[str]
    domain_filter: Optional[str]
    secret: str = Field(description="Use this to verify webhook signatures (shown only once)")
    is_active: bool = True


class WebhookListItem(BaseModel):
    webhook_id: str
    url: str
    events: List[str]
    domain_filter: Optional[str]
    is_active: bool
    last_triggered: Optional[str]
    failure_count: int


# ---------------------------------------------------------------------------
# Valid Events
# ---------------------------------------------------------------------------

VALID_EVENTS = {
    "high_risk_detected",
    "model_degradation",
    "new_failure_pattern",
    "agent_trust_change",
    "verification_complete",
}


# ---------------------------------------------------------------------------
# Endpoints
# ---------------------------------------------------------------------------

@router.post("/register", response_model=WebhookResponse)
async def register_webhook(
    payload: WebhookRegisterRequest,
    api_key: Optional[ApiKeyRecord] = Depends(validate_api_key),
    db: Session = Depends(get_db),
) -> WebhookResponse:
    """Register a new webhook URL to receive Groundr events."""
    # Validate events
    invalid = set(payload.events) - VALID_EVENTS
    if invalid:
        raise HTTPException(
            status_code=400,
            detail=f"Invalid events: {invalid}. Valid: {VALID_EVENTS}",
        )

    if not payload.url.startswith(("https://", "http://")):
        raise HTTPException(status_code=400, detail="Webhook URL must start with https:// or http://")

    webhook_id = f"wh_{uuid.uuid4().hex[:12]}"
    secret = f"whsec_{uuid.uuid4().hex}"

    record = WebhookRecord(
        webhook_id=webhook_id,
        url=payload.url,
        secret=hashlib.sha256(secret.encode()).hexdigest(),
        events_json=json.dumps(payload.events),
        domain_filter=payload.domain_filter,
        api_key_hash=api_key.key_hash if api_key else None,
    )
    db.add(record)
    db.commit()

    return WebhookResponse(
        webhook_id=webhook_id,
        url=payload.url,
        events=payload.events,
        domain_filter=payload.domain_filter,
        secret=secret,
    )


@router.get("", response_model=List[WebhookListItem])
async def list_webhooks(
    api_key: Optional[ApiKeyRecord] = Depends(validate_api_key),
    db: Session = Depends(get_db),
) -> List[WebhookListItem]:
    """List all registered webhooks."""
    query = db.query(WebhookRecord)
    if api_key:
        query = query.filter(WebhookRecord.api_key_hash == api_key.key_hash)
    records = query.all()

    return [
        WebhookListItem(
            webhook_id=r.webhook_id,
            url=r.url,
            events=json.loads(r.events_json) if r.events_json else [],
            domain_filter=r.domain_filter,
            is_active=r.is_active,
            last_triggered=r.last_triggered.isoformat() if r.last_triggered else None,
            failure_count=r.failure_count or 0,
        )
        for r in records
    ]


@router.delete("/{webhook_id}")
async def delete_webhook(
    webhook_id: str,
    api_key: Optional[ApiKeyRecord] = Depends(validate_api_key),
    db: Session = Depends(get_db),
) -> dict:
    """Remove a registered webhook."""
    record = db.query(WebhookRecord).filter(WebhookRecord.webhook_id == webhook_id).first()
    if not record:
        raise HTTPException(status_code=404, detail="Webhook not found")
    db.delete(record)
    db.commit()
    return {"webhook_id": webhook_id, "deleted": True}


@router.post("/test")
async def test_webhook(
    webhook_id: str,
    db: Session = Depends(get_db),
) -> dict:
    """Send a test event to a registered webhook."""
    record = db.query(WebhookRecord).filter(WebhookRecord.webhook_id == webhook_id).first()
    if not record:
        raise HTTPException(status_code=404, detail="Webhook not found")

    test_payload = {
        "event": "test",
        "webhook_id": webhook_id,
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "message": "This is a test event from Groundr.",
    }

    success = await _deliver_webhook(record, test_payload, db)
    return {"webhook_id": webhook_id, "delivered": success}


# ---------------------------------------------------------------------------
# Delivery Engine
# ---------------------------------------------------------------------------

async def dispatch_event(
    db: Session,
    event_type: str,
    payload: Dict[str, Any],
    domain: Optional[str] = None,
) -> int:
    """
    Dispatch an event to all matching webhooks. Called internally by
    verification endpoints after a notable event.

    Returns the number of webhooks notified.
    """
    query = db.query(WebhookRecord).filter(WebhookRecord.is_active == True)
    records = query.all()

    delivered = 0
    for record in records:
        # Check event subscription
        subscribed_events = json.loads(record.events_json) if record.events_json else []
        if event_type not in subscribed_events:
            continue

        # Check domain filter
        if record.domain_filter and domain and record.domain_filter != domain:
            continue

        event_payload = {
            "event": event_type,
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "data": payload,
        }

        success = await _deliver_webhook(record, event_payload, db)
        if success:
            delivered += 1

    return delivered


async def _deliver_webhook(
    record: WebhookRecord,
    payload: Dict[str, Any],
    db: Session,
) -> bool:
    """Deliver a single webhook event. Returns True on success."""
    try:
        body = json.dumps(payload)
        signature = hmac.new(
            record.secret.encode(),
            body.encode(),
            hashlib.sha256,
        ).hexdigest()

        async with httpx.AsyncClient(timeout=10.0) as client:
            resp = await client.post(
                record.url,
                content=body,
                headers={
                    "Content-Type": "application/json",
                    "X-Groundr-Signature": signature,
                    "X-Groundr-Event": payload.get("event", "unknown"),
                },
            )

        record.last_triggered = datetime.now(timezone.utc)
        if resp.status_code >= 400:
            record.failure_count = (record.failure_count or 0) + 1
            # Disable after 10 consecutive failures
            if record.failure_count >= 10:
                record.is_active = False
            db.commit()
            return False

        record.failure_count = 0
        db.commit()
        return True

    except Exception:
        record.failure_count = (record.failure_count or 0) + 1
        if record.failure_count >= 10:
            record.is_active = False
        db.commit()
        return False
