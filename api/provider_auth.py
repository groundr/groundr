"""
Provider-isolated authentication for the Provider Feedback Reports API.

A provider token grants read access ONLY to that provider's own external
report. Cross-provider reads are impossible by design (the token's
`provider` field scopes every query).
"""

from __future__ import annotations

import hashlib
import secrets
from datetime import datetime, timezone
from typing import Optional

from fastapi import Depends, HTTPException, Security
from fastapi.security import APIKeyHeader
from sqlalchemy.orm import Session

from api.database import ProviderTokenRecord, get_db

PROVIDER_TOKEN_HEADER = APIKeyHeader(name="X-Provider-Token", auto_error=False)


def _hash(token: str) -> str:
    return hashlib.sha256(token.encode("utf-8")).hexdigest()


def issue_provider_token(
    db: Session,
    provider: str,
    contact_email: Optional[str] = None,
) -> str:
    """Create and return a raw provider token (shown once)."""
    raw = f"grv-prov-{secrets.token_urlsafe(32)}"
    h = _hash(raw)
    existing = (
        db.query(ProviderTokenRecord)
        .filter(ProviderTokenRecord.provider == provider)
        .first()
    )
    if existing:
        existing.token_hash = h
        existing.contact_email = contact_email
        existing.is_active = True
    else:
        db.add(ProviderTokenRecord(
            provider=provider,
            token_hash=h,
            contact_email=contact_email,
            is_active=True,
        ))
    db.commit()
    return raw


def authenticate_provider(
    token: Optional[str] = Security(PROVIDER_TOKEN_HEADER),
    db: Session = Depends(get_db),
) -> str:
    """FastAPI dependency that returns the authenticated provider name."""
    if not token:
        raise HTTPException(status_code=401, detail="Provider token required")
    h = _hash(token)
    row = (
        db.query(ProviderTokenRecord)
        .filter(ProviderTokenRecord.token_hash == h, ProviderTokenRecord.is_active == True)
        .first()
    )
    if row is None:
        raise HTTPException(status_code=401, detail="Invalid provider token")
    row.last_used = datetime.now(timezone.utc)
    db.commit()
    return row.provider


__all__ = [
    "authenticate_provider",
    "issue_provider_token",
    "PROVIDER_TOKEN_HEADER",
]
