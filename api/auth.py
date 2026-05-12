"""
RNP Auth — API Key authentication, Email OTP, and session management.

Provides FastAPI dependency injection for securing endpoints.
API keys are stored hashed in the database.
Sessions expire after 30 minutes of inactivity.
"""

from __future__ import annotations

import hashlib
import secrets
import time
from datetime import datetime, timedelta, timezone
from typing import Optional

import jwt
from fastapi import APIRouter, Depends, HTTPException, Security, status, Form, Response, Request
from fastapi.responses import RedirectResponse, JSONResponse
from fastapi.security import APIKeyHeader, OAuth2PasswordBearer
from pydantic import BaseModel, EmailStr
from passlib.context import CryptContext

from api.database import ApiKeyRecord, UserRecord, OtpCodeRecord, SessionLocal, get_db
from api.email_utils import generate_otp, hash_otp, send_otp_email, OTP_EXPIRY_MINUTES
from src.config import settings

# --- Security Config ---
PWD_CONTEXT = CryptContext(schemes=["pbkdf2_sha256", "bcrypt"], deprecated="auto")
OAUTH2_SCHEME = OAuth2PasswordBearer(tokenUrl="/auth/login", auto_error=False)
SECRET_KEY = settings.secret_key
ALGORITHM = "HS256"
ACCESS_TOKEN_EXPIRE_MINUTES = 30  # 30-minute session timeout

# Header-based API key
API_KEY_HEADER = APIKeyHeader(name="X-API-Key", auto_error=False)


# ---------------------------------------------------------------------------
# Password & JWT Helpers
# ---------------------------------------------------------------------------

def hash_password(password: str) -> str:
    """Hash a plain-text password."""
    return PWD_CONTEXT.hash(password)


def verify_password(plain_password: str, hashed_password: str) -> bool:
    """Verify a plain-text password against a hash."""
    return PWD_CONTEXT.verify(plain_password, hashed_password)


def create_access_token(data: dict, expires_delta: Optional[timedelta] = None) -> str:
    """Generate a JWT access token."""
    to_encode = data.copy()
    if expires_delta:
        expire = datetime.now(timezone.utc) + expires_delta
    else:
        expire = datetime.now(timezone.utc) + timedelta(minutes=ACCESS_TOKEN_EXPIRE_MINUTES)
    to_encode.update({"exp": expire})
    return jwt.encode(to_encode, SECRET_KEY, algorithm=ALGORITHM)


async def get_current_user(
    request: Request,
    token: Optional[str] = Depends(OAUTH2_SCHEME),
    db: SessionLocal = Depends(get_db)
) -> Optional[UserRecord]:
    """Dependency injection to get the currently logged-in user from JWT or Cookie."""
    # 1. Try Header (Standard API)
    if not token:
        # 2. Try Cookie (Web Dashboard)
        token = request.cookies.get("access_token")

    if not token:
        return None
    
    try:
        payload = jwt.decode(token, SECRET_KEY, algorithms=[ALGORITHM])
        email: str = payload.get("sub")
        if email is None:
            return None
    except jwt.ExpiredSignatureError:
        # Token expired → session timed out
        return None
    except jwt.PyJWTError as e:
        print(f"JWT Auth Error: {str(e)}")
        return None

    user = db.query(UserRecord).filter(UserRecord.email == email).first()
    if not user:
        print(f"Auth User Not Found: {email}")
    return user


router = APIRouter(prefix="/auth", tags=["Authentication"])


# ---------------------------------------------------------------------------
# Schemas
# ---------------------------------------------------------------------------

class UserSignup(BaseModel):
    email: EmailStr
    password: str
    full_name: Optional[str] = None


class UserLogin(BaseModel):
    email: EmailStr
    password: str


class Token(BaseModel):
    access_token: str
    token_type: str


class OTPVerifyRequest(BaseModel):
    email: EmailStr
    code: str


# ---------------------------------------------------------------------------
# OTP Helpers
# ---------------------------------------------------------------------------

def _store_otp(db, email: str, code: str) -> None:
    """Store a hashed OTP in the database."""
    from datetime import datetime, timedelta, timezone
    # Invalidate any existing unused OTPs for this email
    db.query(OtpCodeRecord).filter(
        OtpCodeRecord.email == email,
        OtpCodeRecord.is_used == False
    ).update({"is_used": True})
    
    record = OtpCodeRecord(
        email=email,
        code_hash=hash_otp(code),
        expires_at=datetime.now(timezone.utc) + timedelta(minutes=OTP_EXPIRY_MINUTES),
    )
    db.add(record)
    db.commit()


def _verify_otp(db, email: str, code: str) -> bool:
    """Verify an OTP code. Marks it as used on success."""
    code_hash = hash_otp(code)
    record = db.query(OtpCodeRecord).filter(
        OtpCodeRecord.email == email,
        OtpCodeRecord.code_hash == code_hash,
        OtpCodeRecord.is_used == False,
        OtpCodeRecord.expires_at > datetime.now(timezone.utc),
    ).first()
    
    if record:
        record.is_used = True
        db.commit()
        return True
    return False


# ---------------------------------------------------------------------------
# API Endpoints
# ---------------------------------------------------------------------------

@router.post("/signup", response_model=Token)
async def signup(payload: UserSignup, db: SessionLocal = Depends(get_db)):
    """Register a new user and return an access token."""
    email_lower = payload.email.lower()
    existing_user = db.query(UserRecord).filter(UserRecord.email == email_lower).first()
    if existing_user:
        raise HTTPException(status_code=400, detail="Email already registered")
    
    hashed_pwd = hash_password(payload.password)
    user = UserRecord(
        email=email_lower,
        hashed_password=hashed_pwd,
        full_name=payload.full_name,
        is_verified=False,
    )
    db.add(user)
    db.commit()
    db.refresh(user)
    
    # Send OTP
    otp_code = generate_otp()
    _store_otp(db, email_lower, otp_code)
    send_otp_email(email_lower, otp_code)
    
    access_token = create_access_token(data={"sub": user.email})
    return {"access_token": access_token, "token_type": "bearer"}


@router.post("/login", response_model=Token)
async def login(payload: UserLogin, db: SessionLocal = Depends(get_db)):
    """Authenticate user and return an access token."""
    user = db.query(UserRecord).filter(UserRecord.email.ilike(payload.email)).first()
    if not user or not verify_password(payload.password, user.hashed_password):
        raise HTTPException(status_code=401, detail="Incorrect email or password")
    
    access_token = create_access_token(data={"sub": user.email})
    return {"access_token": access_token, "token_type": "bearer"}


# ---------------------------------------------------------------------------
# Web Form Endpoints (for the UI)
# ---------------------------------------------------------------------------

@router.post("/web/signup")
async def web_signup(
    email: str = Form(...),
    password: str = Form(...),
    full_name: Optional[str] = Form(None),
    db: SessionLocal = Depends(get_db)
):
    """Handle signup from web form. Creates user, sends OTP, redirects to verify page."""
    try:
        email_lower = email.lower()
        existing_user = db.query(UserRecord).filter(UserRecord.email == email_lower).first()
        if existing_user:
            return RedirectResponse(url="/signup?error=Email already exists", status_code=303)
        
        hashed_pwd = hash_password(password)
        user = UserRecord(
            email=email_lower,
            hashed_password=hashed_pwd,
            full_name=full_name,
            is_verified=False,
        )
        db.add(user)
        db.commit()
        db.refresh(user)
        
        # Generate and send OTP
        otp_code = generate_otp()
        _store_otp(db, email_lower, otp_code)
        email_sent = send_otp_email(email_lower, otp_code)
        
        if not email_sent:
            return RedirectResponse(
                url=f"/signup?error=Failed to send verification email. Please try again.",
                status_code=303,
            )
        
        # Redirect to OTP verification page (don't log in yet)
        return RedirectResponse(url=f"/verify-email?email={email_lower}", status_code=303)
    except Exception as e:
        return RedirectResponse(url=f"/signup?error={str(e)}", status_code=303)


@router.post("/web/verify-otp")
async def web_verify_otp(
    email: str = Form(...),
    otp_code: str = Form(...),
    db: SessionLocal = Depends(get_db)
):
    """Verify the OTP code from the web form. On success, mark user verified and log in."""
    email_lower = email.lower()
    
    if not _verify_otp(db, email_lower, otp_code):
        return RedirectResponse(
            url=f"/verify-email?email={email_lower}&error=Invalid or expired code. Please try again.",
            status_code=303,
        )
    
    # Mark user as verified
    user = db.query(UserRecord).filter(UserRecord.email == email_lower).first()
    if user:
        user.is_verified = True
        db.commit()
    
    # Create session token (30 minutes)
    token = create_access_token(data={"sub": email_lower})
    response = RedirectResponse(url="/dashboard", status_code=303)
    response.set_cookie(
        key="access_token",
        value=token,
        httponly=True,
        path="/",
        max_age=ACCESS_TOKEN_EXPIRE_MINUTES * 60,  # 30 minutes
    )
    return response


@router.post("/web/resend-otp")
async def web_resend_otp(
    email: str = Form(...),
    db: SessionLocal = Depends(get_db)
):
    """Resend the OTP verification email."""
    email_lower = email.lower()
    
    user = db.query(UserRecord).filter(UserRecord.email == email_lower).first()
    if not user:
        return RedirectResponse(
            url=f"/verify-email?email={email_lower}&error=Account not found.",
            status_code=303,
        )
    
    if user.is_verified:
        return RedirectResponse(url="/login", status_code=303)
    
    otp_code = generate_otp()
    _store_otp(db, email_lower, otp_code)
    email_sent = send_otp_email(email_lower, otp_code)
    
    msg = "success=A new code has been sent to your email." if email_sent else "error=Failed to send email. Try again."
    return RedirectResponse(url=f"/verify-email?email={email_lower}&{msg}", status_code=303)


@router.post("/web/login")
async def web_login(
    email: str = Form(...),
    password: str = Form(...),
    db: SessionLocal = Depends(get_db)
):
    """Handle login from web form."""
    user = db.query(UserRecord).filter(UserRecord.email.ilike(email)).first()
    if not user or not verify_password(password, user.hashed_password):
        return RedirectResponse(url="/login?error=Invalid email or password", status_code=303)
    
    # Check if email is verified
    if not user.is_verified:
        # Send a new OTP and redirect to verify
        otp_code = generate_otp()
        _store_otp(db, user.email, otp_code)
        send_otp_email(user.email, otp_code)
        return RedirectResponse(
            url=f"/verify-email?email={user.email}&error=Please verify your email first. A new code has been sent.",
            status_code=303,
        )
    
    # 30-minute session
    token = create_access_token(data={"sub": user.email})
    response = RedirectResponse(url="/dashboard", status_code=303)
    response.set_cookie(
        key="access_token",
        value=token,
        httponly=True,
        path="/",
        max_age=ACCESS_TOKEN_EXPIRE_MINUTES * 60,  # 30 minutes
    )
    return response


@router.get("/logout")
async def logout():
    """Clear the session cookie and redirect to home."""
    response = RedirectResponse(url="/", status_code=303)
    response.delete_cookie("access_token")
    return response


# ---------------------------------------------------------------------------
# User Dashboard Logic
# ---------------------------------------------------------------------------

@router.post("/keys/generate")
async def web_generate_key(
    user: UserRecord = Depends(get_current_user),
    db: SessionLocal = Depends(get_db)
):
    """Generate a new RNP API key for the logged-in user."""
    if not user:
        raise HTTPException(status_code=401, detail="Not authenticated")
    
    key_info = create_api_key(
        organization=user.full_name or user.email,
        user_id=user.id,
        tier=user.tier,
    )
    return key_info


# ---------------------------------------------------------------------------
# API Key Logic
# ---------------------------------------------------------------------------

def _hash_key(key: str) -> str:
    """SHA-256 hash of an API key for secure storage."""
    return hashlib.sha256(key.encode()).hexdigest()


def generate_api_key() -> str:
    """Generate a new random API key."""
    return f"rnp_{secrets.token_urlsafe(32)}"


def create_api_key(
    organization: str,
    user_id: Optional[int] = None,
    tier: str = "free",
    rate_limit: int = 100,
) -> dict:
    """Create and persist a new API key. Returns the raw key (only shown once)."""
    raw_key = generate_api_key()
    key_hash = _hash_key(raw_key)

    db = next(get_db())
    try:
        record = ApiKeyRecord(
            user_id=user_id,
            key_hash=key_hash,
            organization=organization,
            tier=tier,
            rate_limit=rate_limit,
        )
        # Deactivate old keys for this user if specified (Fix 9)
        if user_id:
            db.query(ApiKeyRecord).filter(
                ApiKeyRecord.user_id == user_id,
                ApiKeyRecord.is_active == True
            ).update({"is_active": False})

        db.add(record)
        db.commit()
        db.refresh(record)
        return {
            "api_key": raw_key,
            "organization": organization,
            "tier": tier,
            "rate_limit": rate_limit,
            "id": record.id,
        }
    finally:
        db.close()


def validate_api_key(
    api_key: Optional[str] = Security(API_KEY_HEADER),
    db: SessionLocal = Depends(get_db),
) -> Optional[ApiKeyRecord]:
    """
    FastAPI dependency for API key validation.

    In production (GROUNDR_ENV=production), a valid key is required.
    In development/test, anonymous access is allowed for ergonomic local runs.
    """
    import os

    if api_key is None:
        if os.getenv("GROUNDR_ENV", "development").lower() == "production":
            raise HTTPException(
                status_code=401,
                detail="API key required. Set the X-API-Key header.",
            )
        return None

    key_hash = _hash_key(api_key)
    # Use the injected db session instead of manual next(get_db)
    try:
        record = db.query(ApiKeyRecord).filter(
            ApiKeyRecord.key_hash == key_hash,
            ApiKeyRecord.is_active == True,
        ).first()

        if record is None:
            raise HTTPException(
                status_code=401,
                detail="Invalid or inactive API key",
            )

        # Reset counter if we're in a new month
        now = datetime.now(timezone.utc)
        if record.last_used and record.last_used.month != now.month:
            record.requests_this_month = 0

        # Check rate limit (monthly ceiling from per-minute rate)
        # Fix 15: Use a more reasonable monthly calculation OR stick to per-minute
        # For now, let's keep it as an aggregate but reduce the multiplier or use actual tier limits
        monthly_limit = record.rate_limit * 100 # Example: 100x the per-minute rate
        if record.requests_this_month > monthly_limit:
            raise HTTPException(
                status_code=429,
                detail=f"Monthly rate limit exceeded ({record.requests_this_month}/{monthly_limit}). "
                       f"Your tier allows {record.rate_limit} requests/minute.",
            )

        # Update usage
        record.requests_this_month += 1
        record.last_used = datetime.now(timezone.utc)
        db.commit()

        return record
    except Exception:
        raise
    # Session is handled by FastAPI dependency injection (Depends(get_db))
    # and will be closed at the end of the request.


def validate_api_key_demo(
    api_key: Optional[str] = Security(API_KEY_HEADER),
    db: SessionLocal = Depends(get_db),
) -> Optional[ApiKeyRecord]:
    """
    Lenient API key validation for public demo endpoints.

    Allows anonymous access even in production (so the web demo works
    without requiring users to generate an API key first).
    If a key IS provided, it is still validated normally.
    """
    if api_key is None:
        return None

    # Key was provided — validate it normally
    return validate_api_key(api_key, db)


def require_api_key(
    api_key: Optional[str] = Security(API_KEY_HEADER),
    db: SessionLocal = Depends(get_db),
) -> ApiKeyRecord:
    """
    Strict API key validation — rejects anonymous access.
    Use this for premium/enterprise endpoints.
    """
    if api_key is None:
        raise HTTPException(
            status_code=401,
            detail="API key required. Set the X-API-Key header.",
        )
    result = validate_api_key(api_key, db)
    if result is None:
        raise HTTPException(status_code=401, detail="Invalid API key")
    return result
