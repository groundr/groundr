"""
Groundr — Email utilities for OTP verification.

Sends branded HTML emails from 'Groundr <impiyservices@gmail.com>'
using Gmail SMTP with an app-specific password.
"""

import hashlib
import random
import smtplib
import string
from datetime import datetime, timedelta, timezone
from email.mime.multipart import MIMEMultipart
from email.mime.text import MIMEText

# ---------------------------------------------------------------------------
# SMTP Credentials
# ---------------------------------------------------------------------------

SMTP_SERVER = "smtp.gmail.com"
SMTP_PORT = 465
SENDER_EMAIL = "impiyservices@gmail.com"
SENDER_PASSWORD = "kysi gwzm tbda jvnb"
SENDER_DISPLAY = "Groundr"

OTP_EXPIRY_MINUTES = 10


# ---------------------------------------------------------------------------
# OTP Generation
# ---------------------------------------------------------------------------

def generate_otp(length: int = 6) -> str:
    """Generate a numeric OTP code."""
    return "".join(random.choices(string.digits, k=length))


def hash_otp(code: str) -> str:
    """SHA-256 hash of an OTP code for secure DB storage."""
    return hashlib.sha256(code.encode()).hexdigest()


# ---------------------------------------------------------------------------
# Email Sending
# ---------------------------------------------------------------------------

def _build_otp_html(code: str) -> str:
    """Build a premium branded HTML email for the OTP."""
    return f"""
<!DOCTYPE html>
<html>
<head>
  <meta charset="UTF-8">
  <meta name="viewport" content="width=device-width, initial-scale=1.0">
</head>
<body style="margin:0; padding:0; background:#09090b; font-family:'Segoe UI',Roboto,Helvetica,Arial,sans-serif;">
  <table role="presentation" width="100%" cellspacing="0" cellpadding="0" style="background:#09090b;">
    <tr>
      <td align="center" style="padding:48px 16px;">
        <table role="presentation" width="480" cellspacing="0" cellpadding="0"
               style="background:#18181b; border:1px solid rgba(255,255,255,0.06); border-radius:24px; overflow:hidden;">
          <!-- Header -->
          <tr>
            <td style="padding:40px 40px 24px 40px; text-align:center;">
              <h1 style="margin:0; font-size:28px; font-weight:300; letter-spacing:-0.03em;">
                <span style="color:#f4f4f5;">gr</span><span style="color:#4ade80;">o</span><span style="color:#f4f4f5;">un</span><span style="color:#60a5fa;">d</span><span style="color:#f4f4f5;">r</span><span style="color:#4ade80; font-size:8px; vertical-align:super;">●</span>
              </h1>
              <p style="margin:12px 0 0 0; color:#a1a1aa; font-size:14px; letter-spacing:0.02em;">
                Trust Infrastructure for the AI Economy
              </p>
            </td>
          </tr>

          <!-- Divider -->
          <tr>
            <td style="padding:0 40px;">
              <div style="height:1px; background:linear-gradient(90deg, transparent, rgba(255,255,255,0.08), transparent);"></div>
            </td>
          </tr>

          <!-- Body -->
          <tr>
            <td style="padding:32px 40px;">
              <p style="margin:0 0 8px 0; color:#f4f4f5; font-size:18px; font-weight:500;">
                Verify your email
              </p>
              <p style="margin:0 0 32px 0; color:#a1a1aa; font-size:14px; line-height:1.6;">
                Use the code below to complete your Groundr account setup. This code expires in {OTP_EXPIRY_MINUTES} minutes.
              </p>

              <!-- OTP Code -->
              <table role="presentation" width="100%" cellspacing="0" cellpadding="0">
                <tr>
                  <td align="center" style="padding:24px 0;">
                    <div style="display:inline-block; background:rgba(0,0,0,0.4); border:1px solid rgba(74,222,128,0.2); border-radius:16px; padding:20px 48px;">
                      <span style="font-size:36px; font-weight:600; letter-spacing:12px; color:#4ade80; font-family:'Courier New',monospace;">
                        {code}
                      </span>
                    </div>
                  </td>
                </tr>
              </table>

              <p style="margin:24px 0 0 0; color:#71717a; font-size:13px; line-height:1.6;">
                If you didn't request this code, you can safely ignore this email. Someone may have entered your email address by mistake.
              </p>
            </td>
          </tr>

          <!-- Divider -->
          <tr>
            <td style="padding:0 40px;">
              <div style="height:1px; background:linear-gradient(90deg, transparent, rgba(255,255,255,0.06), transparent);"></div>
            </td>
          </tr>

          <!-- Footer -->
          <tr>
            <td style="padding:24px 40px 40px 40px; text-align:center;">
              <p style="margin:0; color:#52525b; font-size:11px; letter-spacing:0.05em;">
                &copy; 2026 Groundr &middot; AI Reliability &amp; Arbitration Platform
              </p>
            </td>
          </tr>
        </table>
      </td>
    </tr>
  </table>
</body>
</html>
"""


def send_otp_email(to_email: str, code: str) -> bool:
    """
    Send a branded OTP verification email.

    Returns True on success, False on failure.
    """
    msg = MIMEMultipart("alternative")
    msg["Subject"] = "Your Groundr Verification Code"
    msg["From"] = f"{SENDER_DISPLAY} <{SENDER_EMAIL}>"
    msg["To"] = to_email

    # Plain-text fallback
    plain = (
        f"Your Groundr verification code is: {code}\n\n"
        f"This code expires in {OTP_EXPIRY_MINUTES} minutes.\n"
        f"If you did not request this, please ignore this email.\n\n"
        f"— The Groundr Team"
    )
    msg.attach(MIMEText(plain, "plain"))
    msg.attach(MIMEText(_build_otp_html(code), "html"))

    try:
        with smtplib.SMTP_SSL(SMTP_SERVER, SMTP_PORT) as server:
            server.login(SENDER_EMAIL, SENDER_PASSWORD)
            server.send_message(msg)
        print(f"[Groundr] OTP email sent to {to_email}")
        return True
    except Exception as e:
        print(f"[Groundr] Failed to send OTP email to {to_email}: {e}")
        return False
