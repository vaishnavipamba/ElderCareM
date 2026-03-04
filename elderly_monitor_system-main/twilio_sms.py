"""
Twilio SMS Alert Module
Sends SMS notifications to caregivers when alerts are triggered.
Reads credentials from .env file.
"""

import os
import time
from datetime import datetime
from dotenv import load_dotenv

# Load .env from same directory as this file
load_dotenv(os.path.join(os.path.dirname(__file__), '.env'))

# ── Twilio credentials from .env ──────────────────────────────────────────────
ACCOUNT_SID      = os.getenv("TWILIO_ACCOUNT_SID", "")
AUTH_TOKEN       = os.getenv("TWILIO_AUTH_TOKEN", "")
FROM_NUMBER      = os.getenv("TWILIO_FROM_NUMBER", "")   # Twilio phone number
CAREGIVER_NUMBER = os.getenv("CAREGIVER_PHONE_NUMBER", "")  # Recipient number
# ─────────────────────────────────────────────────────────────────────────────

# SMS cooldown tracker — prevents flooding caregiver with repeated texts
_last_sms_time: dict = {}          # alert_type -> timestamp
SMS_COOLDOWN_SECONDS = 120         # minimum gap between same-type SMS (2 min)


def _is_configured() -> bool:
    """Check that all required Twilio env vars are set."""
    return all([ACCOUNT_SID, AUTH_TOKEN, FROM_NUMBER, CAREGIVER_NUMBER])


def _build_message(alert: dict, user_id: str) -> str:
    """
    Compose a concise SMS body from an alert dictionary.
    Works for both skeleton-based alerts and motion/NO_MOTION alerts.
    """
    alert_type  = alert.get("alert_type", "ALERT")
    alert_level = alert.get("alert_level", "UNKNOWN")
    timestamp   = alert.get("timestamp", datetime.now().isoformat())[:19].replace("T", " ")

    # Human-readable type label
    if alert_type == "NO_MOTION":
        duration = alert.get("duration", 0)
        type_str = f"No motion detected for {duration:.0f}s"
    elif alert_type == "MOTION_ANOMALY":
        type_str = f"Motion anomaly: {alert.get('anomaly_type', 'Unknown')}"
    else:
        # Skeleton-based activity alert
        activity   = alert.get("activity", "Unknown activity")
        confidence = alert.get("confidence", 0)
        type_str   = f"{activity} (confidence: {confidence:.0%})"

    message = (
        f"[ElderCare ALERT] {alert_level}\n"
        f"User: {user_id}\n"
        f"Event: {type_str}\n"
        f"Time: {timestamp}\n"
        f"Please check on the patient immediately."
    )
    return message


def send_alert_sms(alert: dict, user_id: str) -> bool:
    """
    Send an SMS alert to the caregiver.

    Args:
        alert:   Alert dictionary (from AlertSystem or motion alert block)
        user_id: Patient's user ID string

    Returns:
        True if SMS sent successfully, False otherwise.
    """
    if not alert:
        return False

    alert_type  = alert.get("alert_type", "GENERIC")
    alert_level = alert.get("alert_level", "LOW")

    # ── Cooldown check (per alert type) ──────────────────────────────────────
    now = time.time()
    last_sent = _last_sms_time.get(alert_type, 0)
    if now - last_sent < SMS_COOLDOWN_SECONDS:
        remaining = SMS_COOLDOWN_SECONDS - (now - last_sent)
        print(f"[SMS] Cooldown active for '{alert_type}' — next SMS in {remaining:.0f}s")
        return False
    # ─────────────────────────────────────────────────────────────────────────

    # ── Configuration check ───────────────────────────────────────────────────
    if not _is_configured():
        print("[SMS] ⚠  Twilio credentials not configured in .env — skipping SMS")
        return False
    # ─────────────────────────────────────────────────────────────────────────

    try:
        from twilio.rest import Client
        client  = Client(ACCOUNT_SID, AUTH_TOKEN)
        body    = _build_message(alert, user_id)
        message = client.messages.create(
            body=body,
            from_=FROM_NUMBER,
            to=CAREGIVER_NUMBER
        )
        _last_sms_time[alert_type] = now
        print(f"[SMS] ✅ Alert SMS sent (SID: {message.sid}) | Level: {alert_level} | Type: {alert_type}")
        return True

    except Exception as e:
        print(f"[SMS] ❌ Failed to send SMS: {e}")
        return False
