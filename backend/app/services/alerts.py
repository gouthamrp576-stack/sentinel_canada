"""Delivers approved alerts to Slack (incoming webhook) and email (SMTP)."""
from __future__ import annotations

import logging
import smtplib
from email.message import EmailMessage

import httpx

from ..config import get_settings

log = logging.getLogger(__name__)


def send_slack(text: str, title: str = "Sentinel Canada alert") -> str:
    url = get_settings().slack_webhook_url
    if not url or "XXX" in url:
        return "skipped (SLACK_WEBHOOK_URL not set)"
    payload = {
        "text": title,
        "blocks": [
            {"type": "header", "text": {"type": "plain_text", "text": title[:150]}},
            {"type": "section", "text": {"type": "mrkdwn", "text": text[:2900]}},
            {
                "type": "context",
                "elements": [{"type": "mrkdwn", "text": "Approved by a human in Sentinel Canada. Decision support only - follow official orders."}],
            },
        ],
    }
    try:
        r = httpx.post(url, json=payload, timeout=10)
        r.raise_for_status()
        return "sent"
    except httpx.HTTPError as e:
        log.error("Slack delivery failed: %s", e)
        return f"failed: {e.__class__.__name__}"


def send_email(text: str, subject: str = "Sentinel Canada alert") -> str:
    s = get_settings()
    if not (s.smtp_host and s.smtp_user and s.smtp_password and s.alert_email_to) or "example.com" in s.smtp_user:
        return "skipped (SMTP not configured)"
    msg = EmailMessage()
    msg["Subject"], msg["From"], msg["To"] = subject, s.smtp_user, s.alert_email_to
    msg.set_content(text + "\n\n-- Sentinel Canada (decision support only; follow official orders)")
    try:
        with smtplib.SMTP(s.smtp_host, s.smtp_port, timeout=15) as smtp:
            smtp.starttls()
            smtp.login(s.smtp_user, s.smtp_password)
            smtp.send_message(msg)
        return "sent"
    except (smtplib.SMTPException, OSError) as e:
        log.error("Email delivery failed: %s", e)
        return f"failed: {e.__class__.__name__}"


def deliver(alert_text: str, title: str) -> dict:
    return {"slack": send_slack(alert_text, title), "email": send_email(alert_text, title)}
