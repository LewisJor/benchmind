"""Slack webhook alerting for BenchMind monitoring."""

from __future__ import annotations

import httpx
from loguru import logger


async def send_slack_alert(
    webhook_url: str,
    message: str,
    severity: str = "warning",
    details: dict[str, str] | None = None,
) -> bool:
    """Send an alert to Slack via webhook.

    Args:
        webhook_url: Slack incoming webhook URL.
        message: Alert message text.
        severity: One of 'info', 'warning', 'critical'.
        details: Optional additional details.

    Returns:
        True if the message was sent successfully.
    """
    color_map = {
        "info": "#36a64f",
        "warning": "#ff9900",
        "critical": "#ff0000",
    }

    blocks = [
        {
            "type": "header",
            "text": {
                "type": "plain_text",
                "text": f"BenchMind Alert [{severity.upper()}]",
            },
        },
        {
            "type": "section",
            "text": {"type": "mrkdwn", "text": message},
        },
    ]

    if details:
        detail_text = "\n".join(f"*{k}:* {v}" for k, v in details.items())
        blocks.append(
            {
                "type": "section",
                "text": {"type": "mrkdwn", "text": detail_text},
            }
        )

    payload = {
        "attachments": [
            {
                "color": color_map.get(severity, "#ff9900"),
                "blocks": blocks,
            }
        ]
    }

    try:
        async with httpx.AsyncClient() as client:
            response = await client.post(webhook_url, json=payload, timeout=10.0)
            response.raise_for_status()
            logger.info(f"Slack alert sent: {severity} - {message[:50]}...")
            return True
    except Exception as e:
        logger.error(f"Failed to send Slack alert: {e}")
        return False


async def send_drift_alert(
    webhook_url: str,
    drift_result: dict,
) -> bool:
    """Send a drift detection alert."""
    n_drifted = drift_result.get("n_drifted_features", 0)
    share = drift_result.get("share_drifted_features", 0.0)

    severity = "critical" if share > 0.5 else "warning"

    return await send_slack_alert(
        webhook_url=webhook_url,
        message=f"Data drift detected in xG model features.",
        severity=severity,
        details={
            "Drifted Features": str(n_drifted),
            "Drift Share": f"{share:.1%}",
            "Action": "Review model performance and consider retraining.",
        },
    )
