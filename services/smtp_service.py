"""
Gmail SMTP service — sends HTML emails via Gmail's SMTP server with STARTTLS.

Requires a Gmail App Password (NOT the account password).
Generate one at: https://myaccount.google.com/apppasswords

Design decisions:
- Opens a fresh SMTP connection per send (stateless, simple, avoids stale connections).
- Retries up to 3 times on transient SMTP / network errors.
- Sends multipart/alternative with HTML only (plain-text part is omitted for brevity;
  add it if deliverability is a concern in future).
"""

from __future__ import annotations

import smtplib
from email.mime.multipart import MIMEMultipart
from email.mime.text import MIMEText

from utils.logger import get_logger
from utils.retry import with_retry

logger = get_logger(__name__)


class SMTPService:
    """
    Sends HTML emails via Gmail SMTP using STARTTLS (port 587).

    Args:
        host: SMTP server hostname.
        port: SMTP server port (typically 587 for STARTTLS).
        username: Gmail address (used as both login and From address).
        password: Gmail App Password.
    """

    def __init__(
        self,
        host: str,
        port: int,
        username: str,
        password: str,
    ) -> None:
        self._host = host
        self._port = port
        self._username = username
        self._password = password

    def send(
        self,
        *,
        to: str,
        subject: str,
        html_body: str,
        from_name: str = "AI Content Radar",
    ) -> None:
        """
        Send an HTML email.

        Args:
            to: Recipient email address.
            subject: Email subject line.
            html_body: Complete HTML content of the email body.
            from_name: Display name for the From header.

        Raises:
            RuntimeError: If the email cannot be sent after all retry attempts.
        """
        logger.info("Sending email: subject='%s', to='%s'", subject, to)
        self._send_with_retry(
            to=to,
            subject=subject,
            html_body=html_body,
            from_name=from_name,
        )
        logger.info("Email sent successfully to '%s'.", to)

    @with_retry(
        max_attempts=3,
        base_delay=5.0,
        max_delay=30.0,
        exceptions=(smtplib.SMTPException, OSError, ConnectionError),
    )
    def _send_with_retry(
        self,
        *,
        to: str,
        subject: str,
        html_body: str,
        from_name: str,
    ) -> None:
        """Internal send implementation — retry decorator applied here."""
        msg = MIMEMultipart("alternative")
        msg["Subject"] = subject
        msg["From"] = f"{from_name} <{self._username}>"
        msg["To"] = to
        msg["X-Mailer"] = "AI-Content-Intelligence-Platform/1.0"

        # Attach HTML part (the only part — mail clients will render it)
        html_part = MIMEText(html_body, "html", "utf-8")
        msg.attach(html_part)

        with smtplib.SMTP(self._host, self._port) as server:
            server.ehlo()
            server.starttls()
            server.ehlo()
            server.login(self._username, self._password)
            server.sendmail(self._username, [to], msg.as_string())
