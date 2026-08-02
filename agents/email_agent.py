"""
EmailAgent — Renders HTML emails and dispatches them via SMTP.

Responsibilities:
- Loading Jinja2 templates from the templates/ directory
- Rendering WeeklyEmailPayload and PriorityEmailPayload into HTML
- Delegating dispatch to SMTPService
- Providing dry-run render methods (no SMTP call)

The agent itself has no knowledge of SMTP credentials — those
are encapsulated in the injected SMTPService.
"""

from __future__ import annotations

from pathlib import Path

from jinja2 import Environment, FileSystemLoader, TemplateNotFound, select_autoescape

from agents.base_agent import BaseAgent
from config.settings import Settings
from models.email_payload import PriorityEmailPayload, WeeklyEmailPayload
from services.smtp_service import SMTPService
from utils.date_utils import format_display


class EmailAgent(BaseAgent):
    """
    Renders Jinja2 email templates and sends them via SMTP.

    Args:
        settings: Platform configuration (email_to, etc.).
        smtp_service: Pre-configured SMTPService instance.
    """

    def __init__(self, settings: Settings, smtp_service: SMTPService) -> None:
        super().__init__("EmailAgent")
        self._settings = settings
        self._smtp = smtp_service

        # Set up Jinja2 environment — templates/ relative to working directory
        templates_dir = Path("templates")
        self._env = Environment(
            loader=FileSystemLoader(str(templates_dir)),
            autoescape=select_autoescape(["html"]),
            trim_blocks=True,
            lstrip_blocks=True,
        )
        # Register custom filters usable in templates
        self._env.filters["format_date"] = format_display

    # ------------------------------------------------------------------
    # Weekly email
    # ------------------------------------------------------------------

    def send_weekly_email(self, payload: WeeklyEmailPayload) -> bool:
        """
        Render and send the Weekly Content Radar email.

        Args:
            payload: All content for the weekly email.

        Returns:
            True if sent successfully, False if an error occurred.
        """
        start = self._log_start("send_weekly_email")
        try:
            html_body = self.render_weekly_html(payload)
            subject = (
                f"🤖 Weekly AI Content Radar — {format_display(payload.week_end)}"
            )
            self._smtp.send(
                to=self._settings.email_to,
                subject=subject,
                html_body=html_body,
                from_name="AI Content Radar",
            )
            self._log_end("send_weekly_email", start)
            return True
        except Exception as exc:
            self._log_error("send_weekly_email", exc)
            return False

    def render_weekly_html(self, payload: WeeklyEmailPayload) -> str:
        """
        Render the weekly email HTML without sending. Used for dry runs.

        Args:
            payload: All content for the weekly email.

        Returns:
            Rendered HTML string.
        """
        template = self._env.get_template("weekly_email.html")
        return template.render(payload=payload, settings=self._settings)

    # ------------------------------------------------------------------
    # Priority email
    # ------------------------------------------------------------------

    def send_priority_email(self, payload: PriorityEmailPayload) -> bool:
        """
        Render and send the Priority Content Radar email.

        Args:
            payload: Content for the priority alert.

        Returns:
            True if sent successfully, False if an error occurred.
        """
        start = self._log_start("send_priority_email")
        try:
            html_body = self.render_priority_html(payload)
            subject = (
                f"🚨 PRIORITY AI Alert — {payload.reel_brief.title} "
                f"[{payload.urgency_level}]"
            )
            self._smtp.send(
                to=self._settings.email_to,
                subject=subject,
                html_body=html_body,
                from_name="AI Content Radar 🚨",
            )
            self._log_end("send_priority_email", start)
            return True
        except Exception as exc:
            self._log_error("send_priority_email", exc)
            return False

    def render_priority_html(self, payload: PriorityEmailPayload) -> str:
        """
        Render the priority email HTML without sending. Used for dry runs.

        Args:
            payload: Priority email content.

        Returns:
            Rendered HTML string.
        """
        template = self._env.get_template("priority_email.html")
        return template.render(payload=payload, settings=self._settings)
