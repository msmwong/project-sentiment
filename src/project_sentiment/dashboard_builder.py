"""Safe single-file HTML dashboard builder (zero external chart/font CDNs)."""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

from project_sentiment.config import (
    DIST_DIR,
    DIST_HTML_PATH,
    DIST_INDEX_PATH,
    PAYLOAD_PATH,
    TEMPLATES_DIR,
)

logger = logging.getLogger(__name__)
TEMPLATE_PATH = TEMPLATES_DIR / "dashboard.html"
PLACEHOLDER_TOKEN = "__DASHBOARD_PAYLOAD_JSON__"


def serialize_safe_json(payload: dict[str, Any]) -> str:
    """Serialize payload to JSON safe for embedding inside <script type='application/json'>."""
    raw = json.dumps(payload, ensure_ascii=False, separators=(",", ":"))
    # Escape sequences that could close a script tag or confuse HTML parsers
    raw = raw.replace("</", "<\\/")
    raw = raw.replace("<!--", "<\\!--")
    raw = raw.replace("\u2028", "\\u2028").replace("\u2029", "\\u2029")
    return raw


def build_dashboard_html(
    payload: dict[str, Any] | None = None,
    output_path: Path | None = None,
) -> Path:
    """Inject JSON payload into templates/dashboard.html and write standalone dist files."""
    if payload is None:
        if not PAYLOAD_PATH.exists():
            raise FileNotFoundError(f"Payload not found at {PAYLOAD_PATH}; run `sentiment-dash run` first.")
        payload = json.loads(PAYLOAD_PATH.read_text(encoding="utf-8"))

    template_html = TEMPLATE_PATH.read_text(encoding="utf-8")
    if PLACEHOLDER_TOKEN not in template_html:
        raise ValueError(f"Template {TEMPLATE_PATH} missing placeholder {PLACEHOLDER_TOKEN}")

    safe_json = serialize_safe_json(payload)
    rendered = template_html.replace(PLACEHOLDER_TOKEN, safe_json, 1)

    DIST_DIR.mkdir(parents=True, exist_ok=True)
    target = output_path or DIST_HTML_PATH
    target.write_text(rendered, encoding="utf-8")
    if output_path is None:
        DIST_INDEX_PATH.write_text(rendered, encoding="utf-8")
    logger.info("Built HTML dashboard: %s (%.1f KB)", target, len(rendered.encode("utf-8")) / 1024.0)
    return target
