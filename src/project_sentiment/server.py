"""Local FastAPI interactive server with serialized one-click live refresh."""

from __future__ import annotations

import json
import logging
import threading
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, JSONResponse

from project_sentiment.config import DIST_DIR, DIST_INDEX_PATH, DIST_PAYLOAD_PATH
from project_sentiment.pipeline import run_pipeline

logger = logging.getLogger(__name__)
_refresh_lock = threading.Lock()
_refresh_state: dict[str, Any] = {"running": False, "last_error": None, "last_as_of": None}


def create_app(dist_dir: Path = DIST_DIR) -> FastAPI:
    app = FastAPI(title="Project Sentiment Local Server", version="1.0.0")

    @app.get("/")
    def index() -> FileResponse:
        target = dist_dir / "index.html"
        if not target.exists():
            raise HTTPException(status_code=404, detail="Dashboard not built yet. Run `sentiment-dash run`.")
        return FileResponse(target, media_type="text/html; charset=utf-8")

    @app.get("/dashboard_payload.json")
    def payload_json() -> FileResponse:
        target = dist_dir / "dashboard_payload.json"
        if not target.exists():
            raise HTTPException(status_code=404, detail="Payload JSON missing.")
        return FileResponse(
            target,
            media_type="application/json",
            headers={"Cache-Control": "no-store"},
        )

    @app.get("/api/status")
    def api_status() -> JSONResponse:
        as_of = _refresh_state["last_as_of"]
        if as_of is None and (dist_dir / "dashboard_payload.json").exists():
            try:
                p = json.loads((dist_dir / "dashboard_payload.json").read_text(encoding="utf-8"))
                as_of = (p.get("meta") or {}).get("as_of_date")
            except Exception:
                pass
        return JSONResponse(
            {
                "ok": True,
                "mode": "local_server",
                "running": _refresh_state["running"],
                "as_of_date": as_of,
                "last_error": _refresh_state["last_error"],
            }
        )

    @app.post("/api/refresh")
    def api_refresh() -> JSONResponse:
        if not _refresh_lock.acquire(blocking=False):
            return JSONResponse({"ok": False, "message": "Refresh already in progress."}, status_code=409)
        _refresh_state["running"] = True
        _refresh_state["last_error"] = None
        try:
            payload = run_pipeline(refresh=True)
            as_of = (payload.get("meta") or {}).get("as_of_date")
            _refresh_state["last_as_of"] = as_of
            return JSONResponse({"ok": True, "as_of_date": as_of, "generated_at_hkt": payload["meta"]["generated_at_hkt"]})
        except Exception as exc:
            logger.exception("Refresh failed")
            _refresh_state["last_error"] = str(exc)
            return JSONResponse({"ok": False, "error": str(exc)}, status_code=500)
        finally:
            _refresh_state["running"] = False
            _refresh_lock.release()

    return app
