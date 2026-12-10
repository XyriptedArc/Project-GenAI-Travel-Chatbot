"""
Embedded local HTTP bridge server for Streamlit <-> Puter.js <-> Python (SQLite + XGBoost/Zero-Shot).
Runs inside a background daemon thread started once by app.py so only `streamlit run app.py` is needed.
Serving puter.html and puter_gate.html on http://127.0.0.1:<port> gives Puter.js and Web Speech API
a real secure loopback origin (instead of sandboxed srcdoc) and same-origin JSON API calls.
"""

from __future__ import annotations

import json
import secrets
import threading
import urllib.parse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import database as db
from ml_engine import TRAVEL_CATEGORIES, get_ml_engine

BASE_DIR = Path(__file__).resolve().parent

_TOKEN_LOCK = threading.Lock()
_TOKENS: Dict[str, int] = {}  # token -> user_id
_USER_TO_TOKEN: Dict[int, str] = {}

_SERVER_LOCK = threading.Lock()
_SERVER_INSTANCE: Optional[Tuple[ThreadingHTTPServer, int]] = None


def issue_token_for_user(user_id: int) -> str:
    """Issue or reuse a per-process session API token for a logged-in user."""
    with _TOKEN_LOCK:
        existing = _USER_TO_TOKEN.get(user_id)
        if existing and _TOKENS.get(existing) == user_id:
            return existing
        tok = secrets.token_hex(24)
        _TOKENS[tok] = user_id
        _USER_TO_TOKEN[user_id] = tok
        return tok


def revoke_user_token(user_id: int) -> None:
    with _TOKEN_LOCK:
        tok = _USER_TO_TOKEN.pop(user_id, None)
        if tok:
            _TOKENS.pop(tok, None)


def _resolve_token(token: str) -> Optional[int]:
    if not token:
        return None
    with _TOKEN_LOCK:
        return _TOKENS.get(token)


class BridgeHandler(BaseHTTPRequestHandler):
    """Serves the Puter.js HUD HTML/CSS and authenticated JSON endpoints."""

    def log_message(self, format: str, *args: Any) -> None:
        # Keep Streamlit console clean
        return

    def _send_bytes(
        self,
        status: int,
        data: bytes,
        content_type: str = "text/html; charset=utf-8",
    ) -> None:
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Headers", "Content-Type, X-Auth-Token")
        self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
        self.end_headers()
        self.wfile.write(data)

    def _send_json(self, status: int, payload: Dict[str, Any]) -> None:
        raw = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self._send_bytes(status, raw, "application/json; charset=utf-8")

    def _read_json(self) -> Dict[str, Any]:
        length = int(self.headers.get("Content-Length", "0") or "0")
        if length <= 0:
            return {}
        raw = self.rfile.read(min(length, 25_000_000))
        return json.loads(raw.decode("utf-8"))

    def do_OPTIONS(self) -> None:
        self._send_bytes(204, b"", "text/plain")

    def do_GET(self) -> None:
        parsed = urllib.parse.urlparse(self.path)
        path = parsed.path
        params = urllib.parse.parse_qs(parsed.query)

        if path == "/health":
            self._send_json(200, {"status": "ok"})
            return

        if path == "/style.css":
            css_path = BASE_DIR / "style.css"
            if css_path.exists():
                self._send_bytes(200, css_path.read_bytes(), "text/css; charset=utf-8")
            else:
                self._send_bytes(404, b"/* missing style.css */", "text/css")
            return

        token = (params.get("token") or [""])[0]
        user_id = _resolve_token(token)
        if user_id is None:
            self._send_bytes(
                401,
                b"<html><body style='font-family:sans-serif;padding:20px;'>Session expired. Please reload Streamlit.</body></html>",
            )
            return

        user = db.get_user_by_id(user_id)
        if user is None:
            self._send_bytes(404, b"User not found.")
            return

        theme = (params.get("theme") or [user.get("theme", "dark")])[0]
        safe_theme = "light" if theme == "light" else "dark"

        if path == "/puter-gate":
            html = (BASE_DIR / "puter_gate.html").read_text(encoding="utf-8")
            boot = {
                "api_token": token,
                "username": user["username"],
                "theme": safe_theme,
            }
            html = (
                html.replace("{{THEME}}", safe_theme)
                .replace("{{USERNAME}}", user["username"])
                .replace("{{BOOT_JSON}}", json.dumps(boot, ensure_ascii=False))
            )
            self._send_bytes(200, html.encode("utf-8"))
            return

        if path == "/chat":
            conv_param = (params.get("conv") or [""])[0]
            conv = None
            if conv_param.isdigit():
                conv = db.get_conversation_by_id(user_id, int(conv_param))
            if conv is None:
                conv = db.get_latest_or_create_conversation(user_id)

            msgs = db.get_messages(user_id, int(conv["id"]))
            engine = get_ml_engine()
            metrics = engine.metrics or {}
            acc_str = f"{metrics.get('accuracy', 0.0) * 100:.1f}%"
            prec_str = f"{metrics.get('precision_weighted', 0.0) * 100:.1f}%"
            rec_str = f"{metrics.get('recall_weighted', 0.0) * 100:.1f}%"

            pending_prompt = (params.get("prompt") or [""])[0]
            pending_format = (params.get("fmt") or ["auto"])[0]

            boot = {
                "api_token": token,
                "username": user["username"],
                "puter_linked": user["puter_linked"],
                "theme": safe_theme,
                "conversation_id": int(conv["id"]),
                "messages": msgs,
                "categories": TRAVEL_CATEGORIES,
                "pending_prompt": pending_prompt,
                "pending_format": pending_format,
            }

            html = (BASE_DIR / "puter.html").read_text(encoding="utf-8")
            theme_icon = "☀️ Light" if safe_theme == "dark" else "🌙 Dark"
            safe_title = (
                str(conv["title"])
                .replace("&", "&amp;")
                .replace("<", "&lt;")
                .replace(">", "&gt;")
            )
            html = (
                html.replace("{{THEME}}", safe_theme)
                .replace("{{CONV_TITLE}}", safe_title)
                .replace("{{ML_ACC}}", acc_str)
                .replace("{{ML_PREC}}", prec_str)
                .replace("{{ML_REC}}", rec_str)
                .replace("{{THEME_ICON}}", theme_icon)
                .replace("{{BOOT_JSON}}", json.dumps(boot, ensure_ascii=False))
            )
            self._send_bytes(200, html.encode("utf-8"))
            return

        self._send_json(404, {"error": "Not found"})

    def do_POST(self) -> None:
        parsed = urllib.parse.urlparse(self.path)
        path = parsed.path

        token = self.headers.get("X-Auth-Token", "")
        user_id = _resolve_token(token)
        if user_id is None:
            self._send_json(401, {"error": "Invalid or expired session token"})
            return

        try:
            body = self._read_json()
        except Exception as exc:
            self._send_json(400, {"error": f"Invalid JSON: {exc}"})
            return

        try:
            if path == "/api/puter-linked":
                puter_user = str(body.get("puter_username", "")).strip()
                db.set_puter_linked(user_id, True, puter_user)
                self._send_json(200, {"ok": True, "puter_linked": True, "puter_username": puter_user})
                return

            if path == "/api/theme":
                theme = str(body.get("theme", "dark"))
                db.set_user_theme(user_id, theme)
                self._send_json(200, {"ok": True, "theme": theme})
                return

            if path == "/api/classify":
                query = str(body.get("query", ""))
                requested_format = str(body.get("requested_format", "auto"))
                csv_snippet = str(body.get("csv_snippet", ""))
                media_names = body.get("media_names") or []
                engine = get_ml_engine()
                res = engine.analyze_query(
                    query=query,
                    requested_format=requested_format,
                    csv_snippet=csv_snippet,
                    media_names=media_names if isinstance(media_names, list) else [],
                )
                self._send_json(200, res)
                return

            if path == "/api/messages":
                conv_id = int(body["conversation_id"])
                role = str(body.get("role", "user"))
                content = str(body.get("content", ""))
                model = str(body.get("model", ""))
                intent = str(body.get("intent", ""))
                confidence = float(body.get("confidence", 0.0) or 0.0)
                attachments = body.get("attachments") or []
                saved = db.add_message(
                    user_id=user_id,
                    conversation_id=conv_id,
                    role=role,
                    content=content,
                    model=model,
                    intent=intent,
                    confidence=confidence,
                    attachments=attachments,
                )
                self._send_json(200, {"ok": True, "message": saved})
                return

            if path == "/api/csv/analyze":
                csv_text = str(body.get("csv_text", ""))
                filename = str(body.get("filename", "uploaded.csv"))
                related_media = body.get("related_media_names") or []
                engine = get_ml_engine()
                result = engine.ingest_uploaded_csv(
                    csv_text=csv_text,
                    filename=filename,
                    retrain=False,
                    related_media_names=related_media if isinstance(related_media, list) else [],
                )
                self._send_json(200, result)
                return

            if path == "/api/feedback":
                db.add_feedback(
                    user_id=user_id,
                    query=str(body.get("query", "")),
                    predicted_intent=str(body.get("predicted_intent", "")),
                    corrected_intent=str(body.get("corrected_intent", "")),
                    confidence=float(body.get("confidence", 0.0) or 0.0),
                    helpful=bool(body.get("helpful", True)),
                )
                self._send_json(200, {"ok": True})
                return

            self._send_json(404, {"error": f"Unknown endpoint: {path}"})
        except Exception as exc:
            self._send_json(500, {"error": str(exc)})


def start_bridge_server(preferred_port: int = 8599) -> int:
    """Start the local bridge HTTP server once per Python process and return its port."""
    global _SERVER_INSTANCE
    with _SERVER_LOCK:
        if _SERVER_INSTANCE is not None:
            return _SERVER_INSTANCE[1]

        server = None
        for candidate_port in (preferred_port, 0):
            try:
                server = ThreadingHTTPServer(("127.0.0.1", candidate_port), BridgeHandler)
                break
            except OSError:
                continue

        if server is None:
            raise RuntimeError("Failed to bind local bridge HTTP server.")

        actual_port = int(server.server_address[1])
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        _SERVER_INSTANCE = (server, actual_port)
        return actual_port
