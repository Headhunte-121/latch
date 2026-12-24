"""
Latch: the Flask application.
Provides:
- Chats bound to one project folder each.
- A streaming agent that works through a local model (see core/agent).
- Approval-gated file changes, commands, web requests and MCP tool calls.
- Local host and origin checks.
"""

import atexit
import base64
import binascii
import hashlib
import hmac
import html
import json
import os
import queue
import time
import re
import secrets
import sys
import subprocess
import threading
import uuid
import webbrowser
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Optional
from urllib.parse import urlsplit

from sqlalchemy.exc import IntegrityError
from flask import (send_from_directory,
    Flask,
    Response,
    abort,
    redirect,
    render_template,
    request,
    jsonify,
    session as flask_session,
    stream_with_context,
)

# Robust imports supporting both direct execution and package imports
try:
    from .db import SessionLocal, engine, DB_PATH
    from .models import (init_db, SessionModel, FileProposal, ChatMessage, McpCallModel,
                         QueuedMessage, ImageAttachment)
    from .tool_executor import (
        MAX_LIST_FILES,
        validate_workspace,
        list_workspace_files,
        read_workspace_file,
        search_workspace_files,
    )
    from .config import HOST, PORT
except ImportError:
    from db import SessionLocal, engine, DB_PATH
    from models import (init_db, SessionModel, FileProposal, ChatMessage, McpCallModel,
                        QueuedMessage, ImageAttachment)
    from tool_executor import (
        MAX_LIST_FILES,
        validate_workspace,
        list_workspace_files,
        read_workspace_file,
        search_workspace_files,
    )
    from config import HOST, PORT

try:
    from .core.context.mcp import MCPRegistry
    from .core.context.context_accounting import ContextAccountant
    from .core.mcp import McpManager
    from .core import agent as agent_core
    from .core.inference import ModelError, ModelHub, OllamaClient, SettingsError
    from .core.inference.providers import is_cloud, read_key_file
    from .core import web as web_core
    from .core import browser as browser_core
    from .core import devices as device_core
except (ImportError, ValueError):
    from core.context.mcp import MCPRegistry
    from core.context.context_accounting import ContextAccountant
    from core.mcp import McpManager
    from core import agent as agent_core
    from core.inference import ModelError, ModelHub, OllamaClient, SettingsError
    from core.inference.providers import is_cloud, read_key_file
    from core import web as web_core
    from core import browser as browser_core
    from core import devices as device_core

app = Flask(__name__)
app.config["TEMPLATES_AUTO_RELOAD"] = True  # a changed page shows after a reload; a restart would end a test that is running
app.config["MAX_CONTENT_LENGTH"] = 12 * 1024 * 1024  # the largest request: one image

# MCP servers are defined only in this local file. They start on first use.
BASE_DIR = Path(__file__).resolve().parent
mcp_manager = McpManager(
    Path(os.environ.get("AGENT_MCP_CONFIG") or BASE_DIR / "mcp_servers.json"), BASE_DIR
)
atexit.register(mcp_manager.close_all)


def load_secret_key() -> str:
    """Session-cookie key: FLASK_SECRET_KEY, or a random one created per install."""
    configured = os.environ.get("FLASK_SECRET_KEY")
    if configured:
        return configured
    key_file = Path(DB_PATH).parent / "secret_key"  # same folder as the database
    key = key_file.read_text(encoding="utf-8").strip() if key_file.exists() else ""
    if not key:
        key = secrets.token_hex(32)
        key_file.write_text(key, encoding="utf-8")
    return key


app.secret_key = load_secret_key()
for config_error in mcp_manager.config_errors:
    print(f"[MCP config] {config_error}", file=sys.stderr)

# The local model's settings come from LATCH_* environment variables.
model_client = OllamaClient.from_env()

# Choices made in the app are saved next to the database. API keys for cloud providers
# come from the environment or from a file only the user edits.
SETTINGS_PATH = Path(DB_PATH).parent / "settings.json"
KEYS_PATH = Path(os.environ.get("LATCH_KEYS_FILE") or Path(DB_PATH).parent / ".env")
models_hub = ModelHub(lambda: model_client, lambda: SETTINGS_PATH, lambda: KEYS_PATH)
models_hub.apply()


def switched_on(name: str) -> bool:
    return os.environ.get(name, "on").strip().lower() not in ("off", "0", "false", "no")


def named_value(name: str) -> Optional[str]:
    """A setting from the environment or from the key file."""
    return os.environ.get(name) or read_key_file(KEYS_PATH).get(name)


# The model may ask to run commands (each needs approval). LATCH_COMMANDS=off removes this.
commands_enabled = switched_on("LATCH_COMMANDS")
# It may ask to read web pages and, with a search key, to search. LATCH_WEB=off removes this.
web_access = web_core.Web(keys=named_value) if switched_on("LATCH_WEB") else None
# Used only while a browser with a debugging port is running on this computer.
browser_access = device_core.Devices() if switched_on("LATCH_BROWSER") else None

MAX_REASON_CHARS = 2000  # what the user may say when rejecting a request
MAX_QUEUED = 20          # messages that may wait while the agent works
MAX_QUEUED_CHARS = 20_000

# Holds the auto-compact setting between requests
global_context_accountant = ContextAccountant(max_context_budget=model_client.num_ctx)

# ---------------------------------------------------------------------------
# Request origin guard and access code
# ---------------------------------------------------------------------------
# Only accept requests addressed to this machine. This blocks DNS rebinding (foreign
# Host) and cross-site requests (foreign Origin).
#
# Each launch also makes a new access code. The link Latch prints carries it; opening
# that link stores it in a cookie the page cannot read, and every request must carry it or the browser's pass (see below).
# Another program on this computer can no longer use the API just by knowing the port.
LAUNCH_TOKEN: Optional[str] = secrets.token_urlsafe(24)
ACCESS_COOKIE = "latch_access"
# A browser that opened the link once is remembered: it gets a pass signed with this install's own key, which works after a
# restart too. Deleting the file secret_key next to the database makes every pass worthless.
PASS_DAYS = 180
LOCKED_PAGE = """<!doctype html><html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1"><title>Latch</title>
<style>body{font:16px system-ui,sans-serif;max-width:560px;margin:15vh auto;padding:0 16px;
background:#17181c;color:#e6e6e6}code{background:#2a2c33;padding:2px 5px;border-radius:4px}
</style></head><body><h1>Latch</h1><p>Open Latch with the link shown in the window where it
is running. It looks like <code>http://127.0.0.1:8080/?token=...</code></p>
<p>Open it once in this browser. After that the plain address works, also when Latch was started again.</p></body></html>"""
ALLOWED_HOSTS = {"127.0.0.1", "localhost", "::1"}
ALLOWED_HOSTS.update(
    h.strip().lower() for h in os.environ.get("AGENT_ALLOWED_HOSTS", "").split(",") if h.strip()
)
if HOST not in ("0.0.0.0", "::"):
    ALLOWED_HOSTS.add(HOST.lower())


@app.before_request
def reject_foreign_requests():
    try:
        hostname = urlsplit(f"//{request.host}").hostname
    except ValueError:
        hostname = None
    if hostname not in ALLOWED_HOSTS:
        return jsonify({"error": "Host not allowed"}), 403
    origin = request.headers.get("Origin")
    if origin is not None and urlsplit(origin).netloc.lower() != request.host.lower():
        return jsonify({"error": "Cross-origin request blocked"}), 403
    return check_access_code()


def _sign(name: str) -> str:
    return hmac.new(str(app.secret_key).encode(), f"browser pass {name}".encode(), hashlib.sha256).hexdigest()


def _pass_cookie() -> str:
    """Its name differs per install: cookies are shared by all ports of this computer."""
    return "latch_pass_" + _sign("cookie name")[:8]


def _new_pass() -> str:
    name = f"{int(time.time())}.{secrets.token_urlsafe(12)}"
    return f"{name}.{_sign(name)}"


def _is_pass(value: Optional[str]) -> bool:
    name, _, signed = (value or "").rpartition(".")
    if not name or not secrets.compare_digest(signed.encode(), _sign(name).encode()):
        return False
    return time.time() - int(name.partition(".")[0]) < PASS_DAYS * 86400


def _is_access_code(value: Optional[str]) -> bool:
    return bool(value) and secrets.compare_digest(value.encode(), LAUNCH_TOKEN.encode())


def check_access_code():
    if LAUNCH_TOKEN is None:  # only when Latch is used inside its own process
        return None
    offered = request.args.get("token")
    if offered is not None and request.path == "/" and request.method == "GET":
        if not _is_access_code(offered):
            return LOCKED_PAGE, 403, {"Content-Type": "text/html; charset=utf-8"}
        # Keep the code out of the address bar and history.
        response = redirect("/")
        response.set_cookie(ACCESS_COOKIE, LAUNCH_TOKEN, httponly=True, samesite="Strict",
                            path="/")
        response.set_cookie(_pass_cookie(), _new_pass(), httponly=True, samesite="Strict", path="/", max_age=PASS_DAYS * 86400)
        return response
    if _is_access_code(request.cookies.get(ACCESS_COOKIE)) or _is_access_code(
            request.headers.get("X-Latch-Token")) or _is_pass(request.cookies.get(_pass_cookie())):
        return None
    opens_page = request.method == "GET" and request.headers.get("Sec-Fetch-Mode") == "navigate"
    if opens_page and request.headers.get("Sec-Fetch-Site") in ("cross-site", "none") and "again" not in request.args:
        # Followed from another program or site, the browser holds its strict cookies back. Opened once more by this page it sends them.
        there = html.escape(f"{request.path}?again")
        return (f'<!doctype html><title>Latch</title><meta http-equiv="refresh" content="0;url={there}">', 401,
                {"Content-Type": "text/html; charset=utf-8"})
    if request.path == "/" or opens_page:
        page = LOCKED_PAGE.replace("127.0.0.1:8080", html.escape(request.host))
        return page, 401, {"Content-Type": "text/html; charset=utf-8"}
    return jsonify({"error": "Open Latch with the link shown in its window"}), 401


# Initialize database schema
init_db(engine)


# ---------------------------------------------------------------------------
# Session & Workspace Helpers
# ---------------------------------------------------------------------------
def get_current_session_id() -> str:
    """
    Retrieve active session ID from header, request args, JSON payload, or cookie session.
    If none exists, create a fresh session.
    """
    sid = request.headers.get("X-Session-ID")
    if not sid:
        sid = request.args.get("session_id")
    if not sid and request.is_json and isinstance(request.get_json(silent=True), dict):
        sid = request.get_json(silent=True).get("session_id")
    if not sid:
        sid = flask_session.get("session_id")

    if not sid:
        sid = str(uuid.uuid4())
        flask_session["session_id"] = sid

    # Ensure session record exists in DB
    db = SessionLocal()
    try:
        sess = db.query(SessionModel).filter(SessionModel.session_id == sid).first()
        if not sess:
            sess = SessionModel(session_id=sid, name=f"Session {sid[:8]}")
            db.add(sess)
            try:
                db.commit()
            except IntegrityError:
                db.rollback()  # another request created it at the same moment
    finally:
        db.close()

    return sid


def json_body(*text_fields: str) -> dict:
    """The request's JSON object. Answers 400 for other shapes or non-text fields."""
    data = request.get_json(silent=True)
    if data is None and not request.get_data():
        data = {}
    problem = None
    if not isinstance(data, dict):
        problem = "Request body must be a JSON object"
    else:
        for name in text_fields:
            if data.get(name) is not None and not isinstance(data[name], str):
                problem = f"'{name}' must be text"
    if problem:
        response = jsonify({"error": problem})
        response.status_code = 400
        abort(response)
    return data


def get_session_workspace(session_id: str) -> Optional[Path]:
    """Retrieve validated workspace path for given session ID."""
    db = SessionLocal()
    try:
        sess = db.query(SessionModel).filter(SessionModel.session_id == session_id).first()
        if sess and sess.workspace:
            try:
                folder = validate_workspace(sess.workspace)
            except Exception:
                return None
            # Chosen before such folders were refused: treat the chat as having none.
            return None if agent_core.broad_folder_problem(folder) else folder
        return None
    finally:
        db.close()


# ---------------------------------------------------------------------------
# UI Route
# ---------------------------------------------------------------------------
@app.route("/")
def index():
    nonce = secrets.token_urlsafe(16)
    response = app.make_response(render_template("index.html", nonce=nonce))
    # Only this page's own script tags may run, so script slipped into a reply cannot
    # (it could otherwise click Approve). Images from other sites are blocked too,
    # because their addresses can be used to send data out.
    response.headers["Content-Security-Policy"] = (
        "default-src 'self'; "
        f"script-src 'nonce-{nonce}'; "
        # Everything the page uses is served by Latch itself, so it works offline.
        "style-src 'self' 'unsafe-inline'; "
        "font-src 'self' data:; img-src 'self' data:; connect-src 'self'; "
        "object-src 'none'; base-uri 'none'; form-action 'self'; frame-ancestors 'none'"
    )
    response.headers["X-Content-Type-Options"] = "nosniff"
    return response


def _register_tester() -> None:
    from qa_bot.web import Runs, tester_pages
    from qa_bot.scripted_web import Runs as ScriptRuns, scripted_pages
    app.register_blueprint(scripted_pages(ScriptRuns(lambda: Path(DB_PATH).parent / "script_tests")))
    app.register_blueprint(tester_pages(Runs(lambda: Path(DB_PATH).parent / "site_tests", lambda: models_hub.client("main"),
                                             lambda: models_hub.client("reviewer") or models_hub.client("main"), models_hub.local_client)))


_register_tester()


# ---------------------------------------------------------------------------
# Session Management Endpoints
# ---------------------------------------------------------------------------
@app.route("/api/session/new", methods=["POST"])
def new_session():
    """Create a completely new, isolated session with no workspace attached."""
    new_sid = str(uuid.uuid4())
    data = json_body("name")
    name = data.get("name") or f"Session {new_sid[:8]}"

    db = SessionLocal()
    try:
        sess = SessionModel(session_id=new_sid, name=name, workspace=None)
        db.add(sess)
        db.commit()
        flask_session["session_id"] = new_sid
        return jsonify({
            "status": "created",
            "session_id": new_sid,
            "name": name,
            "workspace": None,
        })
    finally:
        db.close()


@app.route("/api/sessions", methods=["GET"])
def list_sessions():
    """List all available sessions."""
    current_sid = get_current_session_id()
    db = SessionLocal()
    try:
        sessions = db.query(SessionModel).order_by(SessionModel.created_at.desc()).all()
        built = _autopilot_statuses()
        return jsonify({
            "current_session_id": current_sid,
            "sessions": [
                {
                    "session_id": s.session_id,
                    "name": s.name,
                    "workspace": s.workspace,
                    "autopilot": built.get(s.session_id),
                    "created_at": s.created_at.isoformat() if s.created_at else None,
                }
                for s in sessions
            ],
        })
    finally:
        db.close()


@app.route("/api/sessions/<session_id>/rename", methods=["POST"])
def rename_session(session_id: str):
    """Give a chat a name chosen by the user."""
    name = " ".join((json_body("name").get("name") or "").split())[:80]
    if not name:
        return jsonify({"error": "Name is required"}), 400
    db = SessionLocal()
    try:
        chat_session = db.query(SessionModel).filter(SessionModel.session_id == session_id).first()
        if not chat_session:
            return jsonify({"error": "Chat not found"}), 404
        chat_session.name = name
        db.commit()
        return jsonify({"status": "renamed", "session_id": session_id, "name": name})
    finally:
        db.close()


@app.route("/api/sessions/<session_id>", methods=["DELETE"])
def delete_session(session_id: str):
    """Delete a chat with its messages and requests. Project files are not touched."""
    with _busy_lock:
        if session_id in _busy_sessions:
            return jsonify({"error": "Stop the reply in this chat before deleting it"}), 409
    if command_running(session_id):
        return jsonify({"error": "Stop the command running in this chat before deleting it"}), 409
    db = SessionLocal()
    try:
        chat_session = db.query(SessionModel).filter(SessionModel.session_id == session_id).first()
        if not chat_session:
            return jsonify({"error": "Chat not found"}), 404
        for model in (McpCallModel, QueuedMessage, ImageAttachment):
            db.query(model).filter(model.session_id == session_id).delete()
        db.delete(chat_session)  # messages and proposals go with it
        db.commit()
    finally:
        db.close()
    with _loop_lock:  # its Autopilot runs and draft go too
        _ensure_loop_loaded_locked()
        for rid in [k for k, r in _loop_runs.items() if r.get("session_id") == session_id]:
            _forget_loop_run_locked(rid)
    _set_draft(session_id, None)
    _planning().clear(session_id)
    if flask_session.get("session_id") == session_id:
        flask_session.pop("session_id")
    return jsonify({"status": "deleted", "session_id": session_id})


@app.route("/api/session/workspace", methods=["POST"])
@app.route("/session/workspace", methods=["POST"])
def set_workspace():
    """Configure a local Windows project directory for the active session."""
    data = json_body("path", "workspace")
    raw_path = data.get("path") or data.get("workspace")
    if not raw_path:
        return jsonify({"error": "Path parameter is required"}), 400

    try:
        ws_path = validate_workspace(raw_path)
    except (FileNotFoundError, NotADirectoryError, ValueError) as err:
        return jsonify({"error": str(err)}), 400
    # The model could reach everything in it, including other projects and your settings.
    problem = agent_core.broad_folder_problem(ws_path)
    if problem:
        return jsonify({"error": f"Latch does not work in this folder: {problem}. Choose the "
                                 "folder of one project."}), 400

    sid = get_current_session_id()
    db = SessionLocal()
    try:
        sess = db.query(SessionModel).filter(SessionModel.session_id == sid).first()
        if not sess:
            sess = SessionModel(session_id=sid, name=f"Session {sid[:8]}")
            db.add(sess)
        if sess.workspace != str(ws_path):
            # What applied to the old folder does not apply here. Plan mode only narrows.
            if sess.permission_mode == agent_core.EDITS:
                sess.permission_mode = None
            sess.task_list = None
        sess.workspace = str(ws_path)
        sess.updated_at = datetime.now(timezone.utc)
        db.commit()
        flask_session["workspace"] = str(ws_path)
        return jsonify({
            "status": "workspace_set",
            "session_id": sid,
            "workspace": str(ws_path),
        })
    finally:
        db.close()


@app.route("/api/session/info", methods=["GET"])
@app.route("/session/info", methods=["GET"])
def session_info():
    """Return active session info and workspace configuration."""
    sid = get_current_session_id()
    ws = get_session_workspace(sid)
    return jsonify({
        "session_id": sid,
        "workspace": str(ws) if ws else None,
    })


@app.route("/api/workspace/browse", methods=["POST", "GET"])
@app.route("/workspace/browse", methods=["POST", "GET"])
def browse_workspace_dialog():
    """
    Launch native Windows Explorer folder selection dialog.
    Returns selected directory path or status='cancelled'.
    """
    sid = get_current_session_id()
    ws = get_session_workspace(sid)
    init_dir = str(ws) if ws else str(Path.cwd())

    picker_path = Path(__file__).parent / "picker.py"
    try:
        proc = subprocess.run(
            [sys.executable, str(picker_path), init_dir],
            capture_output=True,
            text=True,
            timeout=180,
        )
        selected_path = proc.stdout.strip()
        if selected_path and Path(selected_path).is_dir():
            resolved = str(Path(selected_path).resolve())
            return jsonify({"status": "selected", "path": resolved})
        return jsonify({"status": "cancelled", "path": None})
    except Exception as err:
        return jsonify({"error": f"Failed to open Windows Explorer folder picker: {str(err)}"}), 500


@app.route("/api/workspace/open", methods=["POST"])
@app.route("/workspace/open", methods=["POST"])
def open_workspace_in_explorer():
    """Open active workspace in native Windows Explorer."""
    sid = get_current_session_id()
    ws = get_session_workspace(sid)
    if not ws:
        return jsonify({"error": "No workspace configured for this session"}), 400

    try:
        if os.name == "nt":
            os.startfile(str(ws))
        else:
            subprocess.run(["xdg-open", str(ws)])
        return jsonify({"status": "opened", "workspace": str(ws)})
    except Exception as err:
        return jsonify({"error": f"Failed to open folder in Windows Explorer: {str(err)}"}), 500


# ---------------------------------------------------------------------------
# Status, Context Manifest & MCP Endpoints
# ---------------------------------------------------------------------------
@app.route("/api/system/status", methods=["GET"])
def system_status():
    """System health check and inference backend status."""
    models = model_client.installed_models()

    # The page polls this: report on the current chat, but never create one.
    sid = (request.headers.get("X-Session-ID") or request.args.get("session_id")
           or flask_session.get("session_id"))
    ws = get_session_workspace(sid) if sid else None
    db = SessionLocal()
    pending_proposals = 0
    try:
        if ws:
            pending_proposals = (
                db.query(FileProposal)
                .filter(
                    FileProposal.session_id == sid,
                    FileProposal.workspace == str(ws),
                    FileProposal.status == "PENDING",
                )
                .count()
            )
    finally:
        db.close()

    # Cloud providers are not contacted here: the page asks often.
    main = models_hub.client("main")
    provider = getattr(main, "provider", "ollama")
    ready = (getattr(main, "ready", True) if provider != "ollama"
             else models is not None and main.model in models)

    return jsonify({
        "status": "online",
        "ollama_connected": models is not None,
        "models": models or [],
        "active_model": main.model,
        "context_window": main.num_ctx,
        "provider": provider,
        "provider_label": getattr(main, "label", "Ollama"),
        "cloud": is_cloud(provider),
        "ready": ready,
        "reviewer": models_hub.roles()["reviewer"],
        "session_id": sid,
        "workspace": str(ws) if ws else None,
        "pending_proposals": pending_proposals,
    })


@app.route("/api/settings", methods=["GET", "POST"])
def model_settings():
    """Read or change which model does which job. Keys are never accepted or returned."""
    if request.method == "POST":
        try:
            models_hub.update(json_body())
        except SettingsError as err:
            return jsonify({"error": str(err), "needs_consent": err.needs_consent}), err.status
    return jsonify(models_hub.describe())


@app.route("/api/models", methods=["GET"])
def provider_models():
    """The models one provider offers."""
    try:
        return jsonify(models_hub.models_of(request.args.get("provider", "")))
    except SettingsError as err:
        return jsonify({"error": str(err)}), err.status


@app.route("/api/context/manifest", methods=["GET"])
def context_manifest():
    """Returns compiled context structure, Claude-style token accounting, and MCP status."""
    sid = get_current_session_id()
    ws = get_session_workspace(sid)

    db = SessionLocal()
    message_dicts = []
    try:
        msgs = (
            db.query(ChatMessage)
            .filter(ChatMessage.session_id == sid)
            .order_by(ChatMessage.created_at.asc())
            .all()
        )
        message_dicts = [{"role": m.role, "content": m.content} for m in msgs]
        # Token counts Ollama reported for the most recent model call
        last_call = next((m.metadata_json["stats"] for m in reversed(msgs)
                          if (m.metadata_json or {}).get("stats")), None)
    finally:
        db.close()

    max_budget = models_hub.client("main").num_ctx
    accountant = ContextAccountant(
        mcp_registry=MCPRegistry.from_snapshot(mcp_manager.snapshot(ws), builtin_tools(sid, ws)),
        max_context_budget=max_budget,
        autocompact_setting=global_context_accountant.autocompact_setting,
    )
    stats = accountant.compute_accounting(
        messages=message_dicts,
        system_prompt=agent_core.build_system_prompt(ws, commands=commands_enabled),
        since_last_update_text=message_dicts[-1]["content"] if message_dicts else "",
    )
    total_est = stats["active_tokens_used"]
    pct = stats["used_percentage"]
    breakdown = stats["breakdown"]
    deferred = stats["deferred"]
    connectors = stats["connectors"]
    autocompact_setting = stats["autocompact_setting"]
    should_compact = stats["should_compact"]

    return jsonify({
        "session_id": sid,
        "last_call": last_call,
        "total_estimated_tokens": total_est,
        "max_context_budget": max_budget,
        "usage_percentage": pct,
        "breakdown": breakdown,
        "deferred": deferred,
        "connectors": connectors,
        "autocompact_setting": autocompact_setting,
        "should_compact": should_compact,
        "layers": {
            "L0_runtime_rules": {"tokens": breakdown.get("system_prompt", {}).get("tokens", 120), "status": "active", "description": "System safety guardrails & JSON tool-call schema"},
            "L1_tool_catalog": {"tokens": breakdown.get("system_tools", {}).get("tokens", 85), "status": "active", "description": "Built-in tools offered to the model"},
            "L2_workspace_context": {"tokens": 65 if ws else 20, "status": "active" if ws else "unassigned", "path": str(ws) if ws else None},
            "L4_references": {"tokens": 0, "status": "idle", "description": "No reference documents loaded"},
            "L5_recent_evidence": {"tokens": breakdown.get("messages", {}).get("tokens", 0), "status": "active", "description": "Recent file content and tool outputs"},
        }
    })


@app.route("/api/context/autocompact", methods=["POST"])
def configure_autocompact():
    """Configure auto-compaction threshold or trigger immediate compaction."""
    data = json_body("action")
    action = data.get("action")
    setting = data.get("setting")

    if setting:
        global_context_accountant.set_autocompact_setting(setting)

    sid = get_current_session_id()
    compacted = False
    reclaimed_tokens = 0

    if action == "compact_now" or data.get("compact_now"):
        db = SessionLocal()
        try:
            msgs = (
                db.query(ChatMessage)
                .filter(ChatMessage.session_id == sid)
                .order_by(ChatMessage.created_at.asc())
                .all()
            )
            cut = max(0, len(msgs) - 2)
            # Never separate tool results from the reply that requested them.
            while cut and msgs[cut].role == "tool":
                cut -= 1
            if cut:
                old_msgs = msgs[:cut]
                summary_content = (
                    f"**[Older messages removed]**\n"
                    f"{len(old_msgs)} earlier messages were deleted to free up context."
                )
                for m in old_msgs:
                    db.delete(m)

                checkpoint_msg = ChatMessage(
                    session_id=sid,
                    role="assistant",
                    content=summary_content,
                    # Sort the note before the messages that were kept.
                    created_at=msgs[cut].created_at - timedelta(microseconds=1),
                )
                db.add(checkpoint_msg)
                db.commit()
                compacted = True
                reclaimed_tokens = sum(len(m.content) // 4 for m in old_msgs)
        finally:
            db.close()

    current_setting = global_context_accountant.autocompact_setting
    return jsonify({
        "status": "success",
        "autocompact_setting": current_setting,
        "compacted": compacted,
        "reclaimed_tokens": reclaimed_tokens,
    })


def builtin_tools(sid: str, ws: Optional[Path]) -> list:
    """The built-in tools this chat offers the model, for the tool list and token counts."""
    db = SessionLocal()
    try:
        planning = agent_core.Permissions(db, sid, ws).planning()
    finally:
        db.close()
    specs = agent_core.builtin_specs(ws, commands_enabled, planning,
                                     web_access.tools() if web_access else [],
                                     worker=models_hub.client("worker") is not None,
                                     browser=bool(browser_access and browser_access.available()))
    return [(spec["function"]["name"], spec["function"]["description"],
             spec["function"]["parameters"]) for spec in specs]


def current_mcp_registry() -> "MCPRegistry":
    sid = get_current_session_id()
    ws = get_session_workspace(sid)
    return MCPRegistry.from_snapshot(mcp_manager.snapshot(ws), builtin_tools(sid, ws))


@app.route("/api/mcp/tools", methods=["GET"])
def list_mcp_tools():
    """List all tools (active and deferred) with schemas and token metrics."""
    sid = get_current_session_id()
    ws = get_session_workspace(sid)
    snapshot = mcp_manager.snapshot(ws)
    registry = MCPRegistry.from_snapshot(snapshot, builtin_tools(sid, ws))
    auto = {t.qualified_name for server in snapshot for t in server["tools"] if t.auto_approve}

    groups = [("System", registry.system_tools)]
    groups += [(c.name, c.tools) for c in registry.connectors.values()]
    tools_list = [
        {
            "name": t.name,
            "server": server,
            "description": t.description,
            "is_deferred": t.is_deferred,
            "tokens": t.estimated_tokens,
            "input_schema": t.input_schema,
            "builtin": server == "System",
            "auto_approve": t.name in auto,
        }
        for server, tools in groups
        for t in tools.values()
    ]

    return jsonify({
        "tools": tools_list,
        "total": len(tools_list),
        "active_count": sum(1 for t in tools_list if not t["is_deferred"]),
        "deferred_count": sum(1 for t in tools_list if t["is_deferred"]),
        "config_errors": mcp_manager.config_errors,
    })


@app.route("/api/mcp/tools/toggle", methods=["POST"])
def toggle_mcp_tool():
    """Enable (activate) or disable (defer) an MCP tool."""
    data = json_body("tool_name", "action")
    tool_name = data.get("tool_name")
    action = data.get("action", "toggle")

    if not tool_name:
        return jsonify({"error": "tool_name is required"}), 400

    registry = current_mcp_registry()
    if tool_name in registry.system_tools:
        return jsonify({"error": "Built-in tools are always active"}), 400
    found_tool = next(
        (c.tools[tool_name] for c in registry.connectors.values() if tool_name in c.tools), None
    )
    if not found_tool:
        return jsonify({"error": f"Tool '{tool_name}' not found"}), 404

    if action == "activate":
        deferred = False
    elif action == "defer":
        deferred = True
    else:
        deferred = not found_tool.is_deferred
    mcp_manager.set_deferred(tool_name, deferred)

    return jsonify({
        "status": "success",
        "tool_name": tool_name,
        "is_deferred": deferred,
        "tokens": found_tool.estimated_tokens,
    })


@app.route("/api/mcp/connectors", methods=["GET"])
def list_mcp_connectors():
    """List all configured MCP servers and their connection status."""
    connectors_data = [
        {
            "name": conn.name,
            "icon": conn.icon,
            "status": conn.status,
            "error": conn.error,
            "protocol_version": conn.protocol_version,
            "instructions": conn.instructions,
            "active_tools_count": sum(1 for t in conn.tools.values() if not t.is_deferred),
            "total_tools_count": len(conn.tools),
        }
        for conn in current_mcp_registry().connectors.values()
    ]
    return jsonify({"connectors": connectors_data, "config_errors": mcp_manager.config_errors})


# ---------------------------------------------------------------------------
# Approval-Gated MCP Tool Calls
# ---------------------------------------------------------------------------
@app.route("/api/mcp/calls", methods=["GET"])
def list_mcp_calls():
    """Recent MCP calls for the active session, newest first."""
    sid = get_current_session_id()
    db = SessionLocal()
    try:
        calls = (
            db.query(McpCallModel)
            .filter(McpCallModel.session_id == sid)
            .order_by(McpCallModel.id.desc())
            .limit(50)
            .all()
        )
        return jsonify({"calls": [agent_core.call_summary(c) for c in calls]})
    finally:
        db.close()


# Approved commands that are running now: call id -> (chat, command run).
_commands: dict = {}
_commands_lock = threading.Lock()
atexit.register(lambda: [run.stop() for _, run in list(_commands.values())])

STILL_RUNNING = "The user approved this command and it is still running. Do not request it again."


def rejection_reason(data: dict, decision: str) -> str:
    """What the user said when rejecting, if anything."""
    if decision != "reject":
        return ""
    return (data.get("reason") or "").strip()[:MAX_REASON_CHARS]


def command_running(sid: str) -> bool:
    with _commands_lock:
        return any(owner == sid for owner, _ in _commands.values())


def finish_call(db, call, text: str, is_error: bool, stopped: bool = False) -> None:
    """Store what an approved call returned, on the call and in its chat."""
    call.status = "STOPPED" if stopped else "FAILED" if is_error else "EXECUTED"
    call.result = text
    db.commit()
    agent_core.record_decision(
        db, call.session_id, "mcp_call", call.id, "approve", "error" if is_error else "ok", text,
        agent_core.call_summary(call), stopped=stopped)


def start_command(db, call, workspace: Path):
    """Start an approved command in the background. The caller holds _commands_lock."""
    call_id = call.id

    def record(result) -> None:
        own_db = SessionLocal()  # this runs on the command's own thread
        try:
            row = own_db.query(McpCallModel).filter(McpCallModel.id == call_id).first()
            if row:
                finish_call(own_db, row, agent_core.report(result), result.exit_code != 0,
                            result.stopped)
        finally:
            own_db.close()
            with _commands_lock:
                _commands.pop(call_id, None)

    # Where changes apply unseen, a new script must not stand in for a program on the PATH.
    unseen = agent_core.Permissions(db, call.session_id, workspace).mode() == agent_core.EDITS
    # Shown in the chat while it runs. Saved first, so it cannot overwrite the result.
    agent_core.record_decision(db, call.session_id, "mcp_call", call_id, "approve", "pending",
                               STILL_RUNNING, agent_core.call_summary(call))
    run = agent_core.CommandRun(call.arguments["command"], workspace, on_done=record,
                                path_programs_only=unseen).start()
    _commands[call_id] = (call.session_id, run)
    return run


def start_allowed_command(db, call_id: int, workspace: Path):
    """
    Run a command the user always allows, for the agent that asked for it. Returns None if
    it could not start; the reason is then the command's result.
    """
    call = db.query(McpCallModel).filter(McpCallModel.id == call_id).first()
    with _commands_lock:
        try:
            return start_command(db, call, workspace)
        except Exception as err:  # never leave a call stuck in RUNNING
            app.logger.exception("Command could not start")
            finish_call(db, call, f"The tool could not run: {err}", True)
            return None


@app.route("/api/mcp/calls/<int:call_id>/decision", methods=["POST"])
def decide_mcp_call(call_id: int):
    """
    Approve or reject one pending call. The reply says whether the agent can now
    continue; the client then calls /api/chat/stream with {"resume": true}.

    An approved command is waited for, unless the request says "background": true. Then
    the reply comes at once, and /output follows the command. A rejection may carry a
    "reason", which is passed to the model. An approval with "remember": true also allows
    this exact command, this tool, this web site or web searches in this folder from now
    on.
    """
    data = json_body("reason")
    decision = str(data.get("decision", "")).strip().lower()
    if decision not in ("approve", "reject"):
        return jsonify({"error": "Decision must be 'approve' or 'reject'"}), 400

    sid = get_current_session_id()
    ws = get_session_workspace(sid)
    ws_str = str(ws) if ws else None

    db = SessionLocal()
    try:
        call = db.query(McpCallModel).filter(McpCallModel.id == call_id).first()
        if not call:
            return jsonify({"error": f"Call #{call_id} not found"}), 404
        if call.session_id != sid:
            return jsonify({"error": "Access denied: call belongs to another session"}), 403
        if call.workspace != ws_str:
            return jsonify({"error": "Workspace mismatch: active workspace differs from the call's"}), 400

        is_command = call.tool == agent_core.RUN_COMMAND
        is_web = call.tool in web_core.WEB_TOOLS
        run = None
        # A command is claimed and registered in one step, so /output always finds it.
        with _commands_lock:
            # Claim the call atomically so it can never run twice.
            claimed = (
                db.query(McpCallModel)
                .filter(McpCallModel.id == call_id, McpCallModel.status == "PENDING")
                .update({
                    "status": "RUNNING" if decision == "approve" else "REJECTED",
                    "decided_at": datetime.now(timezone.utc),
                })
            )
            db.commit()
            if not claimed:
                return jsonify({"error": f"Call #{call_id} has already been decided"}), 400
            db.refresh(call)

            if decision == "approve" and data.get("remember") is True:
                permissions = agent_core.Permissions(db, sid, ws)
                if call.tool == web_core.WEB_FETCH:
                    permissions.allow(agent_core.SITE, web_core.site_of(call.arguments["url"]))
                elif call.tool == web_core.WEB_SEARCH:
                    permissions.allow(agent_core.SEARCH, web_core.WEB_SEARCH)
                elif not is_command:
                    permissions.allow(agent_core.TOOL, call.tool)
                elif commands_enabled:
                    permissions.allow(agent_core.COMMAND, call.arguments["command"])
                db.refresh(call)

            if decision == "approve" and is_command:
                if not (commands_enabled and ws):
                    finish_call(db, call, "Running commands is turned off.", True)
                else:
                    try:
                        run = start_command(db, call, ws)
                    except Exception as err:  # never leave a claimed call stuck in RUNNING
                        app.logger.exception("Command could not start")
                        finish_call(db, call, f"The tool could not run: {err}", True)

        if decision == "reject":
            agent_core.record_decision(
                db, sid, "mcp_call", call.id, decision, "rejected",
                "The user rejected this tool call. It did not run.",
                agent_core.call_summary(call), reason=rejection_reason(data, decision))
        elif is_web:
            try:
                if web_access and call.tool in web_access.tools():
                    limit = agent_core.result_limit_for(models_hub.client("main").num_ctx)
                    asked = agent_core.latest_request(agent_core.session_rows(db, sid))
                    text, worked = agent_core.web_result(
                        web_access, sid, call.tool, call.arguments, limit,
                        agent_core.names_in_message(asked))
                else:
                    text, worked = "Web access is turned off or not set up", False
            except Exception as err:  # never leave a claimed call stuck in RUNNING
                app.logger.exception("Web request failed")
                text, worked = f"The tool could not run: {type(err).__name__}", False
            finish_call(db, call, text, not worked)
        elif call.tool in browser_core.BROWSER_TOOLS:
            try:
                if browser_access:
                    limit = agent_core.result_limit_for(models_hub.client("main").num_ctx)
                    text, worked = agent_core.browser_result(
                        browser_access, sid, call.tool, call.arguments, limit)
                else:
                    text, worked = "The browser tools are turned off", False
            except Exception as err:  # never leave a claimed call stuck in RUNNING
                app.logger.exception("Browser action failed")
                text, worked = f"The tool could not run: {type(err).__name__}", False
            finish_call(db, call, text, not worked)
        elif not is_command:
            try:
                if mcp_manager.find_tool(call.tool, ws):
                    text, is_error = mcp_manager.call(call.tool, call.arguments, ws)
                else:
                    text, is_error = "Tool is no longer available or has been disabled", True
            except Exception as err:  # never leave a claimed call stuck in RUNNING
                app.logger.exception("Tool call failed")
                text, is_error = f"The tool could not run: {err}", True
            finish_call(db, call, text, is_error)
        elif run:
            if data.get("background") is True:
                return jsonify({"call": {**agent_core.call_summary(call), "status": "RUNNING"},
                                "resume": False})
            run.finished.wait()
        db.refresh(call)
        return jsonify({"call": agent_core.call_summary(call),
                        "resume": agent_core.can_resume(db, sid)})
    finally:
        db.close()


@app.route("/api/mcp/calls/<int:call_id>/output", methods=["GET"])
def command_output(call_id: int):
    """
    Follow an approved command: one JSON object per line, "output" as it arrives and
    "running" once a second while it is quiet, both with the seconds so far, then "done"
    with the final result. Leaving does not stop the command.
    """
    sid = get_current_session_id()
    db = SessionLocal()
    try:
        with _commands_lock:
            call = db.query(McpCallModel).filter(McpCallModel.id == call_id).first()
            if not call or call.session_id != sid or call.tool != agent_core.RUN_COMMAND:
                return jsonify({"error": f"Command #{call_id} not found in this chat"}), 404
            _, run = _commands.get(call_id, (None, None))
            if run is None and call.status == "RUNNING":  # left over from an earlier start
                finish_call(db, call, "Latch was closed while this command was running, so its "
                                      "result is unknown.", True, stopped=True)
    finally:
        db.close()

    def line(event: dict) -> str:
        return json.dumps(event, ensure_ascii=False) + "\n"

    def lines():
        if run:
            for text in run.follow():
                event = {"type": "output", "text": text} if text else {"type": "running"}
                yield line({**event, "seconds": int(run.seconds())})
            run.finished.wait(30)
        final_db = SessionLocal()
        try:
            row = final_db.query(McpCallModel).filter(McpCallModel.id == call_id).first()
            if row:
                yield line({"type": "done", "call": agent_core.call_summary(row),
                            "resume": agent_core.can_resume(final_db, sid)})
        finally:
            final_db.close()

    response = Response(stream_with_context(lines()), mimetype="application/x-ndjson")
    response.headers["Cache-Control"] = "no-store"
    return response


@app.route("/api/mcp/calls/<int:call_id>/stop", methods=["POST"])
def stop_command(call_id: int):
    """Stop a running command and everything it started."""
    sid = get_current_session_id()
    with _commands_lock:
        owner, run = _commands.get(call_id, (None, None))
    if run is None or owner != sid or not run.stop():
        return jsonify({"error": "That command is not running"}), 409
    return jsonify({"status": "stopping"})


# ---------------------------------------------------------------------------
# Safe Read-Only File Tools Endpoints
# ---------------------------------------------------------------------------
@app.route("/api/files", methods=["GET"])
@app.route("/files", methods=["GET"])
def api_list_files():
    """List regular files inside the active workspace."""
    sid = get_current_session_id()
    ws = get_session_workspace(sid)
    if not ws:
        return jsonify({"error": "No workspace configured for this session. Please set a workspace first."}), 400

    try:
        # The user sees all their files; secret ones are hidden only from the model.
        files = list_workspace_files(ws, include_secrets=True)
        return jsonify({"workspace": str(ws), "files": files,
                        "truncated": len(files) >= MAX_LIST_FILES})
    except Exception as err:
        return jsonify({"error": f"Failed to list files: {str(err)}"}), 500


@app.route("/api/file", methods=["GET"])
@app.route("/file", methods=["GET"])
def api_read_file():
    """Read a regular file inside the active workspace."""
    rel_path = request.args.get("path")
    if not rel_path:
        return jsonify({"error": "Path query parameter is required"}), 400

    sid = get_current_session_id()
    ws = get_session_workspace(sid)
    if not ws:
        return jsonify({"error": "No workspace configured for this session"}), 400

    try:
        content = read_workspace_file(ws, rel_path)
        return jsonify({"path": rel_path, "content": content})
    except FileNotFoundError as err:
        return jsonify({"error": str(err)}), 404
    except PermissionError as err:
        return jsonify({"error": str(err)}), 403
    except ValueError as err:
        return jsonify({"error": str(err)}), 400
    except Exception as err:
        return jsonify({"error": f"Read failed: {str(err)}"}), 500


@app.route("/api/search", methods=["POST"])
@app.route("/search", methods=["POST"])
def api_search_files():
    """Search code across workspace text files."""
    data = json_body("query")
    query = data.get("query")
    if not query:
        return jsonify({"error": "Query field is required"}), 400

    sid = get_current_session_id()
    ws = get_session_workspace(sid)
    if not ws:
        return jsonify({"error": "No workspace configured for this session"}), 400

    try:
        matches = search_workspace_files(ws, query)
        return jsonify({"query": query, "count": len(matches), "matches": matches})
    except ValueError as err:
        return jsonify({"error": str(err)}), 400
    except Exception as err:
        return jsonify({"error": f"Search failed: {str(err)}"}), 500


# ---------------------------------------------------------------------------
# Approval-Gated File Modification Proposals
# ---------------------------------------------------------------------------
@app.route("/api/proposals", methods=["POST"])
@app.route("/propose_edit", methods=["POST"])
def create_proposal():
    """
    Create a new file modification proposal.
    Calculates unified diff and stores with PENDING approval status.
    Never modifies files on disk.
    """
    data = json_body("path", "new_content")
    rel_path = data.get("path")
    new_content = data.get("new_content")

    if not rel_path or new_content is None:
        return jsonify({"error": "Both 'path' and 'new_content' are required"}), 400

    sid = get_current_session_id()
    ws = get_session_workspace(sid)
    if not ws:
        return jsonify({"error": "No workspace configured for this session"}), 400

    db = SessionLocal()
    try:
        proposal = agent_core.create_proposal(db, sid, ws, rel_path, new_content)
        return jsonify({
            "proposal_id": proposal.id,
            "session_id": sid,
            "file_path": proposal.file_path,
            "diff": proposal.diff,
            "status": proposal.status,
            "created_at": proposal.created_at.isoformat() if proposal.created_at else None,
        })
    except PermissionError as err:
        return jsonify({"error": str(err)}), 403
    except (OSError, ValueError) as err:
        return jsonify({"error": f"Cannot prepare this change: {err}"}), 400
    finally:
        db.close()


@app.route("/api/proposals", methods=["GET"])
@app.route("/proposals", methods=["GET"])
def list_proposals():
    """List pending proposals for the active session only (Session Isolation)."""
    sid = get_current_session_id()
    ws = get_session_workspace(sid)
    if not ws:
        return jsonify({"proposals": []})

    db = SessionLocal()
    try:
        proposals = (
            db.query(FileProposal)
            .filter(
                FileProposal.session_id == sid,
                FileProposal.workspace == str(ws),
                FileProposal.status == "PENDING",
            )
            .order_by(FileProposal.created_at.desc())
            .all()
        )
        return jsonify({
            "proposals": [
                {
                    "id": p.id,
                    "session_id": p.session_id,
                    "file_path": p.file_path,
                    "diff": p.diff,
                    "status": p.status,
                    "hash": p.content_hash,
                    "action": p.action or "write",
                    "new_path": p.new_path,
                    "created_at": p.created_at.isoformat() if p.created_at else None,
                }
                for p in proposals
            ]
        })
    finally:
        db.close()


@app.route("/api/proposals/<int:proposal_id>/decision", methods=["POST"])
@app.route("/proposals/<int:proposal_id>/decision", methods=["POST"])
def decide_proposal(proposal_id: int):
    """
    Approve or reject a proposal.
    Enforces session isolation, workspace matching, and single-decision enforcement.
    Applies change to disk ONLY when explicitly approved.
    A rejection may carry a "reason", which is passed to the model.
    """
    data = json_body("reason")
    decision = data.get("decision")
    if decision is None:
        if "approve" in data:
            decision = "approve" if data["approve"] else "reject"
        else:
            return jsonify({"error": "Decision ('approve' or 'reject') is required"}), 400

    decision = str(decision).strip().lower()
    if decision not in ("approve", "reject"):
        return jsonify({"error": "Decision must be 'approve' or 'reject'"}), 400

    sid = get_current_session_id()
    ws = get_session_workspace(sid)
    if not ws:
        return jsonify({"error": "Active session has no configured workspace"}), 400

    db = SessionLocal()
    try:
        proposal = db.query(FileProposal).filter(FileProposal.id == proposal_id).first()
        if not proposal:
            return jsonify({"error": f"Proposal #{proposal_id} not found"}), 404

        # Strict session & workspace binding check
        if proposal.session_id != sid:
            return jsonify({"error": "Access denied: Proposal does not belong to the active session"}), 403

        if proposal.workspace != str(ws):
            return jsonify({"error": "Workspace mismatch: Active workspace differs from proposal workspace"}), 400

        if proposal.status != "PENDING":
            return jsonify({"error": f"Proposal #{proposal_id} has already been {proposal.status.lower()}"}), 400

        # The page sends the hash of the diff it showed: never apply a newer one unseen.
        seen = data.get("hash")
        if decision == "approve" and seen and seen != proposal.content_hash:
            return jsonify({"error": "This change was updated after you saw it. Review it again.",
                            "status": "CHANGED"}), 409

        now = datetime.now(timezone.utc)
        if decision == "approve":
            # Re-verify content hash to ensure proposal was not altered
            if agent_core.digest(proposal) != proposal.content_hash:
                proposal.status = "REJECTED"
                proposal.error_message = "Content hash integrity check failed"
                db.commit()
                agent_core.record_decision(
                    db, sid, "proposal", proposal.id, "reject", "error",
                    "The change failed an integrity check and was not applied.",
                    agent_core.proposal_summary(proposal))
                return jsonify({"error": "Proposal content integrity check failed"}), 400

            try:
                agent_core.apply_change(ws, proposal)
            except agent_core.ChangedSince:
                proposal.status = "STALE"
                proposal.decided_at = now
                db.commit()
                message = agent_core.text_for(proposal, "stale")
                agent_core.record_decision(
                    db, sid, "proposal", proposal.id, "approve", "error", message,
                    agent_core.proposal_summary(proposal))
                return jsonify({"error": message, "status": "STALE",
                                "resume": agent_core.can_resume(db, sid)}), 409
            except Exception as err:
                proposal.error_message = str(err)
                db.commit()
                return jsonify({"error": f"Failed to change the file: {str(err)}"}), 500
            proposal.status = "APPROVED"
            message = agent_core.text_for(proposal, "done")
            outcome, result = "ok", agent_core.result_for_model(ws, proposal, "approved")
        else:
            # Rejection: File remains strictly untouched!
            proposal.status = "REJECTED"
            message = agent_core.text_for(proposal, "declined")
            outcome, result = "rejected", agent_core.text_for(proposal, "rejected")

        proposal.decided_at = now
        db.commit()
        agent_core.record_decision(db, sid, "proposal", proposal.id, decision, outcome, result,
                                   agent_core.proposal_summary(proposal),
                                   reason=rejection_reason(data, decision))
        return jsonify({
            "status": proposal.status,
            "proposal_id": proposal.id,
            "file_path": proposal.file_path,
            "message": message,
            "resume": agent_core.can_resume(db, sid),
        })
    finally:
        db.close()


@app.route("/api/proposals/<int:proposal_id>/review", methods=["POST"])
def review_proposal(proposal_id: int):
    """Ask the reviewer model for a second opinion on a waiting change."""
    reviewer = models_hub.client("reviewer")
    if reviewer is None:
        return jsonify({"error": "Choose a reviewer model in the Model tab first"}), 400
    sid = get_current_session_id()
    ws = get_session_workspace(sid)

    db = SessionLocal()
    try:
        proposal = db.query(FileProposal).filter(FileProposal.id == proposal_id).first()
        if not proposal or proposal.session_id != sid or proposal.workspace != str(ws):
            return jsonify({"error": f"Proposal #{proposal_id} not found in this chat"}), 404
        if proposal.status != "PENDING":
            return jsonify({"error": "Only a waiting change can be reviewed"}), 400
        asked = agent_core.latest_request(agent_core.session_rows(db, sid))
        path, diff, digest = proposal.file_path, proposal.diff, proposal.content_hash
    finally:
        db.close()

    try:
        text = agent_core.review_change(reviewer, asked, path, diff)
    except ModelError as err:
        return jsonify({"error": str(err)}), 502
    review = {"text": text, "model": reviewer.model, "hash": digest,
              "provider": getattr(reviewer, "provider", "ollama")}
    db = SessionLocal()
    try:
        agent_core.save_review(db, sid, proposal_id, review)
    finally:
        db.close()
    return jsonify({"review": review})


@app.route("/api/proposals/<int:proposal_id>/undo", methods=["POST"])
def undo_proposal(proposal_id: int):
    """Put a file back to how it was before an applied change, if it has not changed since."""
    sid = get_current_session_id()
    ws = get_session_workspace(sid)
    if not ws:
        return jsonify({"error": "Active session has no configured workspace"}), 400

    db = SessionLocal()
    try:
        proposal = db.query(FileProposal).filter(FileProposal.id == proposal_id).first()
        if not proposal:
            return jsonify({"error": f"Proposal #{proposal_id} not found"}), 404
        if proposal.session_id != sid:
            return jsonify({"error": "Access denied: Proposal does not belong to the active session"}), 403
        if proposal.workspace != str(ws):
            return jsonify({"error": "Workspace mismatch: Active workspace differs from proposal workspace"}), 400
        if proposal.status != "APPROVED":
            return jsonify({"error": "Only an applied change can be undone"}), 400

        try:
            agent_core.undo_change(ws, proposal)
        except agent_core.ChangedSince as err:
            return jsonify({"error": f"{err}, so it was not undone."}), 409
        except (OSError, ValueError) as err:
            return jsonify({"error": f"Could not undo: {err}"}), 500

        proposal.status = "UNDONE"
        proposal.decided_at = datetime.now(timezone.utc)
        db.commit()
        agent_core.record_decision(
            db, sid, "proposal", proposal.id, "undo", "rejected",
            agent_core.text_for(proposal, "undone"),
            agent_core.proposal_summary(proposal))
        return jsonify({"status": "UNDONE", "proposal_id": proposal.id, "file_path": proposal.file_path})
    finally:
        db.close()


# ---------------------------------------------------------------------------
# Chat: the streaming agent
# ---------------------------------------------------------------------------
_busy_sessions: set = set()
_busy_lock = threading.Lock()


def start_agent_turn():
    """
    Validate a chat request and reserve the session.
    Returns (session_id, events, release) or (error_response, status).
    """
    data = json_body("prompt", "start_plan")
    resume = data.get("resume") is True
    carry_on = data.get("continue") is True  # go on after pausing at the step limit
    # "ask" or "edits": carry out the plan the chat ends with, in that mode.
    start_plan = data.get("start_plan")
    steps_first = data.get("steps") is True  # split the message into steps first
    qa = data.get("qa") is True             # test a website on its own
    verify = data.get("verify") is True     # test, review and fix what gets changed
    run_plan = data.get("run_plan")          # the steps as the user left them
    if run_plan is not None:
        try:
            run_plan = agent_core.clean_steps(run_plan)
        except ValueError as err:
            return jsonify({"error": str(err)}), 400
    if start_plan is not None and start_plan not in (agent_core.ASK, agent_core.EDITS):
        return jsonify({"error": "start_plan must be 'ask' or 'edits'"}), 400
    prompt = (data.get("prompt") or "").strip()
    wanted = data.get("images")  # ids of images added with /api/images
    if not (prompt or resume or carry_on or start_plan or wanted or run_plan):
        return jsonify({"error": "Empty prompt"}), 400

    sid = get_current_session_id()
    ws = get_session_workspace(sid)
    images = []
    if wanted and not resume and not carry_on and not start_plan:
        db = SessionLocal()
        try:
            images = agent_core.image_refs(db, sid, wanted)
        except ValueError as err:
            return jsonify({"error": str(err)}), 400
        finally:
            db.close()
    with _busy_lock:
        if sid in _busy_sessions:
            return jsonify({"error": "This chat is still working on the last message"}), 409
        _busy_sessions.add(sid)

    released = []

    def release() -> None:
        # May be called twice; only the first call frees this reservation.
        with _busy_lock:
            if not released:
                released.append(True)
                _busy_sessions.discard(sid)

    plan = None
    if start_plan:
        db = SessionLocal()
        try:
            plan, problem = leave_plan_mode(db, sid, ws, start_plan)
        finally:
            db.close()
        if problem:
            release()
            return jsonify({"error": problem}), 400
        resume = carry_on = False
    elif resume or carry_on:
        db = SessionLocal()
        try:
            ready = (agent_core.can_resume(db, sid) if resume
                     else agent_core.paused(agent_core.session_rows(db, sid)))
        finally:
            db.close()
        if not ready:
            release()
            return jsonify({"error": "There is nothing to continue"}), 400
    elif run_plan is None:
        title_new_chat(sid, prompt or "Image")
    agent = agent_core.Agent(
        models_hub.client("main"), mcp_manager, SessionLocal, commands=commands_enabled,
        fallback=models_hub.client("fallback"), helper=models_hub.client("helper"),
        start_command=start_allowed_command if commands_enabled else None, web=web_access,
        browser=browser_access,
        worker=models_hub.client("worker"))
    new_message = None if resume or carry_on or start_plan or run_plan else prompt
    return sid, agent.run(sid, ws, new_message, plan=plan, images=images,
                          steps_first=steps_first, run_plan=run_plan, qa=qa,
                          verify=verify), release


def leave_plan_mode(db, sid: str, ws: Optional[Path], mode: str):
    """Switch to `mode` to carry out the chat's plan. Returns (plan, None) or (None, why not)."""
    plan = agent_core.plan_to_start(agent_core.session_rows(db, sid))
    if not (plan and agent_core.Permissions(db, sid, ws).planning()):
        return None, "There is no plan to start"
    if mode == agent_core.EDITS:
        problem = edits_problem(db, sid, ws)
        if problem:
            return None, f"Changes must keep asking, because {problem}."
    set_mode(db, sid, mode)
    return plan, None


def title_new_chat(sid: str, prompt: str) -> None:
    """Name a chat after its first message, unless it already has its own name."""
    _name_chat_after(sid, prompt)


@app.route("/api/chat/stream", methods=["POST"])
def chat_stream():
    """Run the agent and send its events as one JSON object per line."""
    started = start_agent_turn()
    if len(started) == 2:
        return started
    _, events, release = started

    def lines():
        try:
            for event in events:
                yield json.dumps(event, ensure_ascii=False, default=str) + "\n"
        except Exception as err:  # the status line is already sent: report in the stream
            app.logger.exception("Agent run failed")
            yield json.dumps({"type": "error", "message": f"Internal error: {type(err).__name__}"}) + "\n"
        finally:
            events.close()  # saves partial work if the browser disconnected
            release()

    response = Response(stream_with_context(lines()), mimetype="application/x-ndjson")
    response.headers["Cache-Control"] = "no-store"
    response.call_on_close(release)
    return response


_loop_lock = threading.Lock()
_loop_stops: dict = {}
_loop_runs: dict = {}
_loop_latest_id = ""
_loop_loaded = False
_loop_state_file = Path(__file__).resolve().parent / "state" / "loop_runs.json"
_loop_legacy_file = Path(__file__).resolve().parent / "state" / "last_loop_run.json"
_LOOP_MAX_EVENTS = 1500


def _loop_runs_dir() -> Path:
    return _loop_state_file.with_suffix("")


def _write_json(path: Path, data) -> None:
    from core.saving import write_json
    write_json(path, data)


def _save_loop_state_locked(run_id: str = "") -> None:
    """One file per run, so a running build rewrites only its own. No id: all of them."""
    try:
        for rid, run in _loop_runs.items():
            if not run_id or rid == run_id:
                _write_json(_loop_runs_dir() / f"{rid}.json", run)
    except OSError:
        pass


def _forget_loop_run_locked(run_id: str) -> None:
    stop = _loop_stops.pop(run_id, None)
    if stop:
        stop.set()
    _loop_runs.pop(run_id, None)
    try:
        (_loop_runs_dir() / f"{run_id}.json").unlink(missing_ok=True)
    except OSError:
        pass


def _ensure_loop_loaded_locked() -> None:
    global _loop_loaded, _loop_latest_id
    if _loop_loaded:
        return
    _loop_loaded = True
    found = {}

    def take(run):
        # The copy that got further wins.
        if isinstance(run, dict) and run.get("run_id"):
            known = found.get(run["run_id"])
            if not known or len(run.get("events") or []) > len(known.get("events") or []):
                found[run["run_id"]] = run

    migrate = _loop_state_file.is_file()  # runs saved by an earlier version, in one file
    try:
        for path in _loop_runs_dir().glob("*.json"):
            take(json.loads(path.read_text(encoding="utf-8")))
        if migrate:
            for run in json.loads(_loop_state_file.read_text(encoding="utf-8"))["runs"].values():
                take(run)
    except (OSError, ValueError, KeyError, AttributeError):
        app.logger.warning("Some saved runs could not be read", exc_info=True)
        migrate = False
    found = list(found.values())
    for r in found:
        if not (isinstance(r, dict) and r.get("run_id")):
            continue
        if r.get("status") == "running":  # Latch was closed while it ran
            r["status"] = "stopped"
            r["ended_at"] = r.get("ended_at") or r.get("saved_at") or r.get("started_at", 0.0)
        _loop_runs[r["run_id"]] = r
    if _loop_runs:
        _loop_latest_id = max(_loop_runs, key=lambda k: _loop_runs[k].get("started_at", 0.0))
    if migrate:
        _save_loop_state_locked()
        try:  # kept, but not read again, so a removed run stays removed
            _loop_state_file.replace(_loop_state_file.with_name("loop_runs.old.json"))
        except OSError:
            pass


def _run_summary(r: dict) -> dict:
    events = r.get("events") or []
    calls = sum(1 for e in events if e.get("type") == "model_call")
    rep = r.get("report") or {}
    counts = rep.get("counts") or {}
    if not counts:
        for e in reversed(events):
            if e.get("type") == "test_run" and e.get("counts"):
                counts = e["counts"]
                break
    return {
        "run_id": r.get("run_id", ""),
        "session_id": r.get("session_id", ""),
        "status": r.get("status", "idle"),
        "feature": r.get("feature", ""),
        "language": r.get("language", ""),
        "modular": bool(r.get("modular", False)),
        "started_at": r.get("started_at", 0.0),
        "ended_at": r.get("ended_at", 0.0),
        "calls": calls,
        "tests_passed": counts.get("passed", 0),
        "tests_total": rep.get("test_defs") or counts.get("total", 0),
    }


_loop_saved_at = 0.0
_LOOP_SAVE_EVERY = 3.0  # seconds: a live run sends several events a second
_LOOP_DROPPABLE = ("model_chunk", "model_call_start", "rate_limit_wait")


def _number_event(run: dict, ev: dict) -> dict:
    """Each new or changed event gets the next number, so a page can ask only for what it has not seen."""
    ev["n"] = run["n"] = run.get("n", len(run["events"])) + 1
    return ev


def _chunk_key(ev: dict) -> tuple:
    return ev.get("role"), ev.get("module"), ev.get("attempt"), ev.get("call")


def _record_loop_event(ev: dict, run_id: str) -> None:
    global _loop_saved_at
    from core.agent.coding_loop.events import preview
    with _loop_lock:
        r = _loop_runs.get(run_id)
        if not r:
            return
        ev_type = ev.get("type")
        events = r["events"]
        # A copy, and only what JSON can hold: one odd value in one event made the whole build unreadable for the page.
        ev = json.loads(json.dumps(ev, default=lambda x: sorted(map(str, x)) if isinstance(x, (set, frozenset)) else str(x)))
        ev = {"ts": time.time(), **ev}  # some events come without the time; the screen needs it on all
        if ev_type == "model_chunk":
            for prev in reversed(events):
                if _chunk_key(prev) == _chunk_key(ev):
                    if prev.get("type") == "model_chunk" and prev.get("kind") == ev.get("kind"):
                        prev["text"] = preview((prev.get("text") or "") + (ev.get("text") or ""))
                        _number_event(r, prev)
                        return
                    if prev.get("type") != "model_chunk":
                        break
            # "whole": this is all of the live text so far, not one piece of it.
            events.append(_number_event(r, {**ev, "whole": True}))
            return  # live text is only kept in memory
        if ev_type == "model_call":
            # The finished call holds the whole text, so the live pieces can go.
            events[:] = [e for e in events
                         if not (e.get("type") == "model_chunk" and _chunk_key(e) == _chunk_key(ev))]
            ev = {**ev, "reply": preview(str(ev.get("reply") or "")),
                  "thinking": preview(str(ev.get("thinking") or ""))}
        events.append(_number_event(r, dict(ev)))
        if len(events) > _LOOP_MAX_EVENTS:
            spare = next((i for i, e in enumerate(events) if e.get("type") in _LOOP_DROPPABLE), None)
            if spare is not None:
                del events[spare]
        if ev_type == "report":
            r["report"] = ev
        if ev_type in ("report", "run_end"):
            if r["status"] == "running":
                r["status"] = "passed" if ev.get("passed") else "failed"
            r["ended_at"] = time.time()
        elif ev_type == "error":
            if r["status"] == "running":
                r["status"] = "error"
            r["ended_at"] = time.time()
        if ev_type in ("report", "run_end", "error", "module_done", "autopilot_plan", "autopilot_applied") \
                or time.time() - _loop_saved_at >= _LOOP_SAVE_EVERY:
            _loop_saved_at = r["saved_at"] = time.time()
            _save_loop_state_locked(run_id)


@app.route("/api/coding_loop/runs", methods=["GET"])
def coding_loop_runs():
    """Return history summary of coding loop runs (optionally filtered by session_id)."""
    sid = str(request.args.get("session_id") or "").strip()
    with _loop_lock:
        _ensure_loop_loaded_locked()
        ordered = sorted(_loop_runs.values(), key=lambda x: x.get("started_at", 0.0), reverse=True)
        if sid:
            ordered = [r for r in ordered if r.get("session_id") == sid]
        latest = ordered[0]["run_id"] if ordered else ""
        resp = jsonify({
            "latest_id": latest if sid else _loop_latest_id,
            "runs": [_run_summary(r) for r in ordered],
        })
    resp.headers["Cache-Control"] = "no-store"
    return resp


@app.route("/api/coding_loop/status", methods=["GET"])
def coding_loop_status():
    """
    Return full state/events for one coding loop run (scoped by session_id when provided).
    `after`: only the events numbered higher; a long run is megabytes and is asked for every few seconds.
    """
    after = request.args.get("after", 0, type=int) or 0
    req_id = str(request.args.get("run_id") or "").strip()
    sid = str(request.args.get("session_id") or "").strip()
    with _loop_lock:
        _ensure_loop_loaded_locked()
        if req_id and req_id in _loop_runs:
            rid = req_id
        elif sid:
            matching = sorted(
                (r for r in _loop_runs.values() if r.get("session_id") == sid),
                key=lambda x: x.get("started_at", 0.0),
                reverse=True,
            )
            rid = matching[0]["run_id"] if matching else ""
        else:
            rid = _loop_latest_id
        r = _loop_runs.get(rid)
        if not r:
            data = {"run_id": "", "session_id": sid, "status": "idle", "feature": "", "language": "",
                    "modular": False, "started_at": 0.0, "ended_at": 0.0, "events": [], "report": None}
        else:
            data = {
                "run_id": r["run_id"],
                "session_id": r.get("session_id", ""),
                "status": r["status"],
                "feature": r["feature"],
                "language": r["language"],
                "modular": r["modular"],
                "started_at": r["started_at"],
                "ended_at": r["ended_at"],
                "events": [e for e in r["events"] if not after or e.get("n", 0) > after],
                "n": r.get("n", 0),
                "report": r["report"],
            }
    resp = jsonify(data)
    resp.headers["Cache-Control"] = "no-store"
    return resp


@app.route("/api/coding_loop/stop", methods=["POST"])
def coding_loop_stop():
    """Signal one active coding loop run (or latest) to stop cleanly."""
    payload = request.get_json(silent=True) or {}
    req_id = str(payload.get("run_id") or "").strip()
    with _loop_lock:
        _ensure_loop_loaded_locked()
        rid = req_id if req_id in _loop_runs else _loop_latest_id
        r = _loop_runs.get(rid)
        if not r or r["status"] != "running":
            return jsonify({"ok": True, "status": r["status"] if r else "idle", "run_id": rid})
        ev_stop = _loop_stops.get(rid)
        if ev_stop:
            ev_stop.set()
        r["status"] = "stopped"
        r["ended_at"] = time.time()
        r["events"].append(_number_event(r, {
            "type": "run_end",
            "ts": r["ended_at"],
            "passed": False,
            "seconds": round(max(0.0, time.time() - (r["started_at"] or time.time())), 2),
            "total_api_calls": sum(1 for e in r["events"] if e.get("type") == "model_call"),
            "counts": {},
            "test_defs": 0,
            "error": "Stopped by user.",
        }))
        _save_loop_state_locked()
    return jsonify({"ok": True, "status": "stopped", "run_id": rid})


@app.route("/api/coding_loop/clear", methods=["POST"])
def coding_loop_clear():
    """Remove one run from history (or clear all when no run_id is given)."""
    global _loop_latest_id
    payload = request.get_json(silent=True) or {}
    req_id = str(payload.get("run_id") or "").strip()
    with _loop_lock:
        _ensure_loop_loaded_locked()
        for rid in [req_id] if req_id in _loop_runs else list(_loop_runs):
            _forget_loop_run_locked(rid)
        if _loop_latest_id not in _loop_runs:
            _loop_latest_id = max(_loop_runs, key=lambda k: _loop_runs[k].get("started_at", 0.0), default="")
    return jsonify({"ok": True, "latest_id": _loop_latest_id})


@app.route("/api/coding_loop/run", methods=["POST"])
def coding_loop_run():
    """Launch a new coding loop run (supports multiple concurrent runs + history)."""
    global _loop_latest_id
    data = request.get_json(silent=True) or {}
    feature = str(data.get("feature") or "").strip()
    language = str(data.get("language") or "python").strip().lower()
    modular = bool(data.get("modular", False))
    sid = get_current_session_id()
    ws = get_session_workspace(sid)
    if not ws:
        return jsonify({"error": "Choose a project folder first."}), 400
    if not feature:
        return jsonify({"error": "feature is required."}), 400

    from core.agent.coding_loop import CodingLoop, LoopConfig, normalize_language, run_wave_build
    try:
        lang = normalize_language(language)
    except ValueError as exc:
        return jsonify({"error": str(exc)}), 400

    stop_event = threading.Event()
    with _loop_lock:
        _ensure_loop_loaded_locked()
        run_id = f"{int(time.time() * 1000)}_{len(_loop_runs) + 1}"
        _loop_stops[run_id] = stop_event
        _loop_runs[run_id] = {
            "run_id": run_id,
            "session_id": sid,
            "status": "running",
            "feature": feature,
            "language": lang,
            "modular": modular,
            "started_at": time.time(),
            "ended_at": 0.0,
            "events": [{"type": "run_meta", "run_id": run_id, "feature": feature}],
            "report": None,
        }
        _loop_latest_id = run_id
        _save_loop_state_locked()

    event_queue: "queue.Queue" = queue.Queue()
    sentinel = object()
    event_queue.put_nowait({"type": "run_meta", "run_id": run_id, "session_id": sid, "feature": feature})

    def emit(ev):
        _record_loop_event(ev, run_id)
        try:
            event_queue.put_nowait(ev)
        except Exception:
            pass

    def make_main():
        if stop_event.is_set():
            raise InterruptedError("Stopped by user.")
        return models_hub.client("main")

    def make_reviewer():
        if stop_event.is_set():
            raise InterruptedError("Stopped by user.")
        return models_hub.client("reviewer") or models_hub.client("main")

    def make_reporter():
        return models_hub.client("helper")

    def runner_thread():
        try:
            cfg = LoopConfig(
                max_tasks=int(data.get("max_tasks") or 6),
                max_fix_rounds=int(data.get("max_fix_rounds") or 5),
                run_lint=bool(data.get("run_lint", True)),
                use_worktree=bool(data.get("use_worktree", True)),
                allow_local=bool(data.get("allow_local", False)),
            )
            if modular:
                wave = run_wave_build(
                    workspace=ws,
                    feature=feature,
                    language=lang,
                    model_factory=make_main,
                    verifier_factory=make_reviewer,
                    max_workers=int(data.get("max_workers") or 4),
                    max_fix_rounds=int(data.get("max_fix_rounds") or 3),
                    allow_local=bool(data.get("allow_local", False)),
                    on_event=emit,
                )
                lines = [
                    f"Wave build {'PASSED' if wave.passed else 'FAILED'} in {wave.total_seconds}s "
                    f"({wave.total_api_calls} API calls, {wave.total_rate_wait_s}s wait)",
                    f"Final suite: exit={wave.final_exit_code} {wave.final_counts.passed}/{wave.final_test_defs} passed",
                    "",
                ]
                for m in wave.modules:
                    lines.append(
                        f"- {m.name}: {m.status.upper()} | calls={m.api_calls} | "
                        f"{m.seconds}s | {m.counts.passed}/{m.test_defs} {m.error[:120]}"
                    )
                if wave.final_verifier_feedback:
                    lines.extend(["", f"Verifier: {wave.final_verifier_feedback[:600]}"])
                emit({
                    "type": "report",
                    "passed": wave.passed,
                    "exit_code": wave.final_exit_code,
                    "counts": wave.final_counts.to_dict(),
                    "changed_files": wave.merged_files,
                    "report_text": "\n".join(lines),
                    "duration_s": wave.total_seconds,
                })
            else:
                loop = CodingLoop(
                    model_factory=make_main,
                    verifier_factory=make_reviewer,
                    reporter_factory=make_reporter,
                    config=cfg,
                    on_event=emit,
                )
                report = loop.run(ws, feature, lang)
                emit({
                    "type": "report",
                    "passed": report.passed,
                    "exit_code": report.final_exit_code,
                    "counts": report.final_counts.to_dict(),
                    "changed_files": report.changed_files,
                    "report_text": report.report_text,
                    "duration_s": report.duration_s,
                })
        except InterruptedError:
            pass
        except Exception as exc:
            emit({"type": "error", "message": str(exc)})
        finally:
            event_queue.put(sentinel)

    worker = threading.Thread(target=runner_thread, daemon=True)
    worker.start()

    def stream():
        while True:
            item = event_queue.get()
            if item is sentinel:
                break
            yield json.dumps(item, ensure_ascii=False, default=str) + "\n"

    response = Response(stream_with_context(stream()), mimetype="application/x-ndjson")
    response.headers["Cache-Control"] = "no-store"
    return response


def _autopilot_request():
    """The project folder, idea and language of an autopilot request, or an error reply."""
    from core.agent.coding_loop import normalize_language, require_big_model
    data = request.get_json(silent=True) or {}
    idea = str(data.get("idea") or "").strip()
    sid = get_current_session_id()
    ws = get_session_workspace(sid)
    if not ws:
        return None, (jsonify({"error": "Choose a project folder first."}), 400)
    if not idea:
        return None, (jsonify({"error": "Describe what you want first."}), 400)
    try:
        lang = normalize_language(str(data.get("language") or "python"))
        require_big_model(models_hub.client("main"))
    except (ValueError, ModelError) as exc:
        return None, (jsonify({"error": str(exc)}), 400)
    return (data, idea, lang, sid, Path(ws)), None


@app.route("/api/autopilot/questions", methods=["POST"])
def autopilot_questions():
    req, error = _autopilot_request()
    if error:
        return error
    data, idea, lang, sid, ws = req
    from core.agent.coding_loop.autopilot import Stopped, ask_questions
    from core.agent.coding_loop.planning_jobs import stoppable
    jobs = _planning()
    record, stop = jobs.begin(sid, "questions", _planning_about(data, idea, lang))
    _name_chat_after(sid, idea)
    try:
        questions = ask_questions(stoppable(lambda: models_hub.client("main"), stop), idea, ws)
    except Stopped:
        return jsonify({"error": "Stopped."}), 409
    except (ValueError, ModelError) as exc:
        jobs.finish(sid, record, "error", message=str(exc))
        return jsonify({"error": str(exc)}), 502
    if not jobs.finish(sid, record, questions=questions):
        return jsonify({"error": "Stopped."}), 409
    return jsonify({"questions": questions})


@app.route("/api/autopilot/plan", methods=["POST"])
def autopilot_plan():
    req, error = _autopilot_request()
    if error:
        return error
    data, idea, lang, sid, ws = req
    from core.agent.coding_loop.autopilot import make_plan
    from core.agent.coding_loop.modes import pick_mode
    asked_mode = str(data.get("mode") or "auto")
    data["mode"] = pick_mode(asked_mode, idea)
    # One developer is the normal way. The whole team is for who asks for it, and for what one reply cannot hold.
    data["one"] = asked_mode != "deep" and (data.get("previous") or {}).get("simple", True)
    if data.get("stream") and not data.get("previous"):
        return _stream_team_plan(data, idea, lang, ws, sid)
    try:
        from core.agent.coding_loop.single import simple_plan
        plan = data["one"] and simple_plan(
            lambda: models_hub.client("main"), idea, ws, lang, answers=data.get("answers") or [],
            previous=data.get("previous"), feedback=str(data.get("feedback") or "").strip())
        plan = plan or make_plan(lambda: models_hub.client("main"), idea, ws, lang, data["mode"],
                         answers=data.get("answers") or [], previous=data.get("previous"),
                         feedback=str(data.get("feedback") or "").strip())
    except (ValueError, ModelError) as exc:
        return jsonify({"error": str(exc)}), 502
    return jsonify({"plan": plan})


_draft_lock = threading.Lock()


def _drafts_path() -> Path:
    return _loop_state_file.parent / "autopilot_drafts.json"


def _read_drafts() -> dict:
    try:
        return json.loads(_drafts_path().read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}


def _set_draft(session_id: str, draft) -> None:
    with _draft_lock:
        drafts = _read_drafts()
        if draft:
            drafts[session_id] = draft
        elif drafts.pop(session_id, None) is None:
            return
        _write_json(_drafts_path(), drafts)


_planning_jobs = None


def _planning():
    """The questions and planning records, one per chat, beside the other Autopilot files."""
    global _planning_jobs
    if _planning_jobs is None:
        from core.agent.coding_loop.planning_jobs import Jobs
        _planning_jobs = Jobs(lambda: _loop_state_file.parent / "planning")
    return _planning_jobs


def _planning_about(data: dict, idea: str, lang: str) -> dict:
    return {"idea": idea, "language": lang, "mode": data.get("mode") or "auto", "auto": bool(data.get("auto")),
            "answers": data.get("answers") or []}


@app.route("/api/autopilot/planning")
def autopilot_planning():
    """What is being asked or planned for this chat, or was, so a reloaded page can pick it up."""
    response = jsonify({"planning": _planning().get(get_current_session_id())})
    response.headers["Cache-Control"] = "no-store"
    return response


_person_answers: dict = {}


@app.route("/api/autopilot/answer", methods=["POST"])
def autopilot_answer():
    """The person's answer to a question the project lead stopped for."""
    body = json_body()
    waiting = _person_answers.get(get_current_session_id())
    if not waiting or waiting["id"] != str(body.get("id")):
        return jsonify({"error": "Nothing is waiting for that answer."}), 409
    waiting["answer"] = str(body.get("answer") or "")[:4000]
    waiting["event"].set()
    return jsonify({"ok": True})


@app.route("/api/autopilot/stop_planning", methods=["POST"])
def autopilot_stop_planning():
    _planning().clear(get_current_session_id())
    return jsonify({"ok": True})


def _stream_team_plan(data: dict, idea: str, lang: str, ws: Path, sid: str):
    """Plan with the whole department, saying who is doing what as it goes."""
    from core.agent.coding_loop.autopilot import lessons_text
    from core.agent.coding_loop.single import simple_plan
    from core.agent.company.meeting import make_company_plan
    from core.agent.coding_loop.planning_jobs import stoppable
    events: "queue.Queue" = queue.Queue()
    jobs = _planning()
    record, stop = jobs.begin(sid, "plan", _planning_about(data, idea, lang))
    _name_chat_after(sid, idea)

    def heard(event):
        jobs.member(sid, record, event)
        events.put(event)

    def ask_person(question, suggestion):
        """Wait for the person; None when stopped, so the reading closest to their words is taken."""
        ident = str(time.time_ns())
        waiting = _person_answers[sid] = {"id": ident, "event": threading.Event(), "answer": None}
        asked = {"type": "ask", "id": ident, "question": question, "suggestion": suggestion}
        jobs.note(sid, record, question=asked)
        events.put(asked)
        while not waiting["event"].wait(1.0):
            if stop.is_set():
                return None
        jobs.note(sid, record, question=None)
        return waiting["answer"] or suggestion

    def job():
        try:
            plan = data["one"] and simple_plan(stoppable(lambda: models_hub.client("main"), stop), idea, ws, lang,
                                               answers=data.get("answers") or [], on_team=heard)
            plan = plan or make_company_plan(
                stoppable(lambda: models_hub.client("main"), stop),
                stoppable(lambda: models_hub.client("reviewer") or models_hub.client("main"), stop),
                idea, ws, lang, answers=data.get("answers") or [], on_team=heard,
                mode=data["mode"], web=web_access, lessons=lessons_text(_loop_state_file.parent / "lessons.json", ws.resolve()),
                autonomous=bool(data.get("auto")), ask_person=ask_person,
                records_folder=_loop_state_file.parent / "company" / str(record["id"]))
            jobs.finish(sid, record, plan=plan)
            events.put({"type": "plan", "plan": plan})
        except Exception as exc:
            app.logger.debug("Planning failed", exc_info=True)
            jobs.finish(sid, record, "error", message=str(exc))
            events.put({"type": "error", "message": str(exc)})
        finally:
            events.put(None)

    threading.Thread(target=job, daemon=True).start()

    def stream():
        while (item := events.get()) is not None:
            yield json.dumps(item, ensure_ascii=False) + "\n"

    response = Response(stream_with_context(stream()), mimetype="application/x-ndjson")
    response.headers["Cache-Control"] = "no-store"
    return response


@app.route("/api/autopilot/draft", methods=["GET", "POST"])
def autopilot_draft():
    """What this chat has typed, answered and planned but not started."""
    sid = get_current_session_id()
    if request.method == "GET":
        with _loop_lock:  # while a build runs, a half-typed form must not be shown over it
            building = any(r.get("session_id") == sid and r.get("status") == "running" for r in _loop_runs.values())
        response = jsonify({"draft": None if building else _read_drafts().get(sid)})
        response.headers["Cache-Control"] = "no-store"
        return response
    draft = json_body().get("draft")
    if draft is not None and (not isinstance(draft, dict) or len(json.dumps(draft)) > 11_000_000):
        return jsonify({"error": "That draft cannot be saved."}), 400
    _set_draft(sid, draft)
    return jsonify({"ok": True})


NAME_CHATS = True  # tests switch the extra call off


def _name_chat_after(session_id: str, idea: str, only_cut: str = "") -> None:
    """
    A chat without a name of its own is called after what is asked in it: its first words at once, and a moment
    later a short name from a small call. A name the person gave is never touched.
    `only_cut`: also replace this earlier automatic name.
    """
    from core.agent.naming import ask_name, quick_name

    def put(name: str, instead_of) -> bool:
        db = SessionLocal()
        try:
            chat = db.query(SessionModel).filter(SessionModel.session_id == session_id).first()
            if not chat or not name or not instead_of(chat.name):
                return False
            chat.name = name[:128]
            db.commit()
            return True
        finally:
            db.close()

    first = quick_name(idea)
    if not put(first, lambda now: now == f"Session {session_id[:8]}" or (only_cut and now == only_cut)):
        return

    def better() -> None:
        try:
            client = models_hub.client("helper") or models_hub.client("main")
            put(ask_name(client, idea), lambda now: now == first)
        except Exception:
            app.logger.debug("No name for the chat", exc_info=True)

    if NAME_CHATS:
        threading.Thread(target=better, daemon=True).start()


def _name_old_chats() -> None:
    """Chats from before names were made: those that built something get one too."""
    with _loop_lock:
        _ensure_loop_loaded_locked()
        asked = {r.get("session_id"): str(r.get("feature") or "") for r in _loop_runs.values() if r.get("autopilot")}
    db = SessionLocal()
    try:
        chats = [(c.session_id, c.name) for c in db.query(SessionModel).all()]
    finally:
        db.close()
    for sid, name in chats:
        idea = asked.get(sid) or (_planning().get(sid) or {}).get("idea") or ""
        cut = " ".join(idea.split())[:60]
        if idea and (name == f"Session {sid[:8]}" or (name == cut and len(cut) > 40)):
            _name_chat_after(sid, idea, only_cut=cut)


def _autopilot_statuses() -> dict:
    """The state of each chat's latest Autopilot run."""
    with _loop_lock:
        _ensure_loop_loaded_locked()
        ordered = sorted(_loop_runs.values(), key=lambda r: r.get("started_at", 0.0))
        return {r.get("session_id"): r["status"] for r in ordered if r.get("autopilot")}


@app.route("/api/autopilot/run", methods=["POST"])
def autopilot_run():
    """Build an approved plan; progress is streamed and kept with the other loop runs."""
    global _loop_latest_id
    req, error = _autopilot_request()
    if error:
        return error
    data, idea, lang, sid, ws = req
    from core.agent.coding_loop.autopilot import Autopilot, follow_up_plan, normalize_plan
    from core.agent.coding_loop.single import OneDeveloper
    from core.agent.company.build import Company
    from core.agent.coding_loop.hunt import plan_for_board, run_bug_hunt
    swarm = data.get("mode") in ("find", "fix")  # chosen by name: no plan to approve
    from core.agent.coding_loop.modes import pick_mode, run_until_done
    from core.agent.coding_loop.qa_dept import inspect
    from core.agent.company.scout import scout
    mode = pick_mode(str(data.get("mode") or "auto"), idea)
    try:
        plan = plan_for_board(idea, data.get("mode") == "fix", ws, web_access is not None) if swarm else normalize_plan(data.get("plan"), ws, lang)
    except ValueError as exc:
        return jsonify({"error": str(exc)}), 400
    plan["request"] = idea

    stop_event = threading.Event()
    with _loop_lock:
        _ensure_loop_loaded_locked()
        if any(r.get("autopilot") and r.get("workspace") == str(ws) and r["status"] == "running"
               for r in _loop_runs.values()):
            return jsonify({"error": "A build is already running on this project."}), 409
        run_id = f"{int(time.time() * 1000)}_{len(_loop_runs) + 1}"
        _loop_stops[run_id] = stop_event
        _loop_runs[run_id] = {
            "run_id": run_id, "session_id": sid, "status": "running", "feature": idea,
            "language": lang, "modular": True, "autopilot": True, "workspace": str(ws),
            "started_at": time.time(), "ended_at": 0.0, "report": None,
            "events": [{"type": "run_meta", "run_id": run_id, "feature": idea}],
        }
        _loop_latest_id = run_id
        _save_loop_state_locked(run_id)
    _set_draft(sid, None)
    _planning().clear(sid)
    _name_chat_after(sid, idea)

    event_queue: "queue.Queue" = queue.Queue()
    sentinel = object()
    event_queue.put_nowait({"type": "run_meta", "run_id": run_id, "session_id": sid, "feature": idea})

    def emit(ev):
        _record_loop_event(ev, run_id)
        event_queue.put_nowait(ev)

    team = data.get("team")
    if isinstance(team, dict) and team and len(json.dumps(team)) <= 11_000_000:
        emit({"type": "meeting", "team": team})  # so the planning room is there after a reload

    def job():
        try:
            main = lambda: models_hub.client("main")
            reviewer = lambda: models_hub.client("reviewer") or models_hub.client("main")

            builder = Company if plan.get("company") else Autopilot

            def engine(carry):
                return builder(
                    ws, lang, main, reviewer, on_event=emit, stop=stop_event, mode=mode, carry=carry,
                    supervise=mode != "quick",
                    max_workers=int(data.get("max_workers") or 6),
                    backup_dir=_loop_state_file.parent / "loop_backups" / run_id,
                    keep_dir=_loop_state_file.parent / "autopilot_work",
                    lessons_file=_loop_state_file.parent / "lessons.json")

            def next_plan(done, report):
                emit({"type": "stage", "id": "replan", "detail": "", "at": time.time(), "ts": time.time()})
                emit({"type": "team", "id": "lead", "name": "Tech lead", "state": "running", "text": report})
                return follow_up_plan(main, done, report, ws, lang, on_decided=lambda text, lines: emit({
                    "type": "decided", "id": "replan", "title": "Next round", "text": text, "lines": lines,
                    "at": time.time(), "ts": time.time()}))

            def qa(first):
                if stop_event.is_set():
                    return [], []
                emit({"type": "stage", "id": "inspect", "detail": "", "at": time.time(), "ts": time.time()})
                budget = min(int((getattr(main(), "num_ctx", 0) or 32768) * 1.6), 160_000)
                papers = plan.get("documents") or {}
                about = "\n\n".join(f"{k}:\n{papers[k]}" for k in ("words", "brief", "decisions", "contract")
                                     if papers.get(k)) or idea
                before = papers.get("project", "")
                before = "" if "(empty project)" in before else before
                found = inspect(reviewer, about, ws, budget, emit, improvements=first and mode == "deep", mode=mode,
                                who=(plan.get("company") or {}).get("inspectors"), before=before)
                old = sum(i["kind"] == "earlier" for i in found[0])
                emit({"type": "decided", "id": "inspect", "title": "Inspectors", "at": time.time(), "ts": time.time(),
                      "text": f"{len(found[0]) - old or 'Nothing'} to fix" + (f", {old} already so before" if old else ""),
                      "lines": [("already so before, left as it is" if i["kind"] == "earlier" else i["kind"]) + f": {i['what']}"
                                for i in found[0]][:40]})
                return found

            if plan.get("simple") and not swarm:
                emit({"type": "report", **OneDeveloper(
                    ws, lang, main, reviewer, on_event=emit, stop=stop_event, mode="standard" if mode == "deep" else mode,
                    backup_dir=_loop_state_file.parent / "loop_backups" / run_id).run(plan)})
            elif swarm:
                emit({"type": "report", **run_bug_hunt(
                    mode == "fix", reviewer, lambda: engine(None), ws, lang,
                    f"{data.get('focus') or ''}\n\nThe project as it is (read by a program):\n"
                    f"{scout(ws, lang, run_tests=False)['record'][:6000]}", emit,
                    stop_event, web=web_access)})
            else:
                emit({"type": "report", **run_until_done(engine, plan, mode, next_plan, stop_event, qa)})
        except Exception as exc:
            app.logger.debug("Autopilot run failed", exc_info=True)
            emit({"type": "error", "message": str(exc)})
        finally:
            event_queue.put(sentinel)

    threading.Thread(target=job, daemon=True).start()

    def stream():
        while True:
            item = event_queue.get()
            if item is sentinel:
                break
            yield json.dumps(item, ensure_ascii=False, default=str) + "\n"

    response = Response(stream_with_context(stream()), mimetype="application/x-ndjson")
    response.headers["Cache-Control"] = "no-store"
    return response


@app.route("/api/autopilot/undo", methods=["POST"])
def autopilot_undo():
    """Put back the files one build changed."""
    run_id = str((request.get_json(silent=True) or {}).get("run_id") or "")
    with _loop_lock:
        _ensure_loop_loaded_locked()
        run = _loop_runs.get(run_id)
    if not run or not run.get("autopilot"):
        return jsonify({"error": "There is nothing to undo for this run."}), 404
    from core.agent.coding_loop.autopilot import undo
    try:
        restored, skipped = undo(Path(run["workspace"]), _loop_state_file.parent / "loop_backups" / run_id)
    except (OSError, ValueError) as exc:
        return jsonify({"error": str(exc)}), 400
    return jsonify({"restored": restored, "skipped": skipped})


_warming = threading.Lock()


@app.route("/api/chat/warm", methods=["POST"])
def warm_chat():
    """
    While the user types, have a local model read the chat so far, so the reply starts
    sooner. Cloud models are never sent anything here. Returns at once.
    """
    sid = get_current_session_id()
    ws = get_session_workspace(sid)
    main = models_hub.client("main")
    if getattr(main, "provider", None) != "ollama" or not hasattr(main, "prepare"):
        return jsonify({"status": "skipped", "reason": "Only a local model is prepared"})
    with _busy_lock:
        if sid in _busy_sessions:
            return jsonify({"status": "skipped", "reason": "The chat is working"})
    if not _warming.acquire(blocking=False):
        return jsonify({"status": "skipped", "reason": "Already preparing"})

    def work():
        try:
            agent_core.Agent(main, mcp_manager, SessionLocal, commands=commands_enabled,
                             web=web_access, worker=models_hub.client("worker"),
                             browser=browser_access).warm(sid, ws)
        except Exception:  # only a head start: the real request reports any problem
            app.logger.debug("Preparing the model failed", exc_info=True)
        finally:
            _warming.release()

    threading.Thread(target=work, daemon=True).start()
    return jsonify({"status": "warming"})


@app.route("/chat", methods=["POST"])
def chat():
    """The same agent without streaming: returns once it finishes or needs approval."""
    started = start_agent_turn()
    if len(started) == 2:
        return started
    sid, events, release = started
    try:
        collected = list(events)
    finally:
        release()

    error = next((e["message"] for e in collected if e["type"] == "error"), None)
    if error:
        return jsonify({"error": error, "session_id": sid}), 502

    replies = [e["message"] for e in collected if e["type"] == "assistant"]
    results = [e["message"]["metadata"] for e in collected if e["type"] == "tool"]
    # An allowed command is not waiting for anyone: it ran as part of this reply.
    waiting = [m for m in results if m.get("status") == "pending" and not m.get("auto")]
    # A later edit in the same reply may have added to a proposal.
    updates = (e["message"]["metadata"].get("proposal")
               for e in collected if e["type"] == "tool_update")
    latest = {proposal["id"]: proposal for proposal in updates if proposal}
    proposals = [latest.get(m["proposal"]["id"], m["proposal"]) for m in waiting if "proposal" in m]
    done = next((e for e in reversed(collected) if e["type"] == "done"), {})

    db = SessionLocal()
    try:
        history = [agent_core.serialize_message(m) for m in agent_core.session_rows(db, sid)]
    finally:
        db.close()
    return jsonify({
        "session_id": sid,
        "response": replies[-1]["content"] if replies else "",
        "reason": done.get("reason"),
        "proposal": proposals[0] if proposals else None,
        "mcp_calls": [m["mcp_call"] for m in waiting if "mcp_call" in m],
        "history": history,
    })


def queue_state(db, sid: str) -> dict:
    """The messages waiting to be read, and whether the agent can be continued to read them."""
    waiting = [{"id": m.id, "content": m.content, "images": m.images or []}
               for m in agent_core.queued_messages(db, sid)]
    return {"messages": waiting, "ready": bool(waiting) and agent_core.can_resume(db, sid)}


@app.route("/api/chat/queue", methods=["GET", "POST"])
def message_queue():
    """
    Messages sent while the agent works. It reads them before its next model call. If it
    stops first, the client continues the chat with {"resume": true}, or waits for the
    user's decisions.
    """
    prompt, wanted = "", None
    if request.method == "POST":
        data = json_body("prompt")
        prompt, wanted = (data.get("prompt") or "").strip(), data.get("images")
        if not prompt and not wanted:
            return jsonify({"error": "Empty prompt"}), 400
        if len(prompt) > MAX_QUEUED_CHARS:
            return jsonify({"error": "That message is too long to queue"}), 400
    sid = get_current_session_id()
    db = SessionLocal()
    try:
        if prompt or wanted:
            if len(agent_core.queued_messages(db, sid)) >= MAX_QUEUED:
                return jsonify({"error": "Too many messages are waiting already"}), 409
            try:
                images = agent_core.image_refs(db, sid, wanted)
            except ValueError as err:
                return jsonify({"error": str(err)}), 400
            db.add(QueuedMessage(session_id=sid, content=prompt, images=images or None))
            db.commit()
        return jsonify(queue_state(db, sid))
    finally:
        db.close()


@app.route("/api/chat/queue/<int:message_id>", methods=["DELETE"])
def remove_queued_message(message_id: int):
    """Take back a message the agent has not read yet."""
    sid = get_current_session_id()
    db = SessionLocal()
    try:
        removed = db.query(QueuedMessage).filter(
            QueuedMessage.id == message_id, QueuedMessage.session_id == sid).delete()
        db.commit()
        if not removed:
            return jsonify({"error": "That message was already read or removed"}), 404
        return jsonify(queue_state(db, sid))
    finally:
        db.close()


# ---------------------------------------------------------------------------
# Images attached to messages
# ---------------------------------------------------------------------------
@app.errorhandler(413)
def too_large(_error):
    return jsonify({"error": "That is too large to send"}), 413


@app.route("/api/qa/<run_id>/<name>", methods=["GET"])
def qa_file(run_id: str, name: str):
    """A QA report or one of its screenshots."""
    if not (re.fullmatch(r"[0-9a-f-]{10,40}", run_id) and re.fullmatch(r"report\.md|case-\d+\.jpg", name)):
        return jsonify({"error": "Not found"}), 404
    kind = "text/plain; charset=utf-8" if name.endswith(".md") else "image/jpeg"
    return send_from_directory(DB_PATH.parent / "reports" / run_id, name, mimetype=kind)


@app.route("/api/images", methods=["POST"])
def add_image():
    """Keep an image for this chat, so that a message can attach it by its id."""
    data = json_body("name", "data")
    encoded = data.get("data") or ""
    if len(encoded) > agent_core.MAX_IMAGE_BYTES * 4 // 3 + 4:
        return jsonify({"error": "That image is too large"}), 400
    try:
        raw = base64.b64decode(encoded, validate=True)
    except (binascii.Error, ValueError):
        return jsonify({"error": "The image data could not be read"}), 400
    sid = get_current_session_id()
    db = SessionLocal()
    try:
        return jsonify({"image": agent_core.save_image(db, sid, data.get("name") or "", raw)})
    except ValueError as err:
        return jsonify({"error": str(err)}), 400
    finally:
        db.close()


@app.route("/api/images/<int:image_id>", methods=["GET", "DELETE"])
def one_image(image_id: int):
    """Show one of this chat's images, or remove one that no message uses."""
    sid = get_current_session_id()
    db = SessionLocal()
    try:
        if request.method == "DELETE":
            if not agent_core.delete_unused_image(db, sid, image_id):
                return jsonify({"error": "That image is in use or was not found"}), 404
            return jsonify({"status": "removed"})
        row = agent_core.load_image(db, sid, image_id)
        if not row:
            return jsonify({"error": "Image not found"}), 404
        response = Response(row.data, mimetype=row.media_type)
        response.headers["X-Content-Type-Options"] = "nosniff"
        response.headers["Content-Security-Policy"] = "default-src 'none'"
        response.headers["Cache-Control"] = "private, max-age=3600"
        return response
    finally:
        db.close()


@app.route("/api/web", methods=["GET"])
def web_status():
    """Whether the web tools are on, and which search service has a key."""
    service = web_access.search_service() if web_access else None
    return jsonify({
        "enabled": web_access is not None,
        "search": service.label if service else None,
        "key_names": [item.key_env for item in web_core.SERVICES],
        "keys_file": str(KEYS_PATH),
    })


# ---------------------------------------------------------------------------
# Permissions: what may happen without asking
# ---------------------------------------------------------------------------
def edits_problem(db, sid: str, ws: Optional[Path]) -> Optional[str]:
    """Why this chat cannot apply changes automatically, if it cannot."""
    if not ws:
        return "no project folder is selected"
    problem = agent_core.broad_folder_problem(ws)
    if problem:
        return problem
    if agent_core.Permissions(db, sid, ws).read_web():
        return "this chat has read from the web (a new or cleared chat can apply them)"
    return None


def set_mode(db, sid: str, mode: str) -> None:
    chat_session = db.query(SessionModel).filter(SessionModel.session_id == sid).first()
    chat_session.permission_mode = None if mode == agent_core.ASK else mode
    db.commit()


def permission_state(db, sid: str, ws: Optional[Path]) -> dict:
    permissions = agent_core.Permissions(db, sid, ws)
    mode = permissions.mode()
    return {
        "mode": mode,
        "edits_problem": edits_problem(db, sid, ws),
        "web_read": permissions.read_web(),
        "rules": permissions.rules(),
        # In plan mode: whether the chat ends with a reply that can be started as a plan.
        "plan_ready": (mode == agent_core.PLAN
                       and agent_core.plan_to_start(agent_core.session_rows(db, sid)) is not None),
    }


@app.route("/api/permissions", methods=["GET", "POST"])
def permissions_settings():
    """This chat's mode, and what is always allowed in its folder."""
    mode = None
    if request.method == "POST":
        mode = json_body("mode").get("mode")
        if mode not in agent_core.MODES:
            return jsonify({"error": "Mode must be 'ask', 'edits' or 'plan'"}), 400
    sid = get_current_session_id()
    ws = get_session_workspace(sid)
    db = SessionLocal()
    try:
        if mode == agent_core.EDITS:
            problem = edits_problem(db, sid, ws)
            if problem:
                return jsonify({"error": f"Changes must keep asking, because {problem}."}), 400
        if mode:
            set_mode(db, sid, mode)
        return jsonify(permission_state(db, sid, ws))
    finally:
        db.close()


@app.route("/api/permissions/rules/<int:rule_id>", methods=["DELETE"])
def forget_permission(rule_id: int):
    """Ask again for something that was always allowed in this folder."""
    sid = get_current_session_id()
    ws = get_session_workspace(sid)
    db = SessionLocal()
    try:
        if not agent_core.Permissions(db, sid, ws).forget(rule_id):
            return jsonify({"error": "That permission is not set for this folder"}), 404
        return jsonify(permission_state(db, sid, ws))
    finally:
        db.close()


@app.route("/api/tasks", methods=["GET", "DELETE"])
def task_list():
    """The agent's to-do list for this chat. The user can dismiss it."""
    sid = get_current_session_id()
    db = SessionLocal()
    try:
        if request.method == "DELETE":
            agent_core.save_tasks(db, sid, [])
        return jsonify({"tasks": agent_core.session_tasks(db, sid)})
    finally:
        db.close()


@app.route("/history", methods=["GET"])
def get_history():
    """Retrieve chat history for the active session."""
    sid = get_current_session_id()
    db = SessionLocal()
    try:
        msgs = (
            db.query(ChatMessage)
            .filter(ChatMessage.session_id == sid)
            .order_by(ChatMessage.created_at.asc(), ChatMessage.id.asc())
            .all()
        )
        return jsonify({
            "session_id": sid,
            "history": [agent_core.serialize_message(m) for m in msgs],
        })
    finally:
        db.close()


@app.route("/clear", methods=["POST"])
def clear_history():
    """Clear chat messages for active session, and drop requests still waiting."""
    sid = get_current_session_id()
    if command_running(sid):
        return jsonify({"error": "Stop the command running in this chat before clearing it"}), 409
    db = SessionLocal()
    try:
        # Clearing forgets what was read from the web. Automatic changes, held back until
        # now, must not resume unannounced.
        permissions = agent_core.Permissions(db, sid, get_session_workspace(sid))
        if permissions.read_web() and permissions.mode() == agent_core.EDITS:
            set_mode(db, sid, agent_core.ASK)
        db.query(SessionModel).filter(SessionModel.session_id == sid).update({"step_run": None})
        for model in (ChatMessage, QueuedMessage, ImageAttachment):
            db.query(model).filter(model.session_id == sid).delete()
        agent_core.save_tasks(db, sid, [])
        # Copies of deleted and renamed files were kept for Undo, which goes with the cards.
        db.query(FileProposal).filter(FileProposal.session_id == sid).update({"old_bytes": None})
        # Their cards are gone with the chat, so they must not stay approvable.
        now = datetime.now(timezone.utc)
        for model in (FileProposal, McpCallModel):
            db.query(model).filter(model.session_id == sid, model.status == "PENDING").update(
                {"status": "REJECTED", "decided_at": now})
        db.commit()
        return jsonify({"status": "cleared", "session_id": sid, "history": []})
    finally:
        db.close()


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Latch web app")
    parser.add_argument("--host", default=HOST, help=f"Host interface to bind (default: {HOST})")
    parser.add_argument("--port", type=int, default=PORT, help=f"Port to bind (default: {PORT})")
    parser.add_argument("--no-browser", action="store_true",
                        help="Only print the link to open, without opening a browser")
    cli_args = parser.parse_args()

    if cli_args.host not in ("0.0.0.0", "::"):
        ALLOWED_HOSTS.add(cli_args.host.lower())

    STATE_DIR = Path(__file__).parent / "state"
    STATE_DIR.mkdir(parents=True, exist_ok=True)
    from core.saving import sweep
    sweep(STATE_DIR)  # half-written files of a crash
    threading.Timer(3, _name_old_chats).start()
    display_host = "127.0.0.1" if cli_args.host in ("0.0.0.0", "127.0.0.1") else cli_args.host
    if ":" in display_host:
        display_host = f"[{display_host}]"
    link = f"http://{display_host}:{cli_args.port}/?token={LAUNCH_TOKEN}"
    print(f"Latch is starting (bound to {cli_args.host}:{cli_args.port}).")
    print(f"Open it with this link, which works until Latch stops:\n\n    {link}\n")
    if not cli_args.no_browser:
        threading.Timer(1.5, webbrowser.open, (link,)).start()
    app.run(host=cli_args.host, port=cli_args.port, debug=False, use_reloader=False)
