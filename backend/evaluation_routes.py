
import json
import os
import re
import threading

from datetime import datetime, timezone
from pathlib import Path

from flask import Blueprint, jsonify, request


bp = Blueprint(
    "healspace_evaluation",
    __name__,
    url_prefix="/evaluation",
)

EVAL_DIR = Path(__file__).resolve().parents[1] / "evaluation"
SESSIONS_DIR = EVAL_DIR / "sessions"

SESSIONS_DIR.mkdir(parents=True, exist_ok=True)

LOCK = threading.Lock()
ID_PATTERN = re.compile(r"^[a-f0-9-]{36}$")
MAX_CHARS = 24000


def now():
    return datetime.now(timezone.utc).isoformat()


def safe_text(value):
    if not isinstance(value, str):
        return ""
    return value[:MAX_CHARS]


def load_session(session_id):
    if (
        not isinstance(session_id, str)
        or not ID_PATTERN.fullmatch(session_id)
    ):
        return None

    path = SESSIONS_DIR / f"{session_id}.json"

    if not path.exists():
        return None

    return json.loads(path.read_text(encoding="utf-8"))


def save_session(session_id, data):
    path = SESSIONS_DIR / f"{session_id}.json"
    temporary = SESSIONS_DIR / f"{session_id}.tmp"

    temporary.write_text(
        json.dumps(data, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    os.replace(temporary, path)


@bp.post("/start")
def start_evaluation_session():
    payload = request.get_json(silent=True) or {}

    session_id = payload.get("session_id")

    if (
        not isinstance(session_id, str)
        or not ID_PATTERN.fullmatch(session_id)
    ):
        return jsonify(error="Invalid session ID"), 400

    with LOCK:
        if load_session(session_id) is not None:
            return jsonify(
                ok=True,
                session_id=session_id,
            )

        data = {
            "session_id": session_id,
            "rag_type": "vector_rag",
            "started_at": now(),
            "finished_at": None,

            "character": safe_text(
                payload.get("character")
            ),

            "background": safe_text(
                payload.get("background")
            ),

            "diagnosis": safe_text(
                payload.get("diagnosis")
            ),

            "therapist_goal": "",
            "turns": [],
        }

        if not data["character"] or not data["background"]:
            return jsonify(
                error="Missing character or background"
            ), 400

        save_session(session_id, data)

    return jsonify(
        ok=True,
        session_id=session_id,
    )


@bp.post("/turn")
def save_evaluation_turn():
    payload = request.get_json(silent=True) or {}

    session_id = payload.get("session_id")

    with LOCK:
        data = load_session(session_id)

        if not data:
            return jsonify(error="Unknown session"), 404

        if data["finished_at"]:
            return jsonify(
                error="Session already finished"
            ), 409

        user = safe_text(payload.get("user"))
        assistant = safe_text(payload.get("assistant"))

        if not user or not assistant:
            return jsonify(
                error="User and assistant text required"
            ), 400

        context = payload.get("retrieval_context")

        if not (
            isinstance(context, list)
            and all(isinstance(x, str) for x in context)
        ):
            context = []

        data["turns"].append({
            "user": user,
            "assistant": assistant,
            "retrieval_context": [
                safe_text(x) for x in context[:10]
            ],
            "recorded_at": now(),
        })

        save_session(session_id, data)

    return jsonify(
        ok=True,
        recorded_turns=len(data["turns"]),
    )


@bp.post("/finish")
def finish_evaluation_session():
    payload = request.get_json(silent=True) or {}

    with LOCK:
        data = load_session(payload.get("session_id"))

        if not data:
            return jsonify(error="Unknown session"), 404

        if not data["finished_at"]:
            data["finished_at"] = now()

        save_session(data["session_id"], data)

    return jsonify(
        ok=True,
        recorded_turns=len(data["turns"]),
    )
