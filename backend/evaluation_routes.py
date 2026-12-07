
"""
Heal-SPACE — Evaluation Session Routes

Records browser conversations for evaluation.

Endpoints:
    POST /evaluation/start
    POST /evaluation/turn
    POST /evaluation/finish

Session data:
    evaluation/sessions/session_<number>_<UTC timestamp>_<session_id>.json

Supports:
    - Character and patient background
    - Diagnosis and therapist goal
    - Completed text and voice conversations
    - Vector RAG retrieval context
    - Full Qdrant retrieval metadata
    - Session timestamps
"""

import json
import math
import uuid

from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path
from threading import Lock

from flask import Blueprint, jsonify, request

from psychodrama_adherence import LABEL, MODEL, evaluate_reply, missing_passage_ids, summarize


# ============================================================
# CONFIGURATION
# ============================================================

bp = Blueprint(
    "evaluation",
    __name__,
    url_prefix="/evaluation",
)

BASE_DIR = Path(__file__).resolve().parents[1]

SESSIONS_DIR = (
    BASE_DIR / "evaluation" / "sessions"
)

SESSIONS_DIR.mkdir(
    parents=True,
    exist_ok=True,
)

# Protect read-modify-write operations from concurrent requests.
session_lock = Lock()
scoring_worker = ThreadPoolExecutor(max_workers=1, thread_name_prefix="adherence")


# ============================================================
# HELPERS
# ============================================================

def now():
    """Return the current UTC timestamp."""
    return datetime.now(
        timezone.utc
    ).isoformat()


def safe_text(value):
    """Convert supported values into strings."""
    if value is None:
        return ""

    if isinstance(value, str):
        return value

    return str(value)


def valid_session_id(session_id):
    """
    Allow only valid UUIDs as session identifiers.

    This prevents unsafe filenames and path traversal.
    """
    try:
        return str(uuid.UUID(str(session_id)))
    except (ValueError, TypeError, AttributeError):
        return None


def get_session_path(session_id):
    """Find a transcript by UUID, including older UUID-only files."""
    valid_id = valid_session_id(session_id)

    if not valid_id:
        raise ValueError("Invalid session ID.")

    legacy_path = SESSIONS_DIR / f"{valid_id}.json"
    if legacy_path.is_file():
        return legacy_path
    return next(SESSIONS_DIR.glob(f"session_*_{valid_id}.json"), None)


def numbered_session_path(data, number):
    session_id = valid_session_id(data["session_id"])
    if not session_id:
        raise ValueError("Invalid session ID.")
    started_at = datetime.fromisoformat(data["started_at"]).astimezone(timezone.utc)
    timestamp = started_at.strftime("%Y-%m-%d_%H%M%SZ")
    return SESSIONS_DIR / f"session_{number:03d}_{timestamp}_{session_id}.json"


def next_session_number():
    numbers = (
        path.name.split("_", 2)[1]
        for path in SESSIONS_DIR.glob("session_*_*.json")
    )
    existing_numbers = (
        int(number) for number in numbers if number.isascii() and number.isdecimal()
    )
    return max(existing_numbers, default=0) + 1


def load_session(session_id):
    """Read an existing session JSON file."""
    path = get_session_path(session_id)

    if path is None:
        return None

    with path.open(
        "r",
        encoding="utf-8",
    ) as file:
        return json.load(file)


def save_session(data):
    """
    Save a session using an atomic file replacement
    to avoid partially written JSON documents.
    """
    path = get_session_path(data["session_id"])
    if path is None:
        path = numbered_session_path(data, next_session_number())

    temp_path = path.with_suffix(".tmp")

    with temp_path.open(
        "w",
        encoding="utf-8",
    ) as file:
        json.dump(
            data,
            file,
            ensure_ascii=False,
            indent=2,
            allow_nan=False,
        )

    temp_path.replace(path)


def scoring_context(session, turn_index):
    turn = session["turns"][turn_index]
    retrieved_passages = [
        {"id": source.get("passage_id") or None, "text": source["matched_text"]}
        for source in turn.get("retrieval_sources", []) if source.get("matched_text")
    ]
    if not retrieved_passages:
        retrieved_passages = [
            {"id": None, "text": passage}
            for passage in turn.get("retrieval_context", [])
        ]
    return {
        "assigned_character": session["character"],
        "scenario_and_established_facts": session["background"],
        "prior_dialogue": [
            {"client": previous["user"], "avatar": previous["assistant"]}
            for previous in session["turns"][:turn_index]
        ],
        "therapist_goal": session.get("therapist_goal", ""),
        "therapist_directions": turn.get("therapist_directions", ""),
        "latest_client_message": turn["user"],
        "final_avatar_reply": turn["assistant"],
        "retrieved_passages": retrieved_passages,
        "expected_passage_ids": turn.get("expected_passage_ids", []),
    }


def score_turn(session_id, turn_id, context):
    try:
        result = evaluate_reply(context)
    except RuntimeError as exc:
        result = {"status": "failed", "error": str(exc)}
    missing = missing_passage_ids(context)
    result.update(
        label=LABEL, model=MODEL, evaluated_at=now(),
        retrieval_miss=bool(missing), missing_passage_ids=missing,
    )

    with session_lock:
        session = load_session(session_id)
        if session is None:
            return
        for turn in session["turns"]:
            if turn.get("turn_id") == turn_id:
                if turn["psychodrama_adherence"]["status"] == "pending":
                    turn["psychodrama_adherence"] = result
                    session["psychodrama_adherence"] = summarize(session["turns"])
                    save_session(session)
                return


@bp.record_once
def resume_pending_scores(state):
    """Resume saved work if the server stopped after recording a reply."""
    with session_lock:
        for path in sorted(SESSIONS_DIR.glob("*.json")):
            try:
                session = json.loads(path.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                state.app.logger.warning("Could not read session file %s", path.name)
                continue
            for index, turn in enumerate(session.get("turns", [])):
                if (turn.get("psychodrama_adherence") or {}).get("status") == "pending":
                    scoring_worker.submit(
                        score_turn, session["session_id"], turn["turn_id"],
                        scoring_context(session, index),
                    )


def clean_score(value):
    """Convert Qdrant scores to finite JSON-safe numbers."""
    if value is None or isinstance(value, bool):
        return None

    try:
        score = float(value)

        if math.isfinite(score):
            return score

    except (TypeError, ValueError):
        pass

    return None


def clean_page(value):
    """Normalize a PDF page number."""
    if value is None or isinstance(value, bool):
        return None

    try:
        page = int(value)

        if page >= 0:
            return page

    except (TypeError, ValueError):
        pass

    return None


def clean_retrieval_context(raw_context):
    """
    Preserve the actual child passages sent to Qwen.
    """
    if not isinstance(raw_context, list):
        return []

    return [
        item
        for item in raw_context[:10]
        if isinstance(item, str) and item.strip()
    ]


def clean_retrieval_sources(raw_sources):
    """
    Preserve structured retrieval metadata from Qdrant.

    Each source stores:
      - PDF filename
      - Page number
      - Similarity score
      - Parent chunk ID
      - Heading
      - Matched child passage
      - Parent context
    """
    if not isinstance(raw_sources, list):
        return []

    sources = []

    for item in raw_sources[:10]:

        if not isinstance(item, dict):
            continue

        sources.append({
            "passage_id": safe_text(item.get("passage_id")),
            "source": safe_text(
                item.get("source")
            ),

            "page": clean_page(
                item.get("page")
            ),

            "score": clean_score(
                item.get("score")
            ),

            "parent_id": safe_text(
                item.get("parent_id")
            ),

            "heading": safe_text(
                item.get("heading")
            ),

            "matched_text": safe_text(
                item.get("matched_text")
            ),

            "context": safe_text(
                item.get("context")
            ),
        })

    return sources


# ============================================================
# START SESSION
# ============================================================

@bp.route("/start", methods=["POST"])
def start_evaluation_session():

    payload = request.get_json(
        silent=True
    ) or {}

    session_id = valid_session_id(
        payload.get("session_id")
    )

    if not session_id:
        return jsonify({
            "error": "A valid session UUID is required."
        }), 400

    character = safe_text(
        payload.get("character")
    ).strip()

    background = safe_text(
        payload.get("background")
    ).strip()

    diagnosis = safe_text(
        payload.get("diagnosis")
    ).strip()

    therapist_goal = safe_text(
        payload.get("therapist_goal")
    ).strip()
    therapist_directions = safe_text(payload.get("therapist_directions")).strip()

    if not character:
        return jsonify({
            "error": "Character description is required."
        }), 400

    if not background:
        return jsonify({
            "error": "Patient background is required."
        }), 400

    with session_lock:

        existing = load_session(session_id)

        # Do not overwrite an existing session.
        if existing is not None:
            return jsonify({
                "error": "Session already exists."
            }), 409

        data = {
            "session_id": session_id,
            "rag_type": "vector_rag",
            "started_at": now(),
            "finished_at": None,
            "character": character,
            "background": background,
            "diagnosis": diagnosis,
            "therapist_goal": therapist_goal,
            "therapist_directions": therapist_directions,
            "turns": [],
            "chat_models": [],
            "psychodrama_adherence": summarize([]),
        }

        save_session(data)

    print(
        f"[EVAL] Session started: {session_id}",
        flush=True,
    )

    return jsonify({
        "ok": True,
        "session_id": session_id,
    })


# ============================================================
# RECORD CONVERSATION TURN
# ============================================================

@bp.route("/turn", methods=["POST"])
def save_evaluation_turn():

    payload = request.get_json(
        silent=True
    ) or {}

    session_id = valid_session_id(
        payload.get("session_id")
    )

    if not session_id:
        return jsonify({
            "error": "A valid session UUID is required."
        }), 400

    turn_id = valid_session_id(payload.get("turn_id"))
    if not turn_id:
        return jsonify({"error": "A valid turn UUID is required."}), 400

    user = safe_text(
        payload.get("user")
    ).strip()

    assistant = safe_text(
        payload.get("assistant")
    ).strip()

    if not user or not assistant:
        return jsonify({
            "error": (
                "Both user and assistant text are required."
            )
        }), 400

    # --------------------------------------------------------
    # EXTRACT RETRIEVED PASSAGES
    # --------------------------------------------------------

    retrieval_context = clean_retrieval_context(
        payload.get("retrieval_context", [])
    )

    # --------------------------------------------------------
    # EXTRACT COMPLETE QDRANT METADATA
    # --------------------------------------------------------

    retrieval_sources = clean_retrieval_sources(
        payload.get("retrieval_sources", [])
    )

    expected_passage_ids = payload.get("expected_passage_ids", [])
    if not isinstance(expected_passage_ids, list) or any(
        type(item) not in (str, int) or not str(item).strip()
        for item in expected_passage_ids
    ):
        return jsonify({"error": "Expected passage IDs must be a list of IDs."}), 400
    expected_passage_ids = list(dict.fromkeys(str(item).strip() for item in expected_passage_ids))

    # Debug information for the current integration.
    print(
        "[EVAL] Incoming turn:",
        f"Context={len(retrieval_context)}",
        f"Sources={len(retrieval_sources)}",
        flush=True,
    )

    with session_lock:

        data = load_session(session_id)

        if data is None:
            return jsonify({
                "error": "Evaluation session not found."
            }), 404

        for turn in data["turns"]:
            if turn.get("turn_id") == turn_id:
                if (turn["user"], turn["assistant"]) != (user, assistant):
                    return jsonify({"error": "Turn ID already has different text."}), 409
                return jsonify({
                    "ok": True,
                    "session_id": session_id,
                    "turn_id": turn_id,
                    "recorded_turns": len(data["turns"]),
                })

        if data.get("finished_at") is not None:
            return jsonify({
                "error": "This evaluation session is finished."
            }), 409

        data["turns"].append({
            "turn_id": turn_id,
            "user": user,
            "assistant": assistant,
            "chat_model": safe_text(payload.get("chat_model")).strip() or None,
            "therapist_directions": safe_text(
                payload.get("therapist_directions", data.get("therapist_directions"))
            ).strip(),
            "retrieval_context": retrieval_context,
            "retrieval_sources": retrieval_sources,
            "expected_passage_ids": expected_passage_ids,
            "recorded_at": now(),
            "psychodrama_adherence": {"status": "pending"},
        })

        recorded_turns = len(
            data["turns"]
        )
        data["chat_models"] = list(dict.fromkeys(
            turn["chat_model"] for turn in data["turns"] if turn.get("chat_model")
        ))

        context = scoring_context(data, recorded_turns - 1)
        missing = missing_passage_ids(context)
        data["turns"][-1]["psychodrama_adherence"].update(
            retrieval_miss=bool(missing), missing_passage_ids=missing,
        )
        data["psychodrama_adherence"] = summarize(data["turns"])
        save_session(data)
        scoring_worker.submit(
            score_turn, session_id, turn_id, context
        )

    print(
        f"[EVAL] Saved turn {recorded_turns}",
        flush=True,
    )

    return jsonify({
        "ok": True,
        "session_id": session_id,
        "turn_id": turn_id,
        "recorded_turns": recorded_turns,
        "retrieval_context_count": len(
            retrieval_context
        ),
        "retrieval_sources_count": len(
            retrieval_sources
        ),
    })


# ============================================================
# FINISH SESSION
# ============================================================

@bp.route("/finish", methods=["POST"])
def finish_evaluation_session():

    payload = request.get_json(
        silent=True
    ) or {}

    session_id = valid_session_id(
        payload.get("session_id")
    )

    if not session_id:
        return jsonify({
            "error": "A valid session UUID is required."
        }), 400

    with session_lock:

        data = load_session(session_id)

        if data is None:
            return jsonify({
                "error": "Evaluation session not found."
            }), 404

        # Preserve the original finish timestamp if a
        # client retries the request.
        if data.get("finished_at") is None:
            data["finished_at"] = now()
            save_session(data)

        recorded_turns = len(
            data.get("turns", [])
        )

    print(
        f"[EVAL] Session finished: {session_id}",
        f"Turns={recorded_turns}",
        flush=True,
    )

    return jsonify({
        "ok": True,
        "session_id": session_id,
        "finished_at": data["finished_at"],
        "recorded_turns": recorded_turns,
    })
