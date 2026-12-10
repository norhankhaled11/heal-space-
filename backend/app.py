
"""
app.py
Backend for the AI Chat frontend, grounded in the RAG pipeline.

Features:
- Serves the frontend from ../frontend
- Retrieves relevant passages from the vector database
- Streams responses from Groq, OpenRouter, or Ollama
- Generates audio using Chatterbox (tts.py)
- Transcribes recorded speech using Whisper (stt.py)
- Records evaluation sessions
- Preserves Qdrant retrieval metadata for evaluation

Setup:
    1. Configure the chat provider in the root .env file.

    2. Install dependencies:
       pip install -r requirements.txt

    3. Run:
       python backend/app.py

    4. Open:
       http://localhost:5000
"""

import csv
import json
import os
import sys
import tempfile
import threading
import time
from datetime import datetime
from pathlib import Path

from dotenv import load_dotenv
from flask import (
    Flask,
    Response,
    jsonify,
    request,
    send_from_directory,
    stream_with_context,
)

from evaluation_routes import bp as evaluation_bp


# ============================================================
# PROJECT CONFIGURATION
# ============================================================

BASE_DIR = Path(__file__).resolve().parent.parent
BACKEND_DIR = Path(__file__).resolve().parent
FRONTEND_DIR = BASE_DIR / "frontend"
RAG_DIR = BASE_DIR / "rag"

load_dotenv(BASE_DIR / ".env")

# Allow importing generate.py from the rag directory.
sys.path.insert(0, str(RAG_DIR))

from generate import (  # noqa: E402
    CHAT_PROVIDER,
    answer_question,
    clean_dialogue,
    normalize_voice_tags,
    strip_voice_tags,
    warm_model,
)

from tts import generate_speech  # noqa: E402
from stt import transcribe_audio  # noqa: E402

# ===== SESSION TRANSCRIPTS =====
# Every exchange is saved so warmth can be scored AFTER the session with
# eval/score_sessions.py. No scoring happens during the chat: the warmth
# models are never loaded by the app, so replies get no extra latency or RAM
# use. When the app is stopped (Ctrl+C), the scorer starts automatically
# (see _start_warmth_scoring at the bottom of this file).
TRANSCRIPT_LOG = Path(__file__).parent.parent / "session_transcripts.csv"
TRANSCRIPT_FIELDS = [
    "timestamp",
    "session_id",
    "model",
    "role_to_play",
    "patient_message",
    "reply",
]
_transcript_lock = threading.Lock()

# The frontend doesn't send a session id yet, so the backend tracks one: an
# empty history means a new session started. This is enough for one local user.
_current_session_id = None


def _resolve_session_id(data: dict, history: list) -> str:
    global _current_session_id
    if data.get("session_id"):
        return str(data["session_id"])
    if not history or _current_session_id is None:
        _current_session_id = datetime.now().strftime("%Y%m%d-%H%M%S")
    return _current_session_id


def _log_turn(session_id, role_to_play, patient_message, reply):
    """Append one exchange to session_transcripts.csv. Never raises."""
    try:
        row = {
            "timestamp": datetime.now().isoformat(timespec="seconds"),
            "session_id": session_id,
            "model": os.environ.get("OLLAMA_MODEL", "qwen2.5:7b"),
            "role_to_play": role_to_play,
            "patient_message": patient_message,
            "reply": reply,
        }
        with _transcript_lock:
            is_new = not TRANSCRIPT_LOG.exists()
            # utf-8-sig (with BOM) only when creating the file, so Excel opens
            # it correctly; appending with utf-8 avoids a BOM on every row.
            encoding = "utf-8-sig" if is_new else "utf-8"
            with open(TRANSCRIPT_LOG, "a", newline="", encoding=encoding) as f:
                writer = csv.DictWriter(f, fieldnames=TRANSCRIPT_FIELDS)
                if is_new:
                    writer.writeheader()
                writer.writerow(row)
    except Exception as e:
        print(f"Writing session_transcripts.csv failed: {e}")


# ===== RUBRIC EVALUATION (scored when the app is stopped) =====
# Each finished exchange is also appended to session_eval_log.jsonl with the
# context an LLM judge needs: the character, background, earlier turns and the
# passages RAG retrieved. It is written after the reply has been sent, so the
# patient never waits for it. Scoring (eval/rubric_eval.py) only starts when
# the app is stopped with Ctrl+C. Set RUBRIC_EVAL=off to turn it off.
EVAL_LOG = Path(__file__).parent.parent / "session_eval_log.jsonl"
RUBRIC_EVAL = os.environ.get("RUBRIC_EVAL", "on").strip().lower()
RUBRIC_SCORER = Path(__file__).parent.parent / "eval" / "rubric_eval.py"
RUBRIC_EVAL_LOG = Path(__file__).parent.parent / "rubric_eval_log.txt"

_eval_lock = threading.Lock()


def _log_eval_turn(session_id, turn, role_to_play, background, diagnosis,
                   directions, history, patient_message, reply, sources):
    """Append one exchange with its full context to session_eval_log.jsonl."""
    try:
        record = {
            "timestamp": datetime.now().isoformat(timespec="seconds"),
            "session_id": session_id,
            "turn": turn,
            "model": os.environ.get("OLLAMA_MODEL", "qwen2.5:7b"),
            "role_to_play": role_to_play,
            "background": background or "",
            "diagnosis": diagnosis or "",
            "therapist_directions": directions or "",
            "history": history,
            "patient_message": patient_message,
            "reply": reply,
            "retrieved": [
                {
                    "source": hit.get("source"),
                    "page": hit.get("page"),
                    "matched_text": hit.get("matched_text", ""),
                }
                for hit in sources
            ],
        }
        with _eval_lock:
            with open(EVAL_LOG, "a", encoding="utf-8") as f:
                f.write(json.dumps(record, ensure_ascii=False) + "\n")
    except Exception as e:
        print(f"Writing session_eval_log.jsonl failed: {e}")


# ===== LATENCY LOGGING: average /chat response time per session =====
# Restored from Veronia's logger (commit 15b85f2), same output format.
# A "session" here is one run of app.py: one line per run, updated after
# every reply. Her original before/after_request hooks can't be used with
# streaming (after_request fires before any text is generated), so the timer
# now runs from the moment /chat receives the message until the full reply
# AND its TTS audio are ready, which is exactly how long the patient waits
# before text and voice appear together. Warmth is not scored here, so it is
# never included in this number.

LATENCY_FILE = Path(__file__).parent.parent / "latency_results.txt"
# Ali's warm_model() now preloads Ollama at startup, but the first reply still
# includes first-use warm-up (embeddings, TTS). Kept True so results stay
# comparable with earlier runs in latency_results.txt.
SKIP_FIRST_REPLY = True

SESSION_START = datetime.now()
latencies = []
_reply_count = 0
_latency_lock = threading.Lock()


def _record_latency(start_time: float) -> None:
    """Record one completed reply's latency and rewrite this run's line."""
    global _reply_count
    try:
        with _latency_lock:
            _reply_count += 1
            if SKIP_FIRST_REPLY and _reply_count == 1:
                return
            latencies.append(time.perf_counter() - start_time)
            _save_latency_results()
    except Exception as e:
        print(f"Writing latency_results.txt failed: {e}")


def _save_latency_results():
    model = os.getenv("OLLAMA_MODEL", "qwen2.5:7b")
    avg = sum(latencies) / len(latencies)

    line = (
        f"{SESSION_START:%Y-%m-%d %H:%M} | model: {model} | "
        f"avg latency: {avg:.2f}s | replies counted: {len(latencies)}\n"
    )

    # keep earlier sessions' lines, replace only this session's line
    lines = []

    if LATENCY_FILE.exists():
        with open(LATENCY_FILE, "r", encoding="utf-8") as f:
            lines = [
                l for l in f
                if not l.startswith(f"{SESSION_START:%Y-%m-%d %H:%M} |")
            ]

    lines.append(line)

    with open(LATENCY_FILE, "w", encoding="utf-8") as f:
        f.writelines(lines)


FRONTEND_DIR = Path(__file__).parent.parent / "frontend"
app = Flask(__name__, static_folder=str(FRONTEND_DIR), static_url_path="")

# ============================================================
# FLASK APPLICATION
# ============================================================

app = Flask(
    __name__,
    static_folder=str(FRONTEND_DIR),
    static_url_path="",
)

app.register_blueprint(evaluation_bp)


# ============================================================
# FRONTEND ROUTE
# ============================================================

@app.route("/")
def index():
    return app.send_static_file("index.html")


# ============================================================
# AUDIO ROUTE
# ============================================================

@app.route("/audio/<path:filename>")
def serve_audio(filename):
    audio_dir = BACKEND_DIR / "static" / "audio"

    return send_from_directory(
        str(audio_dir),
        filename,
    )


# ============================================================
# SPEECH TO TEXT — WHISPER
# ============================================================

@app.route("/transcribe", methods=["POST"])
def transcribe():

    if "audio" not in request.files:
        return jsonify({
            "error": "No audio file provided."
        }), 400

    audio_file = request.files["audio"]

    with tempfile.NamedTemporaryFile(
        suffix=".webm",
        delete=False,
    ) as tmp:

        audio_file.save(tmp.name)
        tmp_path = tmp.name

    try:
        text = transcribe_audio(tmp_path)

    except Exception as e:
        return jsonify({
            "error": f"Transcription failed: {e}"
        }), 502

    finally:
        os.remove(tmp_path)

    return jsonify({
        "text": text
    })


# ============================================================
# RAG METADATA EXTRACTION
# ============================================================

def extract_retrieval_metadata(result):
    """
    Extract the actual child chunks retrieved by Vector RAG
    and their source metadata.

    retrieval_context:
        List of matched child texts supplied to Qwen.

    retrieval_sources:
        Detailed Qdrant information for each retrieved hit,
        including PDF filename, page, score, and parent text.

    This does not change retrieval or generation behavior.
    """

    hits = result.get("sources") or []

    retrieval_context = []
    retrieval_sources = []

    for hit in hits:

        if not isinstance(hit, dict):
            continue

        matched_text = hit.get("matched_text") or ""

        # Actual passage used in the RAG context.
        if matched_text:
            retrieval_context.append(matched_text)

        # Convert similarity score safely.
        raw_score = hit.get("score")

        if raw_score is None:
            score = None
        else:
            try:
                score = float(raw_score)
            except (ValueError, TypeError):
                score = None

        retrieval_sources.append({
            "passage_id": hit.get("passage_id"),
            "source": hit.get("source"),
            "page": hit.get("page"),
            "score": score,
            "parent_id": hit.get("parent_id"),
            "heading": hit.get("heading"),
            "matched_text": matched_text,
            "context": hit.get("context") or "",
        })

    return retrieval_context, retrieval_sources


# ============================================================
# CHAT — QWEN + VECTOR RAG
# ============================================================

@app.route("/chat", methods=["POST"])
def chat():
    start_time = time.perf_counter()  # latency timer (see LATENCY LOGGING)
    data = request.get_json(force=True, silent=True) or {}
    user_message = data.get("message", "").strip()
    history = data.get("history", [])

    background = data.get("background")
    diagnosis = data.get("diagnosis")
    role_to_play = (data.get("role_to_play") or "").strip()
    directions = (data.get("therapist_directions") or "").strip()

    if not user_message:
        return jsonify({
            "error": "No message provided."
        }), 400

    if not role_to_play:
        return jsonify({
            "error": "The person to play is required."
        }), 400

    # --------------------------------------------------------
    # VECTOR RAG GENERATION
    # --------------------------------------------------------

    session_id = _resolve_session_id(data, history)
    turn = sum(1 for m in history if m.get("role") == "user") + 1

    try:
        result = answer_question(
            user_message,
            history=history,
            background=background,
            diagnosis=diagnosis,
            role_to_play=role_to_play,
        )

        # IMPORTANT:
        # Extract metadata before starting the stream.
        # Both variables will be available inside
        # stream_response().
        retrieval_context, retrieval_sources = (
            extract_retrieval_metadata(result)
        )

        print(
            "[RAG] Retrieved passages:",
            len(retrieval_context),
        )

        print(
            "[RAG] Retrieved sources:",
            len(retrieval_sources),
        )

    except RuntimeError as e:
        return jsonify({
            "error": str(e)
        }), 500

    except Exception as e:
        return jsonify({
            "error": f"Failed to generate answer: {e}"
        }), 502

    # --------------------------------------------------------
    # STREAM MODEL RESPONSE
    # --------------------------------------------------------

    def stream_response():

        answer_parts = []
        pending_display = ""

        try:

            for chunk in result["answer"]:

                answer_parts.append(chunk)
                pending_display += chunk

                # Voice tags may span any number of model chunks.
                opening = pending_display.rfind("[")
                if opening > pending_display.rfind("]"):
                    display_text = strip_voice_tags(pending_display[:opening])
                    pending_display = pending_display[opening:]
                else:
                    display_text = strip_voice_tags(pending_display)
                    pending_display = ""
                if not display_text:
                    continue

                yield json.dumps(
                    {
                        "type": "chunk",
                        "text": display_text,
                    },
                    ensure_ascii=False,
                ) + "\n"

        except Exception as e:

            yield json.dumps(
                {
                    "type": "error",
                    "error": (
                        f"Failed to generate answer: {e}"
                    ),
                },
                ensure_ascii=False,
            ) + "\n"

            return

        # ----------------------------------------------------
        # CLEAN FINAL RESPONSE
        # ----------------------------------------------------

        speech_text = normalize_voice_tags(clean_dialogue("".join(answer_parts)))
        display_text = clean_dialogue(strip_voice_tags(speech_text))

        # ----------------------------------------------------
        # GENERATE AUDIO USING CHATTERBOX
        # ----------------------------------------------------
        answer = clean_dialogue("".join(answer_parts))
        _log_turn(session_id, role_to_play, user_message, answer)

        audio_url = None

        try:
            audio_filename = generate_speech(speech_text)

            audio_url = (
                f"/audio/{audio_filename}"
            )

        except Exception as e:
            print(
                f"TTS generation failed: {e}"
            )

        # ----------------------------------------------------
        # FINAL EVENT: AUDIO + RETRIEVAL DATA
        # ----------------------------------------------------

        # Text and audio are both ready: this is the moment the patient sees
        # the reply and hears the voice, so the latency timer stops here.
        _record_latency(start_time)

        yield json.dumps(
            {
                "type": "done",
                "text": display_text,
                "audio_url": audio_url,
                "chat_model": result.get("model_used"),

                # Retrieved passages used to generate the reply.
                "retrieval_context": retrieval_context,

                # PDF metadata for each retrieved passage.
                "retrieval_sources": retrieval_sources,
            },
            ensure_ascii=False,
        ) + "\n"

    # --------------------------------------------------------
    # RETURN STREAM
    # --------------------------------------------------------
        # The reply is already on screen; save its context for the rubric judge.
        _log_eval_turn(session_id, turn, role_to_play, background, diagnosis,
                       directions, history, user_message, answer,
                       result["sources"])

    response = Response(
        stream_with_context(
            stream_response()
        ),
        mimetype="application/x-ndjson",
    )

    response.headers[
        "Cache-Control"
    ] = "no-cache"

    response.headers[
        "X-Accel-Buffering"
    ] = "no"

    return response


# ============================================================
# START FLASK SERVER
# ============================================================

if __name__ == "__main__":

    if CHAT_PROVIDER == "ollama":
        try:
            elapsed = warm_model()
            print(f"Warmed up Ollama model in {elapsed:.1f}s")
        except Exception as e:
            print(f"Model warm-up failed: {e}")

    app.run(
        debug=True,
        port=5000,
        use_reloader=False,
    )
# ===== RUBRIC SCORING ON SHUTDOWN =====
def _start_rubric_scoring():
    """When the app is stopped (Ctrl+C), score every reply not scored yet in
    a separate process, so Chatterbox and Whisper are already unloaded."""
    if RUBRIC_EVAL == "off" or not EVAL_LOG.exists():
        return
    try:
        import subprocess

        log = open(RUBRIC_EVAL_LOG, "a", encoding="utf-8")
        subprocess.Popen(
            [sys.executable, "-u", str(RUBRIC_SCORER)],  # -u: log progress live
            env=dict(os.environ, PYTHONIOENCODING="utf-8"),
            stdout=log,
            stderr=subprocess.STDOUT,
        )
        print("Rubric evaluation of any unscored replies is running "
              "(rubric_results.csv / rubric_summary.txt).")
    except Exception as e:
        print(f"Could not start rubric scoring: {e}")


# ===== AUTOMATIC WARMTH SCORING ON SHUTDOWN =====
# Set AUTO_SCORE_WARMTH=0 (in .env or the terminal) to turn this off.
AUTO_SCORE_WARMTH = os.environ.get("AUTO_SCORE_WARMTH", "1").strip() == "1"
WARMTH_SCORER = Path(__file__).parent.parent / "eval" / "score_sessions.py"
# The scorer's own output (progress, model-loading messages, errors) goes here
# instead of the terminal. Overwritten on every run; check it if results
# don't appear.
WARMTH_SCORING_LOG = Path(__file__).parent.parent / "warmth_scoring_log.txt"


def _start_warmth_scoring():
    """
    Start eval/score_sessions.py as a separate process when the app stops.
    It runs on its own after this process exits, so the memory used by
    Chatterbox and Whisper is freed before the warmth models load (scoring
    inside the running app could run this laptop out of memory). It only
    scores sessions that aren't scored yet, and writes warmth_results.csv
    and warmth_summary.txt in the repo root.
    """
    if not AUTO_SCORE_WARMTH or not TRANSCRIPT_LOG.exists():
        return
    try:
        import subprocess

        env = dict(os.environ, HF_HUB_OFFLINE="1")  # models load from local cache only
        log = open(WARMTH_SCORING_LOG, "w", encoding="utf-8")
        subprocess.Popen(
            [sys.executable, str(WARMTH_SCORER)],
            env=env,
            stdout=log,
            stderr=subprocess.STDOUT,
        )
        print("\nWarmth evaluation saved to warmth_results.csv / warmth_summary.txt (ready in ~30 s).")
    except Exception as e:
        print(f"Could not start warmth scoring: {e}")


if __name__ == "__main__":
    try:
        elapsed = warm_model()
        print(f"Warmed up Ollama model in {elapsed:.1f}s")
    except Exception as e:
        print(f"Model warm-up failed: {e}")

    try:
        app.run(debug=True, port=5000, use_reloader=False)
    finally:
        # Runs when the app is stopped with Ctrl+C.
        _start_rubric_scoring()
        _start_warmth_scoring()
