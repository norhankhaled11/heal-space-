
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

import json
import os
import sys
import tempfile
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

    # --------------------------------------------------------
    # READ REQUEST
    # --------------------------------------------------------

    data = request.get_json(
        force=True,
        silent=True,
    ) or {}

    user_message = (
        data.get("message") or ""
    ).strip()

    history = data.get("history", [])

    background = data.get("background")
    diagnosis = data.get("diagnosis")

    role_to_play = (
        data.get("role_to_play") or ""
    ).strip()

    # --------------------------------------------------------
    # VALIDATION
    # --------------------------------------------------------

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
