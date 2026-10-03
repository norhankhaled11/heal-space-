"""
app.py
Backend for the AI Chat frontend, now grounded in the RAG pipeline.
Serves index.html/style.css from ../frontend and exposes a /chat
endpoint that retrieves relevant chunks from the vector DB and asks
the local Qwen model through Ollama to answer using them (see
rag/generate.py). Also generates a spoken reply using Chatterbox
(see tts.py), and transcribes recorded speech to text (see stt.py).

Setup:
    1. Start Ollama and make sure Qwen is installed: ollama pull qwen2.5:7b
    2. pip install -r requirements.txt
    3. python app.py
    4. Open http://localhost:5000 in your browser.
"""

import sys
import tempfile
import os
from pathlib import Path

from dotenv import load_dotenv
from flask import Flask, jsonify, request, send_from_directory

load_dotenv()

RAG_DIR = Path(__file__).parent.parent / "rag"
sys.path.insert(0, str(RAG_DIR))
from generate import answer_question  # noqa: E402

from tts import generate_speech  # noqa: E402
from stt import transcribe_audio  # noqa: E402

FRONTEND_DIR = Path(__file__).parent.parent / "frontend"
app = Flask(__name__, static_folder=str(FRONTEND_DIR), static_url_path="")


@app.route("/")
def index():
    return app.send_static_file("index.html")


@app.route("/audio/<path:filename>")
def serve_audio(filename):
    audio_dir = Path(__file__).parent / "static" / "audio"
    return send_from_directory(str(audio_dir), filename)


@app.route("/transcribe", methods=["POST"])
def transcribe():
    if "audio" not in request.files:
        return jsonify({"error": "No audio file provided."}), 400

    audio_file = request.files["audio"]

    with tempfile.NamedTemporaryFile(suffix=".webm", delete=False) as tmp:
        audio_file.save(tmp.name)
        tmp_path = tmp.name

    try:
        text = transcribe_audio(tmp_path)
    except Exception as e:
        return jsonify({"error": f"Transcription failed: {e}"}), 502
    finally:
        os.remove(tmp_path)

    return jsonify({"text": text})


@app.route("/chat", methods=["POST"])
def chat():
    data = request.get_json(force=True, silent=True) or {}
    user_message = data.get("message", "").strip()
    history = data.get("history", [])
    background = data.get("background")
    diagnosis = data.get("diagnosis")
    role_to_play = (data.get("role_to_play") or "").strip()

    if not user_message:
        return jsonify({"error": "No message provided."}), 400
    if not role_to_play:
        return jsonify({"error": "The person to play is required."}), 400

    try:
        result = answer_question(
            user_message,
            history=history,
            background=background,
            diagnosis=diagnosis,
            role_to_play=role_to_play,
        )
    except RuntimeError as e:
        return jsonify({"error": str(e)}), 500
    except Exception as e:
        return jsonify({"error": f"Failed to generate answer: {e}"}), 502

    audio_url = None
    try:
        audio_filename = generate_speech(result["answer"])
        audio_url = f"/audio/{audio_filename}"
    except Exception as e:
        print(f"TTS generation failed: {e}")

    return jsonify({
        "reply": result["answer"],
        "audio_url": audio_url,
        "sources": [
            {"source": h["source"], "page": h["page"]}
            for h in result["sources"]
        ],
    })


if __name__ == "__main__":
    app.run(debug=True, port=5000, use_reloader=False)