"""
app.py
Backend for the AI Chat frontend, now grounded in the RAG pipeline.
Serves index.html/style.css from ../frontend and exposes a /chat
endpoint that retrieves relevant chunks from the vector DB and asks a
locally hosted Gemma model through Ollama (see rag/generate.py).
Also generates a spoken reply using Chatterbox Turbo (see tts.py).

Setup:
    1. Start Ollama and make sure Gemma is available: ollama pull gemma3:4b
    2. pip install -r requirements.txt
    3. python app.py
    4. Open http://localhost:5000 in your browser.
"""

import sys
from importlib import import_module
from pathlib import Path

from dotenv import load_dotenv
from flask import Flask, jsonify, request, send_from_directory

load_dotenv()

# make rag/ importable so we can reuse its retrieve + generate logic
RAG_DIR = Path(__file__).parent.parent / "rag"
sys.path.insert(0, str(RAG_DIR))
from generate import answer_question  # noqa: E402

from tts import generate_speech  # noqa: E402

FRONTEND_DIR = Path(__file__).parent.parent / "frontend"
app = Flask(__name__, static_folder=str(FRONTEND_DIR), static_url_path="")


@app.route("/")
def index():
    return app.send_static_file("index.html")


@app.route("/audio/<path:filename>")
def serve_audio(filename):
    audio_dir = Path(__file__).parent / "static" / "audio"
    return send_from_directory(str(audio_dir), filename)


@app.route("/chat", methods=["POST"])
def chat():
    data = request.get_json(force=True, silent=True) or {}
    user_message = data.get("message", "").strip()
    history = data.get("history", [])
    if not user_message:
        return jsonify({"error": "No message provided."}), 400

    try:
        result = answer_question(user_message, history=history)
    except RuntimeError as e:
        return jsonify({"error": str(e)}), 500
    except Exception as e:
        return jsonify({"error": f"Failed to generate answer: {e}"}), 502

    audio_url = None
    try:
        audio_filename = generate_speech(result["answer"])
        audio_url = f"/audio/{audio_filename}"
    except Exception as e:
        # If TTS fails, still return the text reply rather than failing the whole request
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
    app.run(debug=True, port=5000)