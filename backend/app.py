"""
app.py
Backend for the AI Chat frontend, now grounded in the RAG pipeline.
Serves index.html/style.css from ../frontend and exposes a /chat
endpoint that retrieves relevant chunks from the vector DB and asks
the local Qwen model through Ollama to answer using them (see
rag/generate.py).

Setup:
    1. Start Ollama and make sure Qwen is installed: ollama pull qwen2.5:7b
    2. pip install -r requirements.txt
    3. python app.py
    4. Open http://localhost:5000 in your browser.
"""

import sys
from pathlib import Path

from dotenv import load_dotenv
from flask import Flask, jsonify, request

load_dotenv()

# make rag/ importable so we can reuse its retrieve + generate logic
RAG_DIR = Path(__file__).parent.parent / "rag"
sys.path.insert(0, str(RAG_DIR))
from generate import answer_question  # noqa: E402
from query_enhancer import warm_model  # noqa: E402

FRONTEND_DIR = Path(__file__).parent.parent / "frontend"
app = Flask(__name__, static_folder=str(FRONTEND_DIR), static_url_path="")


@app.route("/")
def index():
    return app.send_static_file("index.html")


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

    return jsonify({
        "reply": result["answer"],
        "sources": [
            {"source": h["source"], "page": h["page"]}
            for h in result["sources"]
        ],
    })

import os as _os  # avoid clashing if 'os' isn't already imported in this file

if _os.environ.get("WERKZEUG_RUN_MAIN") != "true":
    # Flask's debug reloader runs this file twice; this guard ensures
    # the model only gets warmed once, not on every reload.
    print("Warming up local model...")
    try:
        elapsed = warm_model()
        print(f"Model warm in {elapsed:.3f}s")
    except Exception as e:
        print(f"Model warm-up failed (will load on first real request instead): {e}")

if __name__ == "__main__":
    app.run(debug=True, port=5000)
