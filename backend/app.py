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

import json
import queue
import sys
import tempfile
import threading
import os
from collections.abc import Iterator
from pathlib import Path

from dotenv import load_dotenv
from flask import Flask, Response, jsonify, request, send_from_directory, stream_with_context

load_dotenv()

RAG_DIR = Path(__file__).parent.parent / "rag"
sys.path.insert(0, str(RAG_DIR))
from generate import (
    STREAM_QUEUE_POLL_SECONDS,
    TTS_QUEUE_SIZE,
    answer_question,
    clean_dialogue,
    stream_answer,
)  # noqa: E402

from tts import generate_speech  # noqa: E402
from stt import transcribe_audio  # noqa: E402

FRONTEND_DIR = Path(__file__).parent.parent / "frontend"
app = Flask(__name__, static_folder=str(FRONTEND_DIR), static_url_path="")

# Streaming configuration
_TTS_SENTINEL = object()
_TTS_LOCK = threading.Lock()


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


@app.route("/chat/stream", methods=["POST"])
def chat_stream():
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

    def events() -> Iterator[str]:
        """Stream model and audio events while worker threads run."""
        output_queue = queue.Queue()
        tts_queue = queue.Queue(maxsize=TTS_QUEUE_SIZE)
        cancel_event = threading.Event()
        llm_finished = threading.Event()
        tts_finished = threading.Event()
        response_holder = {"response": None}
        result = {"answer": "", "model_used": None, "sources": []}

        def queue_tts_sentinel() -> None:
            """Tell the TTS worker that no more clauses will arrive."""
            while not cancel_event.is_set():
                try:
                    tts_queue.put(_TTS_SENTINEL, timeout=STREAM_QUEUE_POLL_SECONDS)
                    return
                except queue.Full:
                    continue

        def generate_reply() -> None:
            """Stream Ollama events and enqueue completed clauses for speech."""
            try:
                for event in stream_answer(
                    user_message,
                    history=history,
                    background=background,
                    diagnosis=diagnosis,
                    role_to_play=role_to_play,
                    cancel_event=cancel_event,
                    response_holder=response_holder,
                ):
                    if cancel_event.is_set():
                        break
                    if event["type"] == "meta":
                        result["sources"] = event["sources"]
                        result["model_used"] = event["model_used"]
                        output_queue.put(event)
                    elif event["type"] == "token":
                        output_queue.put(event)
                    elif event["type"] == "chunk":
                        while not cancel_event.is_set():
                            try:
                                tts_queue.put(event["text"], timeout=STREAM_QUEUE_POLL_SECONDS)
                                break
                            except queue.Full:
                                continue
                    elif event["type"] == "done":
                        result["answer"] = event["answer"]
                        result["model_used"] = event["model_used"]
                    else:
                        output_queue.put(event)
            except Exception as exc:
                app.logger.exception("Chat generation worker failed")
                output_queue.put({"type": "error", "error": f"Generation failed: {exc}"})
            finally:
                llm_finished.set()
                queue_tts_sentinel()

        def synthesize_clauses() -> None:
            """Synthesize queued clauses in order and publish their audio URLs."""
            try:
                while not cancel_event.is_set():
                    try:
                        text = tts_queue.get(timeout=STREAM_QUEUE_POLL_SECONDS)
                    except queue.Empty:
                        continue
                    if text is _TTS_SENTINEL:
                        break

                    speech_text = clean_dialogue(text)
                    if not speech_text:
                        continue
                    output_queue.put({"type": "tts_start"})
                    try:
                        with _TTS_LOCK:
                            filename = generate_speech(speech_text)
                        if not cancel_event.is_set():
                            output_queue.put({
                                "type": "audio",
                                "url": f"/audio/{filename}",
                            })
                    except Exception as exc:
                        app.logger.exception("Clause TTS generation failed")
                        output_queue.put({"type": "error", "error": f"TTS failed: {exc}"})
            finally:
                tts_finished.set()

        llm_thread = threading.Thread(target=generate_reply, daemon=True)
        tts_thread = threading.Thread(target=synthesize_clauses, daemon=True)
        llm_thread.start()
        tts_thread.start()
        completed = False

        try:
            while True:
                try:
                    event = output_queue.get(timeout=STREAM_QUEUE_POLL_SECONDS)
                except queue.Empty:
                    if llm_finished.is_set() and tts_finished.is_set():
                        break
                    continue
                yield f"data: {json.dumps(event, ensure_ascii=False)}\n\n"

            yield f"data: {json.dumps({
                'type': 'done',
                'answer': result['answer'],
                'sources': result['sources'],
                'model_used': result['model_used'],
            }, ensure_ascii=False)}\n\n"
            completed = True
        finally:
            if not completed:
                cancel_event.set()
                response = response_holder.get("response")
                if response is not None:
                    response.close()
                while True:
                    try:
                        tts_queue.get_nowait()
                    except queue.Empty:
                        break

    return Response(
        stream_with_context(events()),
        mimetype="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


if __name__ == "__main__":
    app.run(debug=True, port=5000, use_reloader=False)