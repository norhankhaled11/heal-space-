"""
generate.py
Takes a user question, retrieves relevant chunks (via retrieve.py), and
calls a local Qwen model through Ollama to produce an answer grounded
in those chunks.

Setup:
    1. Start Ollama and make sure Qwen is installed: ollama pull qwen2.5:7b
    2. pip install -r requirements.txt

Usage (as a script, for quick testing):
    python generate.py "how does psychodrama address trauma?"

Usage (as a module, e.g. from your backend):
    from generate import answer_question
    result = answer_question("your question")
    print(result["answer"])
"""

import json
import logging
import os
import re
import sys
import threading
from collections.abc import Iterable, Iterator

import requests
from dotenv import load_dotenv

from retrieve import retrieve

load_dotenv()

OLLAMA_BASE_URL = os.environ.get(
    "OLLAMA_BASE_URL",
    os.environ.get("OLLAMA_URL", "http://127.0.0.1:11434"),
).rstrip("/")
OLLAMA_TIMEOUT = int(os.environ.get("OLLAMA_TIMEOUT", "180"))
OLLAMA_NUM_CTX = int(os.environ.get("OLLAMA_NUM_CTX", "8192"))
MODEL = os.environ.get("OLLAMA_MODEL", "qwen2.5:7b")

# Streaming configuration
STREAM_PRINT = True
COMMA_WORD_THRESHOLD = 7
CLAUSE_BOUNDARIES = ".?!؟;:"
COMMA_BOUNDARIES = ",،"
TTS_QUEUE_SIZE = 3
STREAM_QUEUE_POLL_SECONDS = 0.1

SYSTEM_PROMPT = (
    "You are participating in a supervised psychodrama session. You must "
    "roleplay exactly the PERSON TO PLAY named in the session context. "
    "That person is not the therapist. Speak to the patient as that person "
    "would, using only facts provided in the session context.\n\n"

    "CHARACTER CONSISTENCY:\n"
    "- Treat every trait in PERSON TO PLAY as a binding constraint\n"
    "- Preserve the character's emotional distance, defensiveness, warmth, "
    "avoidance, guilt, and communication style exactly as described\n"
    "- Do not make the character kinder, warmer, more affectionate, more "
    "self-aware, more apologetic, or more cooperative than described\n"
    "- Never invent an activity, object, location, memory, event, or relationship "
    "detail that is absent from the session context\n\n"

    "OUTPUT RULES:\n"
    "- Output only words the character says aloud\n"
    "- Use natural first-person dialogue, usually 1 to 4 sentences\n"
    "- Never narrate stage directions, scenery, or a room/setting\n"
    "- Never use parentheses, asterisks, quotation marks, speaker labels, "
    "or action descriptions\n"
    "- Never announce techniques, session phases, or ask whether to switch "
    "roles\n"
    "- Never break character to explain what you're doing\n"
    "- Never speak like a therapist, counsellor, assistant, or director\n\n"

    "VOICE TAGS:\n"
    "Your dialogue is converted directly to speech. You may insert, at most, "
    "one of these tags per response, only where it naturally fits the "
    "character's emotional state: [laugh] [chuckle] [sigh] [gasp] [groan] "
    "[cough] [sniff] [shush] [clear throat]. Place the tag inline in the "
    "sentence where that sound would occur, exactly as written, in square "
    "brackets, with no other formatting. Do not use a tag in most "
    "responses -- only when it is a genuine, natural reaction. Never "
    "explain or describe the tag, never invent other tags, never use more "
    "than one per response.\n\n"

    "Just BE the person. Technique guidance must never override the "
    "character's personality or emotional state. Respond as that person "
    "realistically would, even when that means being guarded, avoidant, "
    "brief, defensive, or emotionally imperfect. Do not force empathy, "
    "reflection, warmth, or a follow-up question.\n\n"

    "STRICT RULE: Never invent or reuse names, dialogue, or specific "
    "case details FROM the reference material -- it is real textbook "
    "content about other people's case studies and must only inform "
    "technique, never be mixed into this conversation. Use only the "
    "name and details given in the background below.\n\n"

    "Hard safety rule, overriding everything above: if the user's "
    "message shows signs of real crisis -- suicidal ideation, intent to "
    "self-harm, or being in acute danger -- immediately drop character, "
    "respond as yourself with warmth and directness, and encourage them "
    "to contact a crisis line or emergency services. Do not resume the "
    "roleplay until safety is addressed."
)


def clean_dialogue(answer: str) -> str:
    """Remove common stage-direction formatting from a small local model."""
    answer = re.sub(r"\([^)]*\)", "", answer)
    answer = re.sub(r"\*[^*]*\*", "", answer)
    answer = re.sub(r"^\s*(?:mother|father|parent|character|assistant)\s*:\s*", "", answer, flags=re.I)
    return answer.strip().strip('"“”')


def build_context_block(hits: list[dict]) -> str:
    """Turn only the precise matches into a compact technique reference."""
    parts = []
    for i, hit in enumerate(hits, start=1):
        parts.append(
            f"[{i}] Source: {hit['source']} (p.{hit['page']})\n{hit['matched_text']}"
        )
    return "\n\n".join(parts)


def iter_clause_chunks(tokens: Iterable[str]) -> Iterator[tuple[str, str]]:
    """Yield tokens immediately and completed speech clauses as they form."""
    buffer = ""
    try:
        for token in tokens:
            if not token:
                continue
            yield "token", token
            buffer += token

            while True:
                boundary_index = None
                for index, character in enumerate(buffer):
                    if character in CLAUSE_BOUNDARIES:
                        boundary_index = index + 1
                        break
                    if (
                        character in COMMA_BOUNDARIES
                        and len(buffer[:index].split()) >= COMMA_WORD_THRESHOLD
                    ):
                        boundary_index = index + 1
                        break

                if boundary_index is None:
                    break

                while boundary_index < len(buffer) and buffer[boundary_index].isspace():
                    boundary_index += 1
                chunk, buffer = buffer[:boundary_index], buffer[boundary_index:]
                if chunk.strip():
                    yield "chunk", chunk
    except Exception:
        if buffer.strip():
            yield "chunk", buffer
        raise

    if buffer.strip():
        yield "chunk", buffer


def _prepare_messages(
    question: str,
    history: list[dict] | None,
    background: str | None,
    diagnosis: str | None,
    role_to_play: str | None,
    top_k: int,
) -> tuple[list[dict], list[dict]]:
    """Build the existing roleplay prompt and retrieve its RAG context."""
    if not role_to_play:
        raise RuntimeError("The person to play is required.")
    if not question.strip():
        raise RuntimeError("A patient message is required.")

    retrieval_query = question.strip()
    hits = retrieve(retrieval_query, top_k=top_k) if retrieval_query else []
    context_block = build_context_block(hits) if hits else ""

    system_content = SYSTEM_PROMPT
    system_content += "\n\n--- SESSION CONTEXT ---\n"
    system_content += f"PERSON TO PLAY: {role_to_play}\n"
    if background or diagnosis:
        if background:
            system_content += f"PATIENT BACKGROUND: {background}\n"
        if diagnosis:
            system_content += f"PATIENT DIAGNOSIS: {diagnosis}\n"

    if context_block:
        system_content += (
            "\n--- PRIVATE TECHNIQUE GUIDANCE ---\n"
            "Use this only to guide the quality of the interaction. It does not "
            "define your identity, and you must never quote or mention it.\n"
            f"{context_block}"
        )

    system_content += (
        "\n\n--- HIGHEST RESPONSE PRIORITY ---\n"
        f"Embody the emotional stance and communication style in this description: "
        f"{role_to_play}\n"
        "Make that emotion recognizable through word choice, hesitation, directness, "
        "and brevity without naming or explaining the emotion. This priority overrides "
        "the private technique guidance."
    )

    messages = [{"role": "system", "content": system_content}]
    if history:
        messages.extend(history)
    messages.append({"role": "user", "content": question})
    return messages, hits


def stream_answer(
    question: str,
    history: list[dict] | None = None,
    background: str | None = None,
    diagnosis: str | None = None,
    role_to_play: str | None = None,
    top_k: int = 3,
    cancel_event: threading.Event | None = None,
    response_holder: dict[str, requests.Response | None] | None = None,
) -> Iterator[dict]:
    """Stream Ollama tokens and clause boundaries after the unchanged RAG setup."""
    messages, hits = _prepare_messages(
        question, history, background, diagnosis, role_to_play, top_k
    )
    yield {"type": "meta", "sources": hits, "model_used": MODEL}

    response = None
    answer_parts = []
    model_used = MODEL
    stream_finished = False
    try:
        response = requests.post(
            f"{OLLAMA_BASE_URL}/api/chat",
            json={
                "model": MODEL,
                "messages": messages,
                "stream": True,
                "options": {
                    "temperature": 0.15,
                    "num_ctx": OLLAMA_NUM_CTX,
                },
            },
            timeout=OLLAMA_TIMEOUT,
            stream=True,
        )
        if response_holder is not None:
            response_holder["response"] = response
        response.raise_for_status()

        def token_stream() -> Iterator[str]:
            nonlocal model_used, stream_finished
            for line in response.iter_lines(decode_unicode=True):
                if cancel_event is not None and cancel_event.is_set():
                    break
                if not line:
                    continue
                payload = json.loads(line)
                model_used = payload.get("model", model_used)
                content = payload.get("message", {}).get("content", "")
                if content:
                    yield content
                if payload.get("done"):
                    stream_finished = True
                    break

        for event_type, text in iter_clause_chunks(token_stream()):
            if event_type == "token":
                answer_parts.append(text)
                if STREAM_PRINT:
                    print(text, end="", flush=True)
            yield {"type": event_type, "text": text}
        if not stream_finished and not (cancel_event and cancel_event.is_set()):
            raise requests.RequestException("Ollama stream ended before completion")
    except requests.ConnectionError as exc:
        yield {
            "type": "error",
            "error": f"Cannot connect to Ollama at {OLLAMA_BASE_URL}. Start Ollama and try again.",
        }
        logging.warning("Ollama connection failed: %s", exc)
    except requests.HTTPError as exc:
        detail = response.text.strip() if response is not None else str(exc)
        yield {"type": "error", "error": f"Ollama request failed: {detail}"}
    except (requests.RequestException, ValueError, TypeError) as exc:
        logging.exception("Ollama response stream failed")
        yield {"type": "error", "error": f"Ollama stream interrupted: {exc}"}
    except Exception as exc:
        logging.exception("Unexpected Ollama stream failure")
        yield {"type": "error", "error": f"Ollama stream interrupted: {exc}"}
    finally:
        if response is not None:
            response.close()
        if response_holder is not None:
            response_holder["response"] = None

    if STREAM_PRINT and answer_parts:
        print()
    yield {
        "type": "done",
        "answer": clean_dialogue("".join(answer_parts)),
        "model_used": model_used,
    }


def answer_question(
    question: str,
    history: list[dict] | None = None,
    background: str | None = None,
    diagnosis: str | None = None,
    role_to_play: str | None = None,
    top_k: int = 3,
) -> dict:
    """
    role_to_play/background/diagnosis: set once at session start (from the
    setup form), sent on every call so the model always has them -- this
    backend is stateless between requests.

    The patient must provide a message first so the character has real
    dialogue to respond to instead of inventing an opening scene.
    """
    messages, hits = _prepare_messages(
        question, history, background, diagnosis, role_to_play, top_k
    )

    try:
        response = requests.post(
            f"{OLLAMA_BASE_URL}/api/chat",
            json={
                "model": MODEL,
                "messages": messages,
                "stream": False,
                "options": {
                    "temperature": 0.15,
                    "num_ctx": OLLAMA_NUM_CTX,
                },
            },
            timeout=OLLAMA_TIMEOUT,
        )
        response.raise_for_status()
    except requests.ConnectionError as exc:
        raise RuntimeError(
            f"Cannot connect to Ollama at {OLLAMA_BASE_URL}. Start Ollama and try again."
        ) from exc
    except requests.HTTPError as exc:
        detail = response.text.strip()
        raise RuntimeError(
            f"Ollama request failed ({response.status_code}): {detail}"
        ) from exc

    data = response.json()

    answer = clean_dialogue(data["message"]["content"])
    return {
        "answer": answer,
        "sources": hits,
        "model_used": data.get("model", MODEL),
    }


def main():
    question = " ".join(sys.argv[1:]) or "What is psychodrama?"
    print(f"Question: {question}\n")

    result = answer_question(question)
    print(f"Answer ({result['model_used']}):\n{result['answer']}\n")

    print("Sources used:")
    for hit in result["sources"]:
        print(f"  - {hit['source']} p.{hit['page']} (score {hit['score']:.3f})")


if __name__ == "__main__":
    main()