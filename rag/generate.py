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
    print("".join(result["answer"]))
"""

import json
import os
import re
import sys
from collections.abc import Iterator
import time
from typing import TypedDict

import requests
from dotenv import load_dotenv
from retrieve import retrieve

load_dotenv()

class AnswerResult(TypedDict):
    answer: Iterator[str]
    sources: list[dict]
    model_used: str


OLLAMA_BASE_URL = os.environ.get(
    "OLLAMA_BASE_URL",
    os.environ.get("OLLAMA_URL", "http://127.0.0.1:11434"),
).rstrip("/")
OLLAMA_TIMEOUT = int(os.environ.get("OLLAMA_TIMEOUT", "180"))
OLLAMA_NUM_CTX = int(os.environ.get("OLLAMA_NUM_CTX", "8192"))
CHAT_PROVIDER = os.environ.get("CHAT_PROVIDER", "ollama").strip().lower()
HOSTED_CHAT_URLS = {
    "groq": "https://api.groq.com/openai/v1/chat/completions",
    "openrouter": "https://openrouter.ai/api/v1/chat/completions",
}
CHAT_MODELS = {
    "groq": os.environ.get("GROQ_CHAT_MODEL", "openai/gpt-oss-120b"),
    "openrouter": os.environ.get("OPENROUTER_CHAT_MODEL", "openai/gpt-4.1"),
    "ollama": os.environ.get("OLLAMA_MODEL", "qwen2.5:7b"),
}
MODEL = CHAT_MODELS.get(CHAT_PROVIDER)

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


# Streaming configuration
STREAM_PRINT = True
COMMA_WORD_THRESHOLD = 7
CLAUSE_BOUNDARIES = ".?!؟;:"
COMMA_BOUNDARIES = ",،"
TTS_QUEUE_SIZE = 3
STREAM_QUEUE_POLL_SECONDS = 0.1

VOICE_TAG = re.compile(
    r"\[[ \t]*(laugh|chuckle|sigh|gasp|groan|sniff|shush|cough|clear[ \t]+throat)[ \t]*\]",
    re.IGNORECASE,
)


def normalize_voice_tags(text: str) -> str:
    return VOICE_TAG.sub(lambda match: "[" + " ".join(match[1].lower().split()) + "]", text)


def strip_voice_tags(text: str) -> str:
    return VOICE_TAG.sub("", text)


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
            f"[{i}] Passage ID: {hit['passage_id']} | "
            f"Source: {hit['source']} (p.{hit['page']})\n{hit['matched_text']}"
        )
    return "\n\n".join(parts)

def warm_model(model: str = MODEL, timeout: float = 120.0) -> float:
    """Load the model into memory without generating anything, using the
    same context size as every other call so Ollama doesn't reload it."""
    start = time.monotonic()
    response = requests.post(
        f"{OLLAMA_BASE_URL}/api/generate",
        json={
            "model": model,
            "prompt": "",
            "stream": False,
            "options": {"num_ctx": OLLAMA_NUM_CTX},
        },
        timeout=timeout,
    )
    elapsed = time.monotonic() - start
    response.raise_for_status()
    return elapsed

def answer_question(
    question: str,
    history: list[dict] | None = None,
    background: str | None = None,
    diagnosis: str | None = None,
    role_to_play: str | None = None,
    top_k: int = 3,
) -> AnswerResult:
    """
    role_to_play/background/diagnosis: set once at session start (from the
    setup form), sent on every call so the model always has them -- this
    backend is stateless between requests.

    The patient must provide a message first so the character has real
    dialogue to respond to instead of inventing an opening scene. The
    returned answer is an iterator of streamed text chunks.
    """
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

    current_user_message = question

    messages = [{"role": "system", "content": system_content}]
    if history:
        messages.extend(history)
    messages.append({"role": "user", "content": current_user_message})

    if CHAT_PROVIDER not in CHAT_MODELS:
        raise RuntimeError("CHAT_PROVIDER must be groq, openrouter, or ollama.")

    payload = {"model": MODEL, "messages": messages, "stream": True}
    headers = {"Accept": "application/json"}
    provider = "Ollama"
    url = f"{OLLAMA_BASE_URL}/api/chat"
    timeout = OLLAMA_TIMEOUT
    hosted_url = HOSTED_CHAT_URLS.get(CHAT_PROVIDER)
    if hosted_url:
        provider = {"groq": "Groq", "openrouter": "OpenRouter"}[CHAT_PROVIDER]
        env_prefix = CHAT_PROVIDER.upper()
        key_variable = f"{env_prefix}_API_KEY"
        key = os.environ.get(key_variable, "").strip()
        if not key:
            raise RuntimeError(f"Set {key_variable} in .env to use {provider}.")
        url = hosted_url
        timeout = int(os.environ.get(f"{env_prefix}_TIMEOUT", "180"))
        headers = {"Authorization": f"Bearer {key}", "Accept": "text/event-stream"}
        payload["temperature"] = 0.15
        if CHAT_PROVIDER == "groq" and MODEL in {"openai/gpt-oss-120b", "openai/gpt-oss-20b"}:
            payload["include_reasoning"] = False
    else:
        payload["options"] = {"temperature": 0.15, "num_ctx": OLLAMA_NUM_CTX}

    try:
        response = requests.post(
            url,
            headers=headers,
            json=payload,
            stream=True,
            timeout=timeout,
        )
        response.raise_for_status()
    except requests.HTTPError as exc:
        response.close()
        raise RuntimeError(
            f"{provider} request failed (HTTP {response.status_code})."
        ) from exc
    except requests.RequestException as exc:
        raise RuntimeError(f"Could not reach {provider} for chat generation.") from exc

    def stream_answer() -> Iterator[str]:
        finish_reason = None
        with response:
            for line in response.iter_lines(chunk_size=1):
                if not line:
                    continue
                if hosted_url:
                    if not line.startswith(b"data:"):
                        continue
                    event = line[5:].strip()
                    if event == b"[DONE]":
                        return
                    chunk = json.loads(event)
                    if chunk.get("error"):
                        raise RuntimeError(f"{provider} reported a streaming error.")
                    choices = chunk.get("choices") or []
                    if not choices:
                        continue
                    choice = choices[0]
                    finish_reason = choice.get("finish_reason") or finish_reason
                    text = (choice.get("delta") or {}).get("content")
                else:
                    chunk = json.loads(line)
                    if chunk.get("error"):
                        raise RuntimeError("Ollama reported a streaming error.")
                    text = chunk.get("message", {}).get("content", "")
                reported_model = chunk.get("model")
                if isinstance(reported_model, str) and reported_model.strip():
                    result["model_used"] = reported_model.strip()
                if text:
                    yield text
        if hosted_url and not finish_reason:
            raise RuntimeError(f"{provider} stream ended before the reply was complete.")

    result: AnswerResult = {
        "answer": stream_answer(),
        "sources": hits,
        "model_used": MODEL,
    }
    return result


def main():
    question = " ".join(sys.argv[1:]) or "What is psychodrama?"
    print(f"Question: {question}\n")

    result = answer_question(question)
    answer = clean_dialogue("".join(result["answer"]))
    print(f"Answer ({result['model_used']}):\n{answer}\n")

    print("Sources used:")
    for hit in result["sources"]:
        print(f"  - {hit['source']} p.{hit['page']} (score {hit['score']:.3f})")


if __name__ == "__main__":
    main()
