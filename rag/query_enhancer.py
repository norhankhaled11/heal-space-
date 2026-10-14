"""
query_enhancer.py
Turns the patient's latest message (plus a short role label) into a short,
technique-focused RAG retrieval query, using the same local Qwen model via
Ollama that generate.py uses.

If the call is slow or fails, the caller (generate.py) falls back to the
raw patient message.

Usage (as a script, for quick checks):
    python query_enhancer.py "Why did you just stop calling?"
"""

import os
import time

import requests
from dotenv import load_dotenv

load_dotenv()

OLLAMA_BASE_URL = os.environ.get(
    "OLLAMA_BASE_URL",
    os.environ.get("OLLAMA_URL", "http://127.0.0.1:11434"),
).rstrip("/")
ENHANCER_TIMEOUT = float(os.environ.get("ENHANCER_TIMEOUT", "30.0"))
OLLAMA_NUM_CTX = int(os.environ.get("OLLAMA_NUM_CTX", "8192"))
MODEL = os.environ.get("OLLAMA_MODEL", "qwen2.5:7b")

ENHANCER_PROMPT = (
    "Write ONE search query (max 12 words) to find psychodrama technique "
    "guidance for what the patient just said. Base it on the patient's "
    "message, not on the character's personality. Output only the query, "
    "with no quotes."
)


def enhance_query(
    question: str,
    role_to_play: str,
    diagnosis: str | None = None,
    background: str | None = None,
) -> tuple[str, float]:
    """Returns (query, elapsed_seconds). Raises on failure/timeout; the
    caller is responsible for falling back to the raw question.
    diagnosis and background are accepted but not used for now."""

    role_short = role_to_play.split(",")[0][:60]
    user_content = (
        f"Patient's message: {question}\n"
        f"Character being played: {role_short}"
    )

    start = time.monotonic()
    response = requests.post(
        f"{OLLAMA_BASE_URL}/api/chat",
        json={
            "model": MODEL,
            "messages": [
                {"role": "system", "content": ENHANCER_PROMPT},
                {"role": "user", "content": user_content},
            ],
            "stream": False,
            "options": {"temperature": 0.1, "num_ctx": OLLAMA_NUM_CTX},
        },
        timeout=ENHANCER_TIMEOUT,
    )
    elapsed = time.monotonic() - start
    response.raise_for_status()

    data = response.json()
    query = data["message"]["content"].strip().split("\n")[0].strip("\"'“” ")
    query = " ".join(query.split()[:14])
    return query, elapsed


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


def main():
    import sys
    question = " ".join(sys.argv[1:]) or "Why did you just stop calling? Did you even think about me?"
    role = "Estranged father, emotionally distant and defensive, avoids direct apologies"
    try:
        query, elapsed = enhance_query(question, role_to_play=role)
        print(f"Query: {query}")
        print(f"Took: {elapsed:.3f}s")
    except Exception as e:
        print(f"Failed: {e}")


if __name__ == "__main__":
    main()