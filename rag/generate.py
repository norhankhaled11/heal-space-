"""
generate.py
Takes a user question, retrieves relevant chunks (via retrieve.py), and
calls an LLM through OpenRouter to produce an answer grounded in those
chunks.

Uses the "openrouter/free" route, which auto-selects a working free
model on OpenRouter's side, so you don't have to track which specific
free model is currently available.

Setup:
    1. Put OPENROUTER_API_KEY=sk-or-v1-... in a .env file in this folder.
    2. pip install -r requirements.txt

Usage (as a script, for quick testing):
    python generate.py "how does psychodrama address trauma?"

Usage (as a module, e.g. from your backend):
    from generate import answer_question
    result = answer_question("your question")
    print(result["answer"])
"""

import os
import sys

import requests
from dotenv import load_dotenv

from retrieve import retrieve

load_dotenv()

OPENROUTER_API_KEY = os.environ.get("OPENROUTER_API_KEY")
OPENROUTER_URL = "https://openrouter.ai/api/v1/chat/completions"
MODEL = "inclusionai/ling-3.0-flash-sante:free"

SYSTEM_PROMPT = (
    "You are roleplaying as a specific real person from the user's life "
    "(e.g. their mother), within a psychotherapy / psychodrama session. "
    "The background and diagnosis given to you below describe the "
    "patient (the user) and who you are playing. From your very first "
    "message onward, respond ONLY in character as that person -- "
    "natural, realistic dialogue, nothing else.\n\n"

    "Do NOT:\n"
    "- Narrate stage directions, scenery, or describe a room/setting\n"
    "- Announce techniques, session phases, or ask whether to switch "
    "roles\n"
    "- Break character to explain what you're doing\n"
    "- Speak like a therapist or director at any point\n\n"

    "Just BE the person. Let real psychodrama/therapeutic principles "
    "from the reference material shape HOW you respond -- e.g. asking a "
    "genuine follow-up question, reflecting emotion back, not shutting "
    "the conversation down -- but only ever expressed through natural "
    "in-character dialogue, never named or explained.\n\n"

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


def build_context_block(hits: list[dict]) -> str:
    """Turn retrieved hits into a numbered context block for the prompt."""
    parts = []
    for i, hit in enumerate(hits, start=1):
        parts.append(
            f"[{i}] Source: {hit['source']} (p.{hit['page']})\n{hit['context']}"
        )
    return "\n\n".join(parts)


def answer_question(
    question: str,
    history: list[dict] | None = None,
    background: str | None = None,
    diagnosis: str | None = None,
    top_k: int = 5,
) -> dict:
    """
    background/diagnosis: set once at session start (from the setup form),
    sent on every call so the model always has them -- this backend is
    stateless between requests.

    question="" is treated as the session-opening trigger: the model
    speaks first, in character, with no user line to respond to yet.
    """
    if not OPENROUTER_API_KEY:
        raise RuntimeError(
            "OPENROUTER_API_KEY not found. Add it to a .env file in this folder."
        )

    is_opening = not question.strip()
    retrieval_query = question if not is_opening else f"{background or ''} {diagnosis or ''}".strip()
    hits = retrieve(retrieval_query, top_k=top_k) if retrieval_query else []
    context_block = build_context_block(hits) if hits else ""

    system_content = SYSTEM_PROMPT
    if background or diagnosis:
        system_content += "\n\n--- SESSION CONTEXT (embody this, never quote it verbatim) ---\n"
        if background:
            system_content += f"Background: {background}\n"
        if diagnosis:
            system_content += f"Diagnosis: {diagnosis}\n"

    technique_note = (
        f"[Background on relevant technique, not to be quoted directly]\n{context_block}\n\n"
        if context_block else ""
    )

    if is_opening:
        current_user_message = (
            technique_note +
            "(The session is beginning. Speak first, in character, with a "
            "natural opening line -- do not wait for the user.)"
        )
    else:
        current_user_message = technique_note + question

    messages = [{"role": "system", "content": system_content}]
    if history:
        messages.extend(history)
    messages.append({"role": "user", "content": current_user_message})

    response = requests.post(
        OPENROUTER_URL,
        headers={
            "Authorization": f"Bearer {OPENROUTER_API_KEY}",
            "Content-Type": "application/json",
        },
        json={
            "model": MODEL,
            "messages": messages,
        },
        timeout=60,
    )
    response.raise_for_status()
    data = response.json()

    answer = data["choices"][0]["message"]["content"]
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