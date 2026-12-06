# Heal Space

AI-powered VR psychotherapy system using Agentic AI, RAG, LLMs, and personalized virtual avatars to support therapist-supervised psychodrama sessions.

## Run with an API key

1. Copy `.env.example` to `.env` at the project root. If you already have a `.env`, merge the new settings into it.
2. Set `GROQ_API_KEY` in `.env` and set `CHAT_PROVIDER=groq`. The key stays server-side, and Git ignores `.env`.
3. Install the dependencies with `pip install -r backend/requirements.txt`.
4. Run `python backend/app.py` and open <http://localhost:5000>.

Each session requires a **Person the AI should play**. Describe the relationship and a few personality traits. Change `GROQ_CHAT_MODEL` to select the avatar's model.

The hosted chat provider receives the scenario, conversation, and retrieved text. Use fictional or de-identified data when testing. Vector retrieval, speech recognition, and speech synthesis use their existing local models.

To use OpenRouter, set `CHAT_PROVIDER=openrouter` and fill in `OPENROUTER_API_KEY`.

## Use Ollama locally

Set `CHAT_PROVIDER=ollama`, then start Ollama and run `ollama pull qwen2.5:7b`. The Ollama options in `.env.example` configure the URL, model name, chat timeout, and context size. If no provider is configured, the app defaults to Ollama.
