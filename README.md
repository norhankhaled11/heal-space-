# heal-space-

AI-powered VR psychotherapy system using Agentic AI, RAG, LLMs, and personalized virtual avatars to support therapist-supervised psychodrama sessions.

## Run locally with Gemma

The chat backend uses `gemma3:4b` through the local Ollama API. No OpenRouter API key is required.

1. Start Ollama and install the model if needed: `ollama pull gemma3:4b`
2. Install the Python packages: `pip install -r backend/requirements.txt`
3. Start the app: `python backend/app.py`
4. Open <http://localhost:5000>

The defaults already match the local setup. To customize them, copy `.env.example` to `.env` and edit `OLLAMA_MODEL`, `OLLAMA_BASE_URL`, or `OLLAMA_TIMEOUT` before starting the app.
