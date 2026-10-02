# heal-space-

AI-powered VR psychotherapy system using Agentic AI, RAG, LLMs, and personalized virtual avatars to support therapist-supervised psychodrama sessions.

## Run locally with Qwen

The chat backend uses `qwen2.5:7b` through the local Ollama API. No OpenRouter API key is required.

Each session requires an explicit **Person the AI should play**. Describe the relationship and a few personality traits so the model does not fall back to a generic therapist role.

1. Start Ollama and install the model if needed: `ollama pull qwen2.5:7b`
2. Install the Python packages: `pip install -r backend/requirements.txt`
3. Start the app: `python backend/app.py`
4. Open <http://localhost:5000>

The defaults already match the local setup. To customize them, copy `.env.example` to `.env` and edit `OLLAMA_MODEL`, `OLLAMA_BASE_URL`, `OLLAMA_TIMEOUT`, or `OLLAMA_NUM_CTX` before starting the app.
