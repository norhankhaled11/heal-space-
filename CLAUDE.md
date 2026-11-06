# HealSpace: project context for Claude

Graduation project (MIU Egypt): an AI-powered VR psychotherapy system for
therapist-supervised **psychodrama** sessions. The patient fills in a setup
form, then talks (typed or spoken) to an AI that plays a specific person from
their life (e.g. their father). The AI answers in character, grounded in
psychodrama literature, and the reply is spoken aloud in a cloned voice.

## Pipeline (one chat turn)
```
mic → /transcribe (backend/stt.py, faster-whisper "base", local)  → text
text → /chat → rag/generate.py
          ├─ rag/retrieve.py: Qdrant (local, embedded) search, parent-child chunks
          └─ Qwen 2.5 7B via local Ollama, in character as role_to_play
reply text (may contain one tag like [sigh]) → backend/tts.py (Chatterbox Turbo,
          clones backend/voice/reference.wav) → static/audio/reply_N.wav → browser
```

## Layout
- `frontend/`: `index.html` (setup form: background, diagnosis, person to play) → `chat.html` (in-character session, mic recording, audio playback), `style.css`
- `backend/app.py`: Flask on :5000. Routes `/`, `/chat`, `/transcribe`, `/audio/<file>`
- `backend/tts.py`: Chatterbox Turbo on CPU; new numbered file per reply
- `backend/stt.py`: Whisper base, int8, CPU
- `backend/voice/reference.wav`: the user's own voice (20.8 s, 48 kHz mono). **Do not modify.**
- `rag/`: offline build pipeline, run in order:
  `load_documents.py` (PDFs in `rag/documents/`) → `chunk_documents.py` (structure-aware + parent/child) →
  `create_embeddings.py` (BAAI/bge-small-en-v1.5) → `create_vector_db.py` (Qdrant collection `psychotherapy_docs` in `rag/qdrant_db`).
  Runtime: `retrieve.py`, `generate.py` (system prompt keeps the model in character, no stage directions, at most one paralinguistic tag).
- `HealSpace-chatbot/`: the project venv (Python 3.11, torch 2.6, transformers 5.2). Gitignored.

## Run
```
.\HealSpace-chatbot\Scripts\Activate.ps1
ollama pull qwen2.5:7b      # once
python backend/app.py       # http://localhost:5000
```
Config: `.env` (copy of `.env.example`): `OLLAMA_MODEL`, `OLLAMA_BASE_URL`, `OLLAMA_TIMEOUT`, `OLLAMA_NUM_CTX`.

## History (git log, oldest first)
1. RAG psychodrama chatbot (OpenRouter at first, then switched to local Qwen via Ollama)
2. Two-page flow: setup form → in-character session; LLM made to play the entered role
3. TTS with Chatterbox; later switched to **Chatterbox Turbo** with voice tags.
   An open item from the original Chatterbox: tuning `cfg_weight` / `exaggeration` (Turbo ignores both).
4. STT with local Whisper (base)

## Voice-clone model comparison (in progress, outside this repo)
Location: `C:\Users\Moham\HealSpace-v2\tts_compare\` (it has its own `CLAUDE.md` with full details).
- Purpose: decide whether to keep Chatterbox Turbo or switch to **CosyVoice 3** (Fun-CosyVoice3-0.5B) for the app's TTS. CosyVoice 2 was intentionally skipped.
- Method (the user's choice): the same `reference.wav` (a copy) and one fixed text (tags allowed, e.g. `[sigh]`) go into each model, producing one wav per model in `tts_compare/outputs/`. The user listens and scores WER/CER **manually** and builds the table by hand. Do **not** build automated multi-sentence benchmarks.
- CosyVoice 3 has its own venv (`tts_compare/venv_cosyvoice`, torch 2.3.1 / transformers 4.51) because its pinned versions conflict with this project's venv.
- First results (CPU): Chatterbox Turbo RTF about 6, CosyVoice 3 RTF about 40.
- Not decided yet: which model wins, and whether to integrate CosyVoice 3 into `backend/tts.py`.

## Working rules (from the user)
- Keep experiments in separate sandbox folders. Don't edit app code, model files, the venv, or `backend/voice/reference.wav` unless explicitly asked.
- Ask before deleting; prefer the Recycle Bin over hard deletes.
- Hardware: Windows 11, CPU only (no GPU), limited disk on C:.
- Keep explanations short and concrete; the user is non-native in English and types fast, so read intent over spelling.
