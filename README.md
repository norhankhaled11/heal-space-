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

## Psychodrama Adherence

Start Ollama and run `ollama pull llama3.1:8b` to enable automatic scoring. The scorer uses `OLLAMA_BASE_URL` (default `http://127.0.0.1:11434`) independently of the avatar's provider. Both text and voice replies are scored in the background after the browser records the completed exchange.

Open the numbered JSON file for the session in `evaluation/sessions/`. Each reply has a `turn_id` and a `turns[].psychodrama_adherence` result with its status, four scores and reasons, and percentage when scoring succeeds. The top-level `psychodrama_adherence` contains the session average and the scored, total, pending, and failed reply counts. Refresh the file after Ollama finishes. An average is only available once at least one reply has been scored successfully.

Enter optional **Therapist directions for scoring** in the session setup form. The local judge receives these directions separately from the therapist goal and the dialogue. The recorder also accepts a per-turn `therapist_directions` override at `POST /evaluation/turn`. Existing recordings gain scores only for newly recorded replies. Psychodrama Adherence measures avatar performance during enactment.

## Use Ollama locally

Set `CHAT_PROVIDER=ollama`, then start Ollama and run `ollama pull qwen2.5:7b`. The Ollama options in `.env.example` configure the URL, model name, chat timeout, and context size. If no provider is configured, the app defaults to Ollama.
The defaults already match the local setup. To customize them, copy `.env.example` to `.env` and edit `OLLAMA_MODEL`, `OLLAMA_BASE_URL`, `OLLAMA_TIMEOUT`, or `OLLAMA_NUM_CTX` before starting the app.

## Response evaluation (DeepEval rubric)

Every bot reply is scored with **[DeepEval](https://deepeval.com)** using **G-Eval** (LLM-as-a-judge) and a local Ollama judge model. Each of the five rubric criteria is a DeepEval `GEval` metric with a 0-2 `Rubric` (total 0-10 per reply): **Character fidelity**, **Grounding and chat memory**, **Scene responsiveness**, **Role boundaries**, and **RAG faithfulness**. Each reply is a DeepEval `LLMTestCase`: the patient message is the `input`, the reply is the `actual_output`, the character, background and earlier turns are the `context`, and the RAG passages are the `retrieval_context`.

Scoring never runs during a chat, so it adds no latency:

- While chatting, each finished reply is appended to `session_eval_log.jsonl` with its context.
- When you stop the app (Ctrl+C), every reply not scored yet is scored in a separate background process (about a minute per reply with an 8B judge).

Results: `rubric_results.csv` (per reply: scores and the judge's reasons), `rubric_summary.txt` (per-session averages and weakest replies), progress/errors in `rubric_eval_log.txt`.

Run it by hand with `python eval/rubric_eval.py` (`--all` to re-score everything, `--session ID` for one session). Settings in `.env`: `RUBRIC_EVAL` (`on` or `off`) and `RUBRIC_JUDGE_MODEL` (e.g. `llama3.1:8b`; use a different model from the chat model to avoid self-preference bias). DeepEval telemetry is switched off, so transcripts stay on this machine.
