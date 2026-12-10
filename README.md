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

## Response evaluation (DeepEval rubric)

Every bot reply is scored with **[DeepEval](https://deepeval.com)** using **G-Eval** (LLM-as-a-judge) and a local Ollama judge model. Each of the five rubric criteria is a DeepEval `GEval` metric with a 0-2 `Rubric` (total 0-10 per reply): **Character fidelity**, **Grounding and chat memory**, **Scene responsiveness**, **Role boundaries**, and **RAG faithfulness**. Each reply is a DeepEval `LLMTestCase`: the patient message is the `input`, the reply is the `actual_output`, the character, background and earlier turns are the `context`, and the RAG passages are the `retrieval_context`.

Scoring never runs during a chat, so it adds no latency:

- While chatting, each finished reply is appended to `session_eval_log.jsonl` with its context.
- When you stop the app (Ctrl+C), every reply not scored yet is scored in a separate background process (about a minute per reply with an 8B judge).

Results: `rubric_results.csv` (per reply: scores and the judge's reasons), `rubric_summary.txt` (per-session averages and weakest replies), progress/errors in `rubric_eval_log.txt`.

Run it by hand with `python eval/rubric_eval.py` (`--all` to re-score everything, `--session ID` for one session). Settings in `.env`: `RUBRIC_EVAL` (`on` or `off`) and `RUBRIC_JUDGE_MODEL` (e.g. `llama3.1:8b`; use a different model from the chat model to avoid self-preference bias). DeepEval telemetry is switched off, so transcripts stay on this machine.
