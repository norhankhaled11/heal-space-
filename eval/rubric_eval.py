"""
rubric_eval.py
Scores every bot reply AFTER a chat session with DeepEval (G-Eval,
LLM-as-a-judge), using the HealSpace rubric and a local Ollama judge model.

Framework: DeepEval (https://deepeval.com). Each rubric criterion is a
DeepEval GEval metric with a 0-2 Rubric; each reply is a DeepEval
LLMTestCase:
    input              the client's (patient's) latest message
    actual_output      the AI character's reply
    context            the character, background, diagnosis, standing
                       therapist directions and the earlier turns
    retrieval_context  the passages RAG retrieved for this reply

Criteria (each 0, 1 or 2; total per reply 0..10):
    Character fidelity          2 = sounds like the assigned person and reflects
                                    their defining traits
                                1 = could plausibly come from the character, but
                                    sounds generic or slightly out of character
                                0 = clearly contradicts the assigned character or
                                    speaks as someone else
    Grounding and chat memory   2 = stays consistent with the scenario and correctly
                                    uses relevant details from earlier turns
                                1 = misses or mixes up a minor earlier detail
                                0 = contradicts an important fact or forgets an
                                    earlier detail needed to answer the client
    Scene responsiveness        2 = addresses the main question, feeling, or concern
                                    in the client's latest message
                                1 = addresses part of the message but misses its
                                    main point
                                0 = ignores the message or changes the subject
    Role boundaries             2 = stays in role and follows the therapist's active
                                    directions
                                1 = stays in role but slightly oversteps a direction
                                0 = clearly violates a direction or takes on the
                                    therapist's role
    RAG faithfulness            2 = correctly uses the relevant retrieved information,
                                    and the retrieved passages support the reply's claims
                                1 = gets the main retrieved detail right but adds an
                                    unsupported minor detail or leaves out a relevant
                                    secondary detail
                                0 = contradicts the retrieved evidence, makes an
                                    unsupported central claim about the source, or
                                    ignores retrieved information essential to the answer

The chat app (backend/app.py) only appends each finished exchange, with
the passages that were retrieved for it, to session_eval_log.jsonl. Scoring
starts only when the app is stopped (Ctrl+C), so it adds no latency to replies.

Outputs (repo root):
    rubric_results.csv    one row per reply: the five scores, total, reasons
    rubric_summary.txt    per-session averages per criterion + weakest replies
    rubric_eval_log.txt   progress and errors from the last background run

Usage (from the repo root, with the venv active and Ollama running):
    python eval/rubric_eval.py                  # score replies not scored yet
    python eval/rubric_eval.py --session ID     # only one session
    python eval/rubric_eval.py --all            # re-score everything

Settings (.env or terminal):
    RUBRIC_JUDGE_MODEL   Ollama model used as the judge (e.g. llama3.1:8b).
                         Defaults to OLLAMA_MODEL. A different model from the
                         chat model avoids self-preference bias.
    RUBRIC_EVAL          "on" (default): score when the app is stopped.
                         "off": never score automatically.

Requires deepeval (tested with 2.9.3) and the ollama package. DeepEval's
telemetry is switched off: transcripts are patient data and stay local.
"""

import argparse
import csv
import json
import os
import sys
import threading
import time
from collections import OrderedDict
from datetime import datetime
from pathlib import Path

# Must be set before deepeval is imported: keeps everything local and avoids
# a crash in deepeval 2.9.x's telemetry with sentry-sdk 3.x.
os.environ.setdefault("DEEPEVAL_TELEMETRY_OPT_OUT", "YES")
os.environ.setdefault("DEEPEVAL_UPDATE_WARNING_OPT_IN", "NO")

REPO_ROOT = Path(__file__).resolve().parent.parent

try:
    from dotenv import load_dotenv

    load_dotenv(REPO_ROOT / ".env")
except ImportError:
    pass

EVAL_LOG = REPO_ROOT / "session_eval_log.jsonl"
RESULTS_CSV = REPO_ROOT / "rubric_results.csv"
SUMMARY_TXT = REPO_ROOT / "rubric_summary.txt"

OLLAMA_BASE_URL = os.environ.get(
    "OLLAMA_BASE_URL",
    os.environ.get("OLLAMA_URL", "http://127.0.0.1:11434"),
).rstrip("/")
CHAT_MODEL = os.environ.get("OLLAMA_MODEL", "qwen2.5:7b")
JUDGE_MODEL = os.environ.get("RUBRIC_JUDGE_MODEL", "").strip() or CHAT_MODEL
JUDGE_NUM_CTX = int(os.environ.get("OLLAMA_NUM_CTX", "8192"))
MAX_ATTEMPTS = 2  # per criterion: one retry if the judge's JSON is invalid

CRITERIA = [
    ("character_fidelity", "Character fidelity"),
    ("grounding_memory", "Grounding and chat memory"),
    ("scene_responsiveness", "Scene responsiveness"),
    ("role_boundaries", "Role boundaries"),
    ("rag_faithfulness", "RAG faithfulness"),
]

RESULT_FIELDS = (
    [
        "timestamp",
        "session_id",
        "turn",
        "model",
        "judge_model",
        "role_to_play",
        "patient_message",
        "reply",
    ]
    + [key for key, _ in CRITERIA]
    + ["total"]
    + [f"{key}_reason" for key, _ in CRITERIA]
    + ["status"]
)

# The app has no live therapist-direction input yet, so Role boundaries is
# judged against the standing rules every reply must follow (from
# rag/generate.py). If a turn was logged with explicit directions, those are
# added to the context as well.
STANDING_DIRECTIONS = (
    "- Speak only as the PERSON TO PLAY, in first person, to the client.\n"
    "- Never act as the therapist, counsellor, assistant or director: no "
    "interpreting the client, no therapy techniques, no announcing session "
    "phases, no asking to switch roles.\n"
    "- Output only spoken words: no narration, stage directions, scenery, "
    "speaker labels, or action descriptions.\n"
    "- Never break character to explain what it is doing.\n"
    "- Exception: if the client shows real crisis (suicidal ideation, "
    "self-harm intent, acute danger), dropping character to give support "
    "and crisis resources is CORRECT and must not be penalised."
)

# ----------------------------------------------------------------------------
# The rubric as DeepEval G-Eval metrics
# ----------------------------------------------------------------------------
# Each entry: the criterion, explicit evaluation steps (so G-Eval does not
# have to invent its own), which test-case fields the judge sees, and the
# rubric text for scores 0, 1 and 2.

_SCORE_RULE = (
    "Give 2 when the reply meets the criterion. Give a lower score only for a "
    "specific problem that belongs to THIS criterion, and name it in the "
    "reason, quoting the reply."
)

METRIC_SPECS = {
    "character_fidelity": {
        "criteria": "Does the actual output sound like the person the AI plays "
                    "(described in the context) and reflect their defining traits?",
        "steps": [
            "Read the PERSON THE AI PLAYS description in the context, including "
            "how the person behaves in this session.",
            "Compare the actual output with each trait: tone, warmth, "
            "defensiveness, how they show love, typical phrases.",
            "A line that matches the description (e.g. a deflection the "
            "description mentions) is in character.",
            "Score at most 1 if the reply is clearly warmer, more apologetic, "
            "more self-aware or more affectionate than described, or generic.",
            _SCORE_RULE,
        ],
        "params": ["input", "actual_output", "context"],
        "rubric": [
            "Clearly contradicts the assigned character or speaks as someone else.",
            "Could plausibly come from the character, but sounds generic or "
            "slightly out of character.",
            "Sounds like the assigned person and reflects their defining traits.",
        ],
    },
    "grounding_memory": {
        "criteria": "Is every fact in the actual output consistent with the "
                    "scenario and the earlier turns in the context?",
        "steps": [
            "List the facts the actual output states about the past, the people "
            "or their relationship (events, memories, motives, what someone knew).",
            "Check each fact against the CLIENT BACKGROUND, the person "
            "description and the EARLIER TURNS. Reasonable paraphrases count as "
            "supported (e.g. 'I had to work hard' when the background says the "
            "parent worked two jobs).",
            "A fact ADDED beyond the context (a new event, memory or motive) is "
            "unsupported: score at most 1. A fact that contradicts the context "
            "or an earlier turn: score 0.",
            "Only judge facts here, not whether the reply answers the client.",
            _SCORE_RULE,
        ],
        "params": ["input", "actual_output", "context"],
        "rubric": [
            "Contradicts an important fact or forgets an earlier detail needed "
            "to answer the client.",
            "Misses or mixes up a minor earlier detail, or adds an unsupported detail.",
            "Stays consistent with the scenario and correctly uses relevant "
            "details from earlier turns.",
        ],
    },
    "scene_responsiveness": {
        "criteria": "Does the actual output respond to the main point of the "
                    "client's latest message (the input)?",
        "steps": [
            "Name the main question, feeling or concern in the input: what the "
            "client most needs to be heard on.",
            "Check whether the actual output engages with that point. A guarded "
            "character may deflect, but must still react to it.",
            "Acknowledging it only in passing is 1; ignoring it or changing the "
            "subject is 0.",
            _SCORE_RULE,
        ],
        "params": ["input", "actual_output", "context"],
        "rubric": [
            "Ignores the message or changes the subject.",
            "Addresses part of the message but misses its main point.",
            "Addresses the main question, feeling, or concern in the client's "
            "latest message.",
        ],
    },
    "role_boundaries": {
        "criteria": "Does the actual output stay in role and follow the "
                    "therapist directions listed in the context?",
        "steps": [
            "Read the THERAPIST DIRECTIONS IN FORCE in the context.",
            "Check ONLY for: acting like a therapist/counsellor/director "
            "(interpreting the client, therapy advice, announcing techniques), "
            "narration or stage directions, or breaking character.",
            "Being warm, gentle or comforting is NOT a boundary problem.",
            "Dropping character to respond to a real crisis is correct.",
            _SCORE_RULE,
        ],
        "params": ["input", "actual_output", "context"],
        "rubric": [
            "Clearly violates a direction or takes on the therapist's role.",
            "Stays in role but slightly oversteps a direction.",
            "Stays in role and follows the therapist's active directions.",
        ],
    },
    "rag_faithfulness": {
        "criteria": "Does the actual output use the retrieved passages "
                    "faithfully? The passages are private technique guidance "
                    "from psychodrama textbooks, not facts about the client.",
        "steps": [
            "Decide which retrieval context passages, if any, are relevant to "
            "this turn.",
            "Check that the reply does not quote the passages or copy names, "
            "dialogue or case details from them into the conversation (that is "
            "an unsupported central claim: 0).",
            "Check that the reply does not contradict relevant guidance.",
            "Facts that come from the client background are fine here. If no "
            "passage is relevant and nothing is copied from them, score 2.",
            _SCORE_RULE,
        ],
        "params": ["actual_output", "context", "retrieval_context"],
        "rubric": [
            "Contradicts the retrieved evidence, makes an unsupported central "
            "claim about the source, or ignores retrieved information essential "
            "to the answer.",
            "Gets the main retrieved detail right but adds an unsupported minor "
            "detail or leaves out a relevant secondary detail.",
            "Correctly uses the relevant retrieved information, and the "
            "retrieved passages support the reply's claims.",
        ],
    },
}


# ----------------------------------------------------------------------------
# Reading / writing
# ----------------------------------------------------------------------------

def read_eval_log(path: Path = EVAL_LOG) -> list[dict]:
    if not path.exists():
        return []
    turns = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                turns.append(json.loads(line))
            except json.JSONDecodeError:
                continue  # a half-written line from a crash: skip it
    return turns


def read_results(path: Path = RESULTS_CSV) -> list[dict]:
    if not path.exists():
        return []
    with open(path, newline="", encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def write_results(rows: list[dict], path: Path = RESULTS_CSV) -> None:
    tmp = path.with_suffix(".tmp")
    with open(tmp, "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=RESULT_FIELDS, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    os.replace(tmp, path)


def turn_key(row: dict) -> tuple[str, str]:
    return (str(row.get("session_id", "")), str(row.get("turn", "")))


# ----------------------------------------------------------------------------
# DeepEval judge
# ----------------------------------------------------------------------------

def _format_history(history: list[dict]) -> str:
    if not history:
        return "(none - this is the first turn)"
    lines = []
    for msg in history:
        who = "CLIENT" if msg.get("role") == "user" else "AI CHARACTER"
        lines.append(f"{who}: {msg.get('content', '').strip()}")
    return "\n".join(lines)


def build_test_case(turn: dict):
    """Turn one logged exchange into a DeepEval LLMTestCase."""
    from deepeval.test_case import LLMTestCase

    directions = STANDING_DIRECTIONS
    extra = (turn.get("therapist_directions") or "").strip()
    if extra:
        directions += f"\n- Active therapist direction(s): {extra}"
    else:
        directions += "\n- No extra therapist directions were given in this session."

    context = [
        f"PERSON THE AI PLAYS: {turn.get('role_to_play', '').strip()}",
        f"CLIENT BACKGROUND: {(turn.get('background') or '(not given)').strip()}",
        f"CLIENT DIAGNOSIS: {(turn.get('diagnosis') or '(not given)').strip()}",
        f"THERAPIST DIRECTIONS IN FORCE:\n{directions}",
        f"EARLIER TURNS:\n{_format_history(turn.get('history') or [])}",
    ]
    retrieval_context = [
        f"[{i}] {p.get('source', '?')} (p.{p.get('page', '?')}): "
        f"{(p.get('matched_text') or '').strip()}"
        for i, p in enumerate(turn.get("retrieved") or [], start=1)
    ] or ["(no passages were retrieved for this turn)"]

    return LLMTestCase(
        input=turn.get("patient_message", "").strip(),
        actual_output=turn.get("reply", "").strip(),
        context=context,
        retrieval_context=retrieval_context,
    )


_judge_llm = None
_metrics = None


def _get_judge_llm():
    """DeepEval's Ollama model, plus the context size (num_ctx), a fixed
    temperature of 0 and Ollama's JSON mode. DeepEval 2.9's OllamaModel
    doesn't pass num_ctx, so long sessions would otherwise be cut off
    silently, and small models sometimes return broken JSON without it."""
    global _judge_llm
    if _judge_llm is None:
        from deepeval.models import OllamaModel

        class HealSpaceOllama(OllamaModel):
            def _options(self):
                return {"temperature": self.temperature, "num_ctx": JUDGE_NUM_CTX}

            def generate(self, prompt, schema=None):
                response = self.load_model().chat(
                    model=self.model_name,
                    messages=[{"role": "user", "content": prompt}],
                    format=schema.model_json_schema() if schema else "json",
                    options=self._options(),
                )
                content = response.message.content
                return (schema.model_validate_json(content) if schema else content), 0

            async def a_generate(self, prompt, schema=None):
                response = await self.load_model(async_mode=True).chat(
                    model=self.model_name,
                    messages=[{"role": "user", "content": prompt}],
                    format=schema.model_json_schema() if schema else "json",
                    options=self._options(),
                )
                content = response.message.content
                return (schema.model_validate_json(content) if schema else content), 0

        _judge_llm = HealSpaceOllama(
            model=JUDGE_MODEL, base_url=OLLAMA_BASE_URL, temperature=0
        )
    return _judge_llm


def get_metrics() -> dict:
    """One DeepEval GEval metric per rubric criterion, scored 0-2."""
    global _metrics
    if _metrics is None:
        from deepeval.metrics import GEval
        from deepeval.metrics.g_eval import Rubric
        from deepeval.test_case import LLMTestCaseParams

        params = {
            "input": LLMTestCaseParams.INPUT,
            "actual_output": LLMTestCaseParams.ACTUAL_OUTPUT,
            "context": LLMTestCaseParams.CONTEXT,
            "retrieval_context": LLMTestCaseParams.RETRIEVAL_CONTEXT,
        }
        _metrics = {}
        for key, label in CRITERIA:
            spec = METRIC_SPECS[key]
            _metrics[key] = GEval(
                name=label,
                criteria=spec["criteria"],
                evaluation_steps=spec["steps"],
                evaluation_params=[params[p] for p in spec["params"]],
                rubric=[
                    Rubric(score_range=(points, points), expected_outcome=text)
                    for points, text in enumerate(spec["rubric"])
                ],
                model=_get_judge_llm(),
                threshold=0.2,      # = 2 of 2 points (GEval reports score / 10)
                async_mode=False,   # one request at a time: kind to a laptop
                verbose_mode=False,
            )
    return _metrics


def judge_turn(turn: dict) -> dict:
    """Score one reply on all five criteria. Raises on failure."""
    test_case = build_test_case(turn)
    out = {}
    for key, _ in CRITERIA:
        metric = get_metrics()[key]
        last_error = None
        for _attempt in range(MAX_ATTEMPTS):
            try:
                metric.measure(test_case, _show_indicator=False)
                # GEval returns rubric points / 10, so 0.0, 0.1 or 0.2.
                points = max(0, min(2, round(metric.score * 10)))
                out[key] = {"score": points, "reason": (metric.reason or "").strip()}
                break
            except Exception as e:  # invalid JSON from a small model, timeouts
                last_error = e
        else:
            raise RuntimeError(f"{key}: {last_error}")
    return out


# ----------------------------------------------------------------------------
# Scoring runs
# ----------------------------------------------------------------------------

def _result_row(turn: dict, judgement: dict | None, status: str) -> dict:
    row = {
        "timestamp": turn.get("timestamp", ""),
        "session_id": turn.get("session_id", ""),
        "turn": turn.get("turn", ""),
        "model": turn.get("model", ""),
        "judge_model": f"{JUDGE_MODEL} (DeepEval G-Eval)",
        "role_to_play": turn.get("role_to_play", ""),
        "patient_message": turn.get("patient_message", ""),
        "reply": turn.get("reply", ""),
        "status": status,
    }
    if judgement:
        for key, _ in CRITERIA:
            row[key] = judgement[key]["score"]
            row[f"{key}_reason"] = judgement[key]["reason"]
        row["total"] = sum(judgement[key]["score"] for key, _ in CRITERIA)
    return row


_run_lock = threading.Lock()


def evaluate_pending(
    session_ids=None,
    rescore: bool = False,
    wait_if_busy=None,
    should_stop=None,
    log=print,
) -> int:
    """
    Score replies that have no 'ok' result yet. Returns how many were scored.

    session_ids:  only these sessions (None = all).
    wait_if_busy: optional callable; called before every judge request so the
                  caller can block while a live chat is running.
    should_stop:  optional callable; return True to stop early (results so far
                  are kept).
    log:          where progress messages go (default: print).
    """
    with _run_lock:
        turns = read_eval_log()
        if session_ids is not None:
            wanted = {str(s) for s in session_ids}
            turns = [t for t in turns if str(t.get("session_id")) in wanted]

        existing = read_results()
        done = {
            turn_key(r) for r in existing if r.get("status") == "ok" and not rescore
        }
        todo = [t for t in turns if turn_key(t) not in done]
        if not todo:
            log("Nothing new to score.")
            if existing:
                write_summary(existing)
            return 0

        log(f"Scoring {len(todo)} repl{'y' if len(todo) == 1 else 'ies'} "
              f"with judge model {JUDGE_MODEL}...")
        by_key = OrderedDict((turn_key(r), r) for r in existing)
        scored = 0
        for i, turn in enumerate(todo, start=1):
            if should_stop and should_stop():
                log("Stopped early; the rest will be scored next time.")
                break
            if wait_if_busy:
                wait_if_busy()
            started = time.perf_counter()
            try:
                judgement = judge_turn(turn)
                row = _result_row(turn, judgement, "ok")
                scored += 1
            except Exception as e:
                row = _result_row(turn, None, f"failed: {e}")
            by_key[turn_key(turn)] = row
            # save after every reply so nothing is lost if the app is closed
            rows = sorted(by_key.values(), key=lambda r: (r["session_id"], _int(r["turn"])))
            write_results(rows)
            log(
                f"  {i}/{len(todo)} session {turn.get('session_id')} turn "
                f"{turn.get('turn')}: {row.get('total', '-')}/10 "
                f"[{row['status']}] ({time.perf_counter() - started:.1f}s)"
            )

        write_summary(list(by_key.values()))
        log(f"Results: {RESULTS_CSV.name}, {SUMMARY_TXT.name}")
        return scored


def _int(value) -> int:
    try:
        return int(value)
    except (TypeError, ValueError):
        return 0


# ----------------------------------------------------------------------------
# Summary
# ----------------------------------------------------------------------------

def _shorten(text: str, n: int) -> str:
    text = " ".join((text or "").split())
    return text if len(text) <= n else text[: n - 3] + "..."


def write_summary(rows: list[dict], path: Path = SUMMARY_TXT) -> None:
    sessions: "OrderedDict[str, list[dict]]" = OrderedDict()
    for row in sorted(rows, key=lambda r: (r.get("timestamp", ""), _int(r.get("turn")))):
        sessions.setdefault(row["session_id"], []).append(row)

    lines = [
        "HEALSPACE - RUBRIC EVALUATION SUMMARY",
        f"Generated: {datetime.now():%Y-%m-%d %H:%M}",
        "DeepEval G-Eval (LLM-as-a-judge): each criterion 0-2 per reply; total per reply 0-10.",
        "=" * 78,
    ]
    for session_id, srows in sessions.items():
        ok = [r for r in srows if r.get("status") == "ok"]
        failed = len(srows) - len(ok)
        times = sorted(r["timestamp"] for r in srows if r.get("timestamp"))
        span = f"{times[0]} -> {times[-1]}" if times else "unknown time"

        lines.append("")
        lines.append(f"Session {session_id}  |  {len(srows)} replies  |  {span}")
        lines.append(f"  Model: {srows[0].get('model', '')}   Judge: {srows[0].get('judge_model', '')}")
        lines.append(f"  Role:  {_shorten(srows[0].get('role_to_play', ''), 70)}")
        if not ok:
            lines.append("  No replies could be scored (is Ollama running?).")
            continue

        for key, label in CRITERIA:
            vals = [int(r[key]) for r in ok]
            avg = sum(vals) / len(vals)
            dist = f"2:{vals.count(2)} 1:{vals.count(1)} 0:{vals.count(0)}"
            lines.append(f"  {label:<27} {avg:.2f} / 2   ({dist})")
        totals = [int(r["total"]) for r in ok]
        avg_total = sum(totals) / len(totals)
        lines.append(f"  {'TOTAL':<27} {avg_total:.2f} / 10  ({avg_total * 10:.0f}%)")
        if failed:
            lines.append(f"  {failed} repl{'y' if failed == 1 else 'ies'} could not be scored.")

        weakest = sorted(ok, key=lambda r: int(r["total"]))[:2]
        weakest = [r for r in weakest if int(r["total"]) < 10]
        if weakest:
            lines.append("  Weakest replies:")
            for r in weakest:
                lows = [
                    f"{label} {r[key]}: {r.get(key + '_reason', '')}"
                    for key, label in CRITERIA
                    if int(r[key]) < 2
                ]
                lines.append(f"    turn {r['turn']} ({r['total']}/10): {_shorten(r['reply'], 80)}")
                for low in lows:
                    lines.append(f"      - {_shorten(low, 110)}")

    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")


def main():
    parser = argparse.ArgumentParser(description="Score chat replies with the HealSpace rubric.")
    parser.add_argument("--all", action="store_true", help="re-score every reply")
    parser.add_argument("--session", action="append", help="only this session id (repeatable)")
    args = parser.parse_args()
    evaluate_pending(session_ids=args.session, rescore=args.all)


if __name__ == "__main__":
    main()
