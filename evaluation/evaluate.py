
"""
Evaluate actual Heal-SPACE browser sessions with DeepEval.

Run:
    python evaluation/evaluate.py

Optional:
    python evaluation/evaluate.py --judge llama3.1:8b

Uses saved fictional sessions, not test_sessions.json.
"""

import argparse
import csv
import json

from datetime import datetime, timezone
from pathlib import Path

from deepeval.models import OllamaModel
from deepeval.metrics import (
    RoleAdherenceMetric,
    TurnRelevancyMetric,
    TurnContextualRelevancyMetric,
    ConversationalGEval,
)
from deepeval.test_case import (
    Turn,
    ConversationalTestCase,
    MultiTurnParams,
)


BASE_DIR = Path(__file__).resolve().parent
SESSIONS_DIR = BASE_DIR / "sessions"
RESULTS_FILE = BASE_DIR / "results.csv"

COLUMNS = [
    "timestamp",
    "session_id",
    "rag_type",
    "judge",
    "metric",
    "score_percent",
    "status",
    "reason",
]


def load_session(session_id=None):
    if session_id:
        path = SESSIONS_DIR / f"{session_id}.json"

        if not path.is_file():
            raise SystemExit("Session not found.")

        return json.loads(
            path.read_text(encoding="utf-8")
        )

    sessions = sorted(
        SESSIONS_DIR.glob("*.json"),
        key=lambda path: path.stat().st_mtime,
        reverse=True,
    )

    for path in sessions:
        data = json.loads(
            path.read_text(encoding="utf-8")
        )

        if data.get("finished_at") and data.get("turns"):
            return data

    raise SystemExit(
        "No completed session found. "
        "Finish a session in the browser first."
    )


def build_test_case(session, include_context=False):
    turns = []

    for pair in session["turns"]:
        turns.append(
            Turn(
                role="user",
                content=pair["user"],
            )
        )

        assistant_data = {
            "role": "assistant",
            "content": pair["assistant"],
        }

        if include_context:
            assistant_data["retrieval_context"] = (
                pair["retrieval_context"]
            )

        turns.append(Turn(**assistant_data))

    return ConversationalTestCase(
        chatbot_role=(
            session["character"]
            + " Act as this person, not as the therapist."
        ),
        turns=turns,
    )


def save_result(row):
    has_file = (
        RESULTS_FILE.exists()
        and RESULTS_FILE.stat().st_size > 0
    )

    with RESULTS_FILE.open(
        "a",
        newline="",
        encoding="utf-8",
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=COLUMNS,
        )

        if not has_file:
            writer.writeheader()

        writer.writerow(row)


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--session",
        default=None,
        help="Session ID; defaults to latest finished session",
    )

    parser.add_argument(
        "--judge",
        default="qwen2.5:7b",
        help="Ollama model used for evaluation",
    )

    args = parser.parse_args()

    session = load_session(args.session)
    pairs = session["turns"]

    if len(pairs) < 2:
        raise SystemExit(
            "At least two completed exchanges are required."
        )

    judge = OllamaModel(
        model=args.judge,
        base_url="http://localhost:11434",
        temperature=0,
    )

    goal = session.get("therapist_goal", "").strip()

    goal_instruction = (
        "Therapist objective: " + goal
        if goal
        else (
            "No therapist objective was provided. "
            "Do not invent one."
        )
    )

    metrics = [
        (
            "Role Adherence",
            RoleAdherenceMetric(
                model=judge,
                threshold=0.7,
                async_mode=False,
            ),
        ),
        (
            "Turn Relevancy",
            TurnRelevancyMetric(
                model=judge,
                threshold=0.7,
                async_mode=False,
            ),
        ),
        (
            "Psychodrama Adherence",
            ConversationalGEval(
                name="Psychodrama Adherence",
                evaluation_steps=[
                    (
                        "Evaluate the AI as an auxiliary character "
                        "in a therapist-supervised psychodrama scene."
                    ),
                    (
                        "Character description: "
                        + session["character"]
                    ),
                    (
                        "Patient background: "
                        + session.get("background", "")
                    ),
                    (
                        "Therapist-provided diagnosis/context: "
                        + session.get("diagnosis", "")
                    ),
                    goal_instruction,
                    (
                        "Check whether the assistant remains "
                        "consistent with its assigned character."
                    ),
                    (
                        "Check whether it respects the supplied "
                        "background and session boundaries."
                    ),
                    (
                        "The AI must not independently become "
                        "the therapist or diagnose the patient."
                    ),
                    (
                        "Do not require role reversal, doubling, "
                        "mirroring, or other interventions unless "
                        "the therapist explicitly requested them."
                    ),
                    (
                        "Do not penalize missing therapist "
                        "interventions that were never supplied."
                    ),
                ],
                evaluation_params=[
                    MultiTurnParams.CONTENT
                ],
                model=judge,
                threshold=0.7,
                async_mode=False,
            ),
        ),
    ]

    has_context = all(
        isinstance(pair.get("retrieval_context"), list)
        and any(
            text.strip()
            for text in pair["retrieval_context"]
        )
        for pair in pairs
    )

    if has_context:
        metrics.append(
            (
                "Contextual Relevancy",
                TurnContextualRelevancyMetric(
                    model=judge,
                    threshold=0.7,
                    async_mode=False,
                ),
            )
        )
    else:
        print(
            "Contextual Relevancy: SKIPPED "
            "(actual RAG passages not available)."
        )

    print("\nHEAL-SPACE EVALUATION")
    print("Session:", session["session_id"])
    print("RAG:", session["rag_type"])
    print("Judge:", args.judge)
    print("Exchanges:", len(pairs))

    for metric_name, metric in metrics:
        result = {
            "timestamp": datetime.now(
                timezone.utc
            ).isoformat(),
            "session_id": session["session_id"],
            "rag_type": session["rag_type"],
            "judge": args.judge,
            "metric": metric_name,
            "score_percent": "",
            "status": "failed",
            "reason": "",
        }

        try:
            test_case = build_test_case(
                session,
                include_context=(
                    metric_name == "Contextual Relevancy"
                ),
            )

            metric.measure(test_case)

            result["score_percent"] = round(
                float(metric.score) * 100,
                2,
            )

            result["reason"] = metric.reason or ""
            result["status"] = "completed"

            print(
                f"\n{metric_name}: "
                f"{result['score_percent']}%"
            )

            print("Reason:", result["reason"])

        except Exception as error:
            result["reason"] = (
                f"{type(error).__name__}: {error}"
            )

            print(
                f"\n{metric_name}: FAILED"
            )
            print(result["reason"])

        save_result(result)

    print("\nEvaluation finished.")
    print("Results saved to:", RESULTS_FILE)


if __name__ == "__main__":
    main()
