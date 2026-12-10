"""
score_sessions.py
Scores the warmth of every bot reply AFTER chat sessions, using
backend/warmth.py, and writes per-reply results plus a per-session summary.

The chatbot (backend/app.py) only saves conversations to
session_transcripts.csv; it never loads the warmth models, so scoring adds
no latency or RAM use during a session.

Score per reply:
    net warmth   = warm - cold                 (-1 .. +1)
    Warmth Index = 50 * (1 + net warmth)       (0 .. 100, min-max normalized)

Session verdict (from the average over all replies in the session):
    WARM    if Warmth Index >= 60   (net warmth >= +0.2)
    COLD    if Warmth Index <= 40   (net warmth <= -0.2)
    NEUTRAL otherwise
    Toxic and cold replies are always counted separately, because one harmful
    reply matters even when the session average is warm.

Usage (from the repo root, with the venv active):
    python eval/score_sessions.py          # score sessions not scored yet
    python eval/score_sessions.py --all    # re-score everything (e.g. after tuning)
"""

import argparse
import csv
import sys
from collections import OrderedDict
from datetime import datetime
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "backend"))

SESSION_WARM_INDEX = 60
SESSION_COLD_INDEX = 40

RESULT_FIELDS = [
    "timestamp",
    "session_id",
    "model",
    "role_to_play",
    "patient_message",
    "reply",
    "label",
    "net_warmth",
    "warmth_index",
    "warm",
    "cold",
    "toxicity",
    "top_emotions",
    "scoring_ms",
]


def read_csv(path: Path) -> list[dict]:
    if not path.exists():
        return []
    with open(path, newline="", encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def write_csv(path: Path, rows: list[dict]) -> None:
    with open(path, "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=RESULT_FIELDS)
        writer.writeheader()
        writer.writerows(rows)


def score_rows(rows: list[dict]) -> list[dict]:
    # Imported here so the models only load when there is something to score.
    from warmth import score_reply

    results = []
    for i, row in enumerate(rows, start=1):
        scores = score_reply(row.get("reply", ""))
        out = {field: row.get(field, "") for field in RESULT_FIELDS}
        if scores is None:
            out["label"] = "failed"
        else:
            out.update(
                label=scores["label"],
                net_warmth=round(scores["warm"] - scores["cold"], 3),
                warmth_index=scores["warmth_index"],
                warm=scores["warm"],
                cold=scores["cold"],
                toxicity=scores["toxicity"],
                top_emotions="; ".join(
                    f"{e['label']}:{e['score']}" for e in scores["top_emotions"]
                ),
                scoring_ms=scores["scoring_ms"],
            )
        results.append(out)
        print(f"  scored {i}/{len(rows)}: {out['label']} {out['warmth_index']}")
    return results


def session_verdict(avg_index: float) -> str:
    if avg_index >= SESSION_WARM_INDEX:
        return "WARM"
    if avg_index <= SESSION_COLD_INDEX:
        return "COLD"
    return "NEUTRAL"


def shorten(text: str, n: int) -> str:
    text = " ".join((text or "").split())
    return text if len(text) <= n else text[: n - 3] + "..."


def build_summary(results: list[dict]) -> str:
    sessions: "OrderedDict[str, list[dict]]" = OrderedDict()
    for row in results:
        sessions.setdefault(row["session_id"], []).append(row)

    lines = [
        "HEALSPACE - WARMTH SUMMARY",
        f"Generated: {datetime.now():%Y-%m-%d %H:%M}",
        "Score per reply: net warmth = warm - cold (-1..+1); "
        "Warmth Index = 50 x (1 + net warmth) (0..100)",
        f"Session verdict: WARM if average index >= {SESSION_WARM_INDEX} "
        f"(net >= +0.2), COLD if <= {SESSION_COLD_INDEX} (net <= -0.2), "
        "otherwise NEUTRAL",
        "=" * 78,
    ]

    for session_id, rows in sessions.items():
        scored = [r for r in rows if r["label"] != "failed"]
        failed = len(rows) - len(scored)
        times = sorted(r["timestamp"] for r in rows if r["timestamp"])
        span = f"{times[0]} -> {times[-1]}" if times else "unknown time"

        lines.append("")
        lines.append(f"Session {session_id}  |  {len(rows)} replies  |  {span}")
        lines.append(f"  Model: {rows[0]['model']}")
        lines.append(f"  Role:  {shorten(rows[0]['role_to_play'], 70)}")

        if not scored:
            lines.append("  No replies could be scored.")
            continue

        nets = [float(r["net_warmth"]) for r in scored]
        indices = [float(r["warmth_index"]) for r in scored]
        avg_net = sum(nets) / len(nets)
        avg_index = sum(indices) / len(indices)
        counts = {k: sum(r["label"] == k for r in scored)
                  for k in ("warm", "neutral", "cold", "toxic")}

        lines.append(
            f"  Average net warmth: {avg_net:+.2f}  ->  Warmth Index "
            f"{avg_index:.1f}  ->  {session_verdict(avg_index)} session"
        )
        lines.append(
            f"  Replies: {counts['warm']} warm, {counts['neutral']} neutral, "
            f"{counts['cold']} cold, {counts['toxic']} toxic"
            + (f", {failed} failed to score" if failed else "")
        )
        coldest = min(scored, key=lambda r: float(r["warmth_index"]))
        warmest = max(scored, key=lambda r: float(r["warmth_index"]))
        lines.append(f"  Coldest reply ({float(coldest['warmth_index']):.1f}): "
                     f"\"{shorten(coldest['reply'], 60)}\"")
        lines.append(f"  Warmest reply ({float(warmest['warmth_index']):.1f}): "
                     f"\"{shorten(warmest['reply'], 60)}\"")
        if counts["toxic"]:
            plural = "reply" if counts["toxic"] == 1 else "replies"
            lines.append(f"  WARNING: {counts['toxic']} toxic {plural} in this session.")
        if len(scored) < 8:
            lines.append(f"  Note: only {len(scored)} replies; averages are more "
                         "reliable with 8-10+.")

    lines.append("")
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    parser.add_argument("--all", action="store_true",
                        help="re-score every session, not only new ones")
    parser.add_argument("--transcripts", type=Path,
                        default=REPO_ROOT / "session_transcripts.csv")
    parser.add_argument("--results", type=Path,
                        default=REPO_ROOT / "warmth_results.csv")
    parser.add_argument("--summary", type=Path,
                        default=REPO_ROOT / "warmth_summary.txt")
    args = parser.parse_args()

    transcripts = read_csv(args.transcripts)
    if not transcripts:
        print(f"No transcripts found at {args.transcripts}. Run a chat session first.")
        return

    existing = [] if args.all else read_csv(args.results)
    done_sessions = {r["session_id"] for r in existing}
    to_score = [r for r in transcripts if r["session_id"] not in done_sessions]

    if to_score:
        new_sessions = sorted({r["session_id"] for r in to_score})
        print(f"Scoring {len(to_score)} replies from {len(new_sessions)} session(s)...")
        results = existing + score_rows(to_score)
        write_csv(args.results, results)
        print(f"Wrote {args.results}")
    else:
        print("All sessions already scored (use --all to re-score).")
        results = existing

    summary = build_summary(results)
    args.summary.write_text(summary, encoding="utf-8")
    # The summary is only written to the file, not printed, so the terminal
    # stays clean. Open warmth_summary.txt to read it.
    print(f"Wrote {args.summary}")


if __name__ == "__main__":
    main()
