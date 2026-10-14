"""
eval_query_enhancer.py
Measures whether query_enhancer.py actually improves retrieval, and
what it costs in latency. Run this BEFORE deciding to keep the agent.

Usage:
    python eval_query_enhancer.py
"""

from retrieve import retrieve
from query_enhancer import enhance_query

TEST_CASES = [
    {"message": "I don't know, none of this matters anymore", "role_to_play": "estranged father"},
    {"message": "Why didn't you ever call me back then?", "role_to_play": "estranged father"},
    {"message": "I just feel so guilty about everything that happened", "role_to_play": "deceased mother"},
    {"message": "You always said you'd protect me", "role_to_play": "abusive former partner"},
    {"message": "I'm scared to even say this out loud", "role_to_play": "childhood bully"},
    {"message": "Stop acting like you care now", "role_to_play": "estranged father"},
]

TECHNIQUE_KEYWORDS = ["psychodrama", "sociometry", "moreno", "acting-in", "drama"]


def is_technique_source(source: str) -> bool:
    s = source.lower()
    return any(kw in s for kw in TECHNIQUE_KEYWORDS)


def run_case(case: dict, top_k: int = 3) -> dict:
    message = case["message"]
    role_to_play = case["role_to_play"]
    diagnosis = case.get("diagnosis")
    background = case.get("background")

    raw_hits = retrieve(message, top_k=top_k)

    try:
        enhanced_query, elapsed = enhance_query(message, role_to_play, diagnosis, background)
        enhanced_hits = retrieve(enhanced_query, top_k=top_k)
        success = True
    except Exception:
        enhanced_query = None
        elapsed = None
        enhanced_hits = raw_hits
        success = False

    return {
        "message": message,
        "raw_hits": raw_hits,
        "enhanced_query": enhanced_query,
        "enhanced_hits": enhanced_hits,
        "elapsed": elapsed,
        "success": success,
    }


def summarize(results: list[dict]) -> None:
    print("\n" + "=" * 70)
    print("SUMMARY")
    print("=" * 70)

    successes = [r for r in results if r["success"]]
    failures = [r for r in results if not r["success"]]

    print(f"Enhancer succeeded: {len(successes)}/{len(results)}")
    if failures:
        print(f"Enhancer FAILED on {len(failures)} case(s) -- check timeout/Ollama availability")

    if successes:
        avg_latency = sum(r["elapsed"] for r in successes) / len(successes)
        print(f"Average enhancer latency: {avg_latency:.3f}s")

    def avg_score(hits_key):
        all_scores = [h["score"] for r in results for h in r[hits_key]]
        return sum(all_scores) / len(all_scores) if all_scores else 0.0

    def technique_pct(hits_key):
        all_hits = [h for r in results for h in r[hits_key]]
        if not all_hits:
            return 0.0
        technique_count = sum(1 for h in all_hits if is_technique_source(h["source"]))
        return 100 * technique_count / len(all_hits)

    print(f"\nAvg retrieval score -- raw query:      {avg_score('raw_hits'):.3f}")
    print(f"Avg retrieval score -- enhanced query:  {avg_score('enhanced_hits'):.3f}")
    print(f"\n% technique-source hits -- raw query:      {technique_pct('raw_hits'):.1f}%")
    print(f"% technique-source hits -- enhanced query:  {technique_pct('enhanced_hits'):.1f}%")

    print("\n" + "-" * 70)
    print("Read this as: did the enhanced query pull a higher share of hits")
    print("from actual technique sources, and was the score meaningfully")
    print("higher -- relative to the latency cost above? Eyeball the")
    print("per-case detail below too; the score/percentage are proxies,")
    print("not proof of better *response* quality.")
    print("-" * 70)


def main():
    results = []
    for case in TEST_CASES:
        print(f"\n{'='*70}\nPatient: {case['message']!r}  (role: {case['role_to_play']})")
        r = run_case(case)
        results.append(r)

        if r["success"]:
            print(f"Enhanced query ({r['elapsed']:.3f}s): {r['enhanced_query']!r}")
        else:
            print("Enhancer failed -- used raw message as fallback")

        print("\n  RAW query top hits:")
        for h in r["raw_hits"]:
            print(f"    [{h['score']:.3f}] {h['source']}")

        print("  ENHANCED query top hits:")
        for h in r["enhanced_hits"]:
            print(f"    [{h['score']:.3f}] {h['source']}")

    summarize(results)


if __name__ == "__main__":
    main()