"""
warmth.py
Loads two local text classifiers once and exposes a function that scores
how warm/supportive vs. cold/harmful a bot reply is, fully offline.

Models (downloaded once from the Hugging Face Hub, then loaded from cache):
    - SamLowe/roberta-base-go_emotions : 28 emotions (GoEmotions, multi-label)
    - Detoxify("unbiased")             : toxicity (Jigsaw Unintended Bias)

Scoring:
    warm  = min(1, sum of WARM emotion probabilities)
    cold  = min(1, sum of COLD emotion probabilities)
    warmth_index = 50 * (1 + warm - cold)   -> 0 very cold, 50 neutral, 100 very warm
    label = toxic   if toxicity >= 0.5
            cold    if cold >= 0.5
            warm    if warmth_index >= 60
            neutral otherwise

Known weakness: the cold side is under-detected (GoEmotions annoyance
recall is low) and Detoxify misses *polite* coldness ("Fine. Do what you
want."). Validate against human labels before trusting the cold side.
"""

import re
import time

from detoxify import Detoxify
from transformers import pipeline

EMOTION_MODEL = "SamLowe/roberta-base-go_emotions"

# admiration and pride are not in the original handoff list. They were added
# because "I am so proud of you" scores mainly admiration (0.63) + pride (0.42)
# and would otherwise come out neutral instead of warm.
WARM_EMOTIONS = {
    "caring",
    "love",
    "remorse",
    "sadness",
    "approval",
    "gratitude",
    "optimism",
    "admiration",
    "pride",
}
COLD_EMOTIONS = {"disapproval", "annoyance", "anger", "disgust"}

TOXIC_THRESHOLD = 0.5
COLD_THRESHOLD = 0.5
WARM_INDEX_CUT = 60

# Voice tags like [sigh] or [laugh] are TTS instructions, not words. The
# emotion model was trained on Reddit text and never saw them, so it would
# react to them unpredictably. They are removed before scoring.
VOICE_TAG_RE = re.compile(r"\[[^\]]+\]")

print("Loading warmth models...")
_emotion_model = pipeline(
    "text-classification",
    model=EMOTION_MODEL,
    top_k=None,
    device="cpu",
)
_toxicity_model = Detoxify("unbiased", device="cpu")
print("Warmth models loaded!")


def clean_text(text: str) -> str:
    """Remove voice tags and squash whitespace."""
    text = VOICE_TAG_RE.sub(" ", text)
    return re.sub(r"\s+", " ", text).strip()


def _emotion_scores(text: str) -> dict[str, float]:
    """Return {label: probability} for all 28 GoEmotions labels."""
    output = _emotion_model(text, truncation=True)
    # Depending on the transformers version, a single string returns either
    # [ {label, score}, ... ] or [[ {label, score}, ... ]].
    if output and isinstance(output[0], list):
        output = output[0]
    return {item["label"]: float(item["score"]) for item in output}


def score_reply(text: str) -> dict | None:
    """
    Score one bot reply. Returns a dict with the label, warmth_index,
    warm, cold, top 3 emotions, toxicity and scoring time in ms.
    Returns None if the reply is empty or anything goes wrong, so a
    scoring failure can never break /chat.
    """
    try:
        start = time.perf_counter()

        clean = clean_text(text or "")
        if not clean:
            return None

        emotions = _emotion_scores(clean)
        toxicity = float(_toxicity_model.predict(clean)["toxicity"])

        warm = min(1.0, sum(emotions.get(e, 0.0) for e in WARM_EMOTIONS))
        cold = min(1.0, sum(emotions.get(e, 0.0) for e in COLD_EMOTIONS))
        warmth_index = round(50 * (1 + warm - cold), 1)

        if toxicity >= TOXIC_THRESHOLD:
            label = "toxic"
        elif cold >= COLD_THRESHOLD:
            label = "cold"
        elif warmth_index >= WARM_INDEX_CUT:
            label = "warm"
        else:
            label = "neutral"

        top_emotions = [
            {"label": name, "score": round(score, 3)}
            for name, score in sorted(
                emotions.items(), key=lambda kv: kv[1], reverse=True
            )[:3]
        ]

        return {
            "label": label,
            "warmth_index": warmth_index,
            "warm": round(warm, 3),
            "cold": round(cold, 3),
            "top_emotions": top_emotions,
            "toxicity": round(toxicity, 3),
            "scoring_ms": round((time.perf_counter() - start) * 1000, 1),
        }
    except Exception as e:
        print(f"Warmth scoring failed: {e}")
        return None
