"""
tts.py
Loads Chatterbox Turbo once and exposes a function to generate speech
from text, using a fixed reference voice for cloning. Supports
paralinguistic tags like [laugh], [sigh], etc.
Each call produces a new, uniquely numbered file so earlier replies
in the conversation are never overwritten.
"""

import itertools
from pathlib import Path

import numpy as np
import torchaudio as ta
from chatterbox.tts_turbo import ChatterboxTurboTTS

VOICE_FILE = str(Path(__file__).parent / "voice" / "reference.wav")
AUDIO_OUTPUT_DIR = Path(__file__).parent / "static" / "audio"
AUDIO_OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

print("Loading Chatterbox Turbo...")
tts_model = ChatterboxTurboTTS.from_pretrained(device="cpu")

# Fix for "expected scalar type Double but found Float": Chatterbox's
# loudness normalisation multiplies the reference audio by a float64 gain,
# which on NumPy 2 turns the whole array into float64. Cast it back to float32.
_orig_norm_loudness = tts_model.norm_loudness


def _norm_loudness_float32(wav, sr, **kwargs):
    return np.asarray(_orig_norm_loudness(wav, sr, **kwargs), dtype=np.float32)


tts_model.norm_loudness = _norm_loudness_float32

# Process the reference voice once at startup instead of on every reply.
tts_model.prepare_conditionals(VOICE_FILE)
print("Chatterbox Turbo loaded!")

# simple incrementing counter so each reply in a session gets its own file
_reply_counter = itertools.count(1)


def generate_speech(text: str) -> str:
    """
    Generates speech for the given text using the reference voice
    (prepared once at startup).
    Each call saves to a new file (reply_1.wav, reply_2.wav, ...) so
    earlier audio in the same session is never overwritten.
    Returns the filename (not full path) so the caller can build a URL.
    """
    wav = tts_model.generate(text)

    while True:
        filename = f"reply_{next(_reply_counter)}.wav"
        output_path = AUDIO_OUTPUT_DIR / filename
        if not output_path.exists():
            break

    ta.save(str(output_path), wav, tts_model.sr)

    return filename
