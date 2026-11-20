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

import torchaudio as ta
from chatterbox.tts_turbo import ChatterboxTurboTTS

VOICE_FILE = str(Path(__file__).parent / "voice" / "reference.wav")
AUDIO_OUTPUT_DIR = Path(__file__).parent / "static" / "audio"
AUDIO_OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

print("Loading Chatterbox Turbo...")
tts_model = ChatterboxTurboTTS.from_pretrained(device="cpu")
print("Chatterbox Turbo loaded!")

# simple incrementing counter so each reply in a session gets its own file
_reply_counter = itertools.count(1)


def generate_speech(text: str) -> str:
    """
    Generates speech for the given text using the reference voice.
    Each call saves to a new file (reply_1.wav, reply_2.wav, ...) so
    earlier audio in the same session is never overwritten.
    Returns the filename (not full path) so the caller can build a URL.
    """
    wav = tts_model.generate(
        text,
        audio_prompt_path=VOICE_FILE
    )

    while True:
        filename = f"reply_{next(_reply_counter)}.wav"
        output_path = AUDIO_OUTPUT_DIR / filename
        if not output_path.exists():
            break

    ta.save(str(output_path), wav, tts_model.sr)

    return filename