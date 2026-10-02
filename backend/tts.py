"""
tts.py
Loads the full Chatterbox model once and exposes a function to generate
speech from text, using a fixed reference voice for cloning.
Long text is split into chunks (the model has a ~300 char limit per
call) and the resulting audio is stitched together.
Each call produces a new, uniquely numbered file so earlier replies
in the conversation are never overwritten.
"""

import re
import itertools
from pathlib import Path

import torch
import torchaudio as ta
from chatterbox.tts import ChatterboxTTS

VOICE_FILE = str(Path(__file__).parent / "voice" / "reference.wav")
AUDIO_OUTPUT_DIR = Path(__file__).parent / "static" / "audio"
AUDIO_OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

EXAGGERATION = 0.5
CFG_WEIGHT = 0.6
MAX_CHARS_PER_CHUNK = 250

print("Loading Chatterbox...")
tts_model = ChatterboxTTS.from_pretrained(device="cpu")
print("Chatterbox loaded!")

# simple incrementing counter so each reply in a session gets its own file
_reply_counter = itertools.count(1)


def split_into_chunks(text: str, max_chars: int = MAX_CHARS_PER_CHUNK) -> list[str]:
    sentences = re.split(r'(?<=[.!?])\s+', text.strip())

    chunks = []
    current = ""

    for sentence in sentences:
        candidate = f"{current} {sentence}".strip() if current else sentence

        if len(candidate) <= max_chars:
            current = candidate
        else:
            if current:
                chunks.append(current)
            current = sentence

    if current:
        chunks.append(current)

    return chunks


def generate_speech(text: str) -> str:
    """
    Generates speech for the given text using the reference voice.
    Each call saves to a new file (reply_1.wav, reply_2.wav, ...) so
    earlier audio in the same session is never overwritten.
    Returns the filename (not full path) so the caller can build a URL.
    """
    chunks = split_into_chunks(text)

    wav_segments = []
    for chunk in chunks:
        wav = tts_model.generate(
            chunk,
            audio_prompt_path=VOICE_FILE,
            exaggeration=EXAGGERATION,
            cfg_weight=CFG_WEIGHT
        )
        wav_segments.append(wav)

    full_wav = torch.cat(wav_segments, dim=-1) if len(wav_segments) > 1 else wav_segments[0]

    filename = f"reply_{next(_reply_counter)}.wav"
    output_path = AUDIO_OUTPUT_DIR / filename
    ta.save(str(output_path), full_wav, tts_model.sr)

    return filename