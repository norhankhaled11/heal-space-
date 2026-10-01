"""
tts.py
Loads Chatterbox Turbo once and exposes a function to generate speech
from text, using a fixed reference voice for cloning.
"""

from pathlib import Path

import torchaudio as ta
from chatterbox.tts_turbo import ChatterboxTurboTTS

VOICE_FILE = str(Path(__file__).parent / "voice" / "reference.wav")
AUDIO_OUTPUT_DIR = Path(__file__).parent / "static" / "audio"
AUDIO_OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

##THESE PARAMETERS CAN BE TWEAKED TO CHANGE THE SPEECH STYLE
EXAGGERATION = 0.5 #How exaggerated the speech is  # Higher = more expressive; too high can sound exaggerated/unnatural
CFG_WEIGHT = 0.5 #How adherent it is to the reference voice  # Higher = stronger conditioning; too high can affect pacing/naturalness

print("Loading Chatterbox Turbo...")
tts_model = ChatterboxTurboTTS.from_pretrained(device="cpu")
print("Chatterbox Turbo loaded!")


def generate_speech(text: str, filename: str = "reply.wav") -> str:
    """
    Generates speech for the given text using the reference voice.
    Returns the filename (not full path) so the caller can build a URL.
    """
    wav = tts_model.generate(
        text,
        audio_prompt_path=VOICE_FILE,
        exaggeration=EXAGGERATION,
        cfg_weight=CFG_WEIGHT
    )

    output_path = AUDIO_OUTPUT_DIR / filename
    ta.save(str(output_path), wav, tts_model.sr)

    return filename