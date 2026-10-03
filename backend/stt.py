"""
stt.py
Loads a local Whisper model once and exposes a function to transcribe
recorded audio to text, fully offline via faster-whisper.
"""

from faster_whisper import WhisperModel

MODEL_SIZE = "base"

print("Loading Whisper...")
stt_model = WhisperModel(MODEL_SIZE, device="cpu", compute_type="int8")
print("Whisper loaded!")


def transcribe_audio(audio_path: str) -> str:
    """
    Transcribes the given audio file to text.
    Returns the transcribed text, stripped of leading/trailing whitespace.
    """
    segments, _ = stt_model.transcribe(audio_path)
    text = " ".join(segment.text for segment in segments)
    return text.strip()