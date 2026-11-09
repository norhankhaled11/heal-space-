"""
prepare_reference.py
One-time step: transcribes reference.wav with Whisper and writes
reference_text.txt, the text every TTS model will be asked to speak.

Run inside the HealSpace venv:   python prepare_reference.py
Then OPEN reference_text.txt and fix any mistakes.
"""

from pathlib import Path

from faster_whisper import WhisperModel

HERE = Path(__file__).parent
REFERENCE_WAV = HERE / "reference.wav"
OUTPUT = HERE / "reference_text.txt"

if not REFERENCE_WAV.exists():
    raise SystemExit(f"Put your reference clip at {REFERENCE_WAV}")

if OUTPUT.exists():
    raise SystemExit(f"{OUTPUT.name} already exists, not overwriting it. "
                     "Delete it first if you want a fresh transcription.")

model = WhisperModel("small", device="cpu", compute_type="int8")
segments, _ = model.transcribe(str(REFERENCE_WAV), language="en", beam_size=5)
text = " ".join(segment.text.strip() for segment in segments)

OUTPUT.write_text(text, encoding="utf-8")
print(f"Saved {OUTPUT}\n\n{text}\n")
print("Now open reference_text.txt and correct anything Whisper got wrong.")