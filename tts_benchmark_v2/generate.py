"""
generate.py
Runs ONE TTS model over the sentences of reference_text.txt (what you say in
reference.wav), times every call, and saves the audio + meta.json.

Run it inside the venv of the model you are testing:
    python generate.py --model chatterbox_turbo
"""

import argparse
import json
import re
import time
from pathlib import Path

import numpy as np
import soundfile as sf

try:
    import psutil
except ImportError:
    psutil = None

HERE = Path(__file__).parent
REFERENCE_WAV = HERE / "reference.wav"
REFERENCE_TEXT_FILE = HERE / "reference_text.txt"
OVERRIDE_FILE = HERE / "test_sentences.txt"    # optional, one sentence per line
DEVICE = "cpu"

WARMUP_TEXT = "This is a short warm up sentence."


def load_sentences():
    if OVERRIDE_FILE.exists():
        lines = OVERRIDE_FILE.read_text(encoding="utf-8").splitlines()
        return [line.strip() for line in lines if line.strip()]

    if not REFERENCE_TEXT_FILE.exists():
        raise SystemExit("Run `python prepare_reference.py` first "
                         "(or create reference_text.txt yourself).")

    text = " ".join(REFERENCE_TEXT_FILE.read_text(encoding="utf-8").split())
    sentences = re.split(r"(?<=[.!?])\s+", text)
    return [s for s in sentences if s]


# ---------------------------------------------------------------------------
# Model adapters: each returns synth(text) -> (float numpy array, sample_rate)
# Imports are inside the functions so each venv only needs its own library.
# ---------------------------------------------------------------------------

def load_chatterbox_turbo():
    from chatterbox.tts_turbo import ChatterboxTurboTTS

    model = ChatterboxTurboTTS.from_pretrained(device=DEVICE)

    def synth(text):
        wav = model.generate(text, audio_prompt_path=str(REFERENCE_WAV))
        return wav.squeeze().cpu().numpy(), model.sr

    return synth


def load_chatterbox_full():
    from chatterbox.tts import ChatterboxTTS

    model = ChatterboxTTS.from_pretrained(device=DEVICE)

    def synth(text):
        wav = model.generate(
            text,
            audio_prompt_path=str(REFERENCE_WAV),
            exaggeration=0.5,   # library defaults
            cfg_weight=0.5,
        )
        return wav.squeeze().cpu().numpy(), model.sr

    return synth


def load_xtts_v2():
    import os
    os.environ["COQUI_TOS_AGREED"] = "1"   # skips the license prompt
    from TTS.api import TTS

    tts = TTS("tts_models/multilingual/multi-dataset/xtts_v2").to(DEVICE)

    def synth(text):
        wav = tts.tts(text=text, speaker_wav=str(REFERENCE_WAV), language="en")
        return np.asarray(wav, dtype=np.float32), tts.synthesizer.output_sample_rate

    return synth


def load_f5_tts():
    from f5_tts.api import F5TTS

    f5 = F5TTS(device=DEVICE)

    def synth(text):
        # ref_text="" lets F5 transcribe the reference itself, which avoids a
        # text/audio mismatch if it trims a long reference clip
        wav, sr, _ = f5.infer(
            ref_file=str(REFERENCE_WAV),
            ref_text="",
            gen_text=text,
        )
        return np.asarray(wav, dtype=np.float32), sr

    return synth


# --- Template: add any other model the same way -----------------------------
# def load_my_model():
#     from my_library import MyTTS
#     model = MyTTS(...)
#     def synth(text):
#         ...
#         return numpy_float_array, sample_rate
#     return synth

MODELS = {
    "chatterbox_turbo": load_chatterbox_turbo,
    "chatterbox_full": load_chatterbox_full,
    "xtts_v2": load_xtts_v2,
    "f5_tts": load_f5_tts,
}


def peak_ram_mb():
    if psutil is None:
        return None
    mem = psutil.Process().memory_info()
    return round(getattr(mem, "peak_wset", mem.rss) / 1e6)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True, choices=sorted(MODELS))
    args = parser.parse_args()

    if not REFERENCE_WAV.exists():
        raise SystemExit(f"Put your reference clip at {REFERENCE_WAV}")

    sentences = load_sentences()
    print(f"{len(sentences)} sentences to speak.")

    out_dir = HERE / "results" / args.model
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"Loading {args.model} ...")
    start = time.perf_counter()
    synth = MODELS[args.model]()
    load_time = time.perf_counter() - start
    print(f"Loaded in {load_time:.1f}s. Warming up (not timed) ...")
    synth(WARMUP_TEXT)

    clips = []
    for i, text in enumerate(sentences, start=1):
        start = time.perf_counter()
        audio, sr = synth(text)
        latency = time.perf_counter() - start

        audio = np.asarray(audio, dtype=np.float32)
        filename = f"s{i:02d}.wav"
        sf.write(str(out_dir / filename), audio, sr)

        duration = len(audio) / sr
        clips.append({
            "id": i,
            "text": text,
            "file": filename,
            "latency_s": latency,
            "audio_s": duration,
        })
        print(f"[{i}/{len(sentences)}] latency {latency:5.1f}s | "
              f"audio {duration:4.1f}s | RTF {latency / duration:.2f}")

    meta = {
        "model": args.model,
        "device": DEVICE,
        "load_time_s": load_time,
        "peak_ram_mb": peak_ram_mb(),
        "clips": clips,
    }
    (out_dir / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")

    total_latency = sum(c["latency_s"] for c in clips)
    total_audio = sum(c["audio_s"] for c in clips)
    print(f"\n{args.model}: avg latency {total_latency / len(clips):.1f}s, "
          f"RTF {total_latency / total_audio:.2f}, peak RAM {meta['peak_ram_mb']} MB")
    print(f"Saved to {out_dir}")


if __name__ == "__main__":
    main()