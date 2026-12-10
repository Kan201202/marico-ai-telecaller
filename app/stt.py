"""Speech-to-text tuned for Marico orders: local Whisper (faster-whisper) with catalogue biasing.

Chrome's built-in recogniser is a general model: it does not know "Saffola" or "Livon",
and it turns "das pack" into "10 lakh". Here the open-source Whisper model runs on our
own machine and is *biased* towards the order vocabulary in two ways:

  1. initial_prompt - an example order sentence that contains every brand, variant,
     pack size and unit word, written in Roman Hinglish. Whisper continues in the
     style and spelling of its prompt, so brand names come out spelled right and
     Hindi comes out in Roman script that our parser understands.
  2. hotwords - the brand and variant names, boosted again during decoding.

This is contextual biasing, not fine-tuning: no training data is needed. The
production path (in the roadmap) is to fine-tune Whisper or an IndicConformer
model with LoRA on recorded retailer calls once calls are being made.

Two engines, same vocabulary biasing:
  groq   - Whisper large-v3-turbo on Groq's free API (set GROQ_API_KEY in .env); ~0.5 s per turn
  local  - faster-whisper "small" on this machine's CPU; no key, no internet, ~3-4 s per turn

    python -m app.stt some.wav [hi-IN|en-IN]   transcribe a file (prints text and timing)
"""
from __future__ import annotations

import io
import os
import threading
import time
import wave

import numpy as np

from app import config  # noqa: F401  (loads .env, so GROQ_API_KEY is visible)

GROQ_KEY = os.getenv("GROQ_API_KEY", "")
ENGINE = os.getenv("MARICO_STT_ENGINE", "groq" if GROQ_KEY else "local")
# large-v3 heard "ke das piece" where turbo heard "k dos piece" (test clips, 9 Dec); ~0.7-1.4 s vs ~0.65 s
GROQ_MODEL = os.getenv("MARICO_GROQ_STT_MODEL", "whisper-large-v3")
GROQ_URL = "https://api.groq.com/openai/v1/audio/transcriptions"
# On a laptop CPU, large-v3-turbo took ~30 s per sentence; "small" with 4 threads ~3.8 s (benchmarked 9 Dec).
MODEL_NAME = os.getenv("MARICO_WHISPER_MODEL", "small")
BEAM = int(os.getenv("MARICO_WHISPER_BEAM", "1"))   # greedy: ~2x faster on CPU; the prompt does the biasing
CPU_THREADS = int(os.getenv("MARICO_WHISPER_THREADS", "4"))   # more threads was slower on hybrid P/E-core CPUs
_model = None
_lock = threading.Lock()

HOTWORDS = ("Marico Parachute Advansed Jasmine Aloe Vera Saffola Gold Active Oats Masala Honey Peanut Butter "
            "Livon Serum Set Wet Gel Deodorant Nihar Naturals Hair Cream")

PROMPTS = {
    "hi": ("Marico ka order. Haan ji, Parachute coconut oil 500 ml ke das piece, Saffola Gold 1 litre ke paanch, "
           "Saffola Oats, Saffola Masala Oats, Saffola Honey, Saffola Peanut Butter, Saffola Active, Livon Serum, "
           "Set Wet hair gel, Set Wet deodorant, Parachute Advansed Jasmine, Aloe Vera, Parachute hair cream, "
           "Nihar Naturals. Do box, bees packet, ek dozen, peti. Nahi, das ki jagah pandrah kar do. Bas itna hi."),
    "en": ("Marico order. Yes, ten pieces of Parachute coconut oil 500 ml, five Saffola Gold 1 litre, Saffola Oats, "
           "Saffola Masala Oats, Saffola Honey, Saffola Peanut Butter, Saffola Active, Livon Serum, Set Wet hair gel, "
           "Set Wet deodorant, Parachute Advansed Jasmine, Aloe Vera, Parachute hair cream, Nihar Naturals. "
           "Two boxes, twenty packets, one dozen. No, make it fifteen instead of ten. That's all."),
}


def model():
    global _model
    with _lock:
        if _model is None:
            from faster_whisper import WhisperModel
            _model = WhisperModel(MODEL_NAME, device="cpu", compute_type="int8", cpu_threads=CPU_THREADS)
    return _model


def warm_up() -> None:
    """Load the model and run one tiny decode so the first real turn is not slow."""
    if ENGINE == "groq":
        if not GROQ_KEY:
            raise RuntimeError("MARICO_STT_ENGINE=groq but GROQ_API_KEY is not set")
        return
    transcribe_pcm(np.zeros(16000, dtype=np.float32), "hi")


def wav_to_pcm(data: bytes) -> np.ndarray:
    with wave.open(io.BytesIO(data)) as w:
        if w.getsampwidth() != 2:
            raise ValueError("expected 16-bit PCM WAV")
        rate, ch = w.getframerate(), w.getnchannels()
        pcm = np.frombuffer(w.readframes(w.getnframes()), dtype=np.int16).astype(np.float32) / 32768.0
    if ch > 1:
        pcm = pcm.reshape(-1, ch).mean(axis=1)
    if rate != 16000:   # simple linear resample; the browser already sends 16 kHz
        n = int(len(pcm) * 16000 / rate)
        pcm = np.interp(np.linspace(0, len(pcm) - 1, n), np.arange(len(pcm)), pcm).astype(np.float32)
    return pcm


def transcribe_pcm(pcm: np.ndarray, lang: str = "hi") -> dict:
    """lang: a BCP-47 code such as 'hi-IN' / 'en-IN' / 'ta-IN' (the agent's current language)."""
    lang = _norm_lang(lang)
    t0 = time.perf_counter()
    segments, info = model().transcribe(
        pcm, language=lang, task="transcribe", beam_size=BEAM, temperature=0.0,
        initial_prompt=PROMPTS.get(lang), hotwords=HOTWORDS if BEAM > 1 else None, condition_on_previous_text=False,
        vad_filter=True, vad_parameters={"min_silence_duration_ms": 300},
        no_speech_threshold=0.6, without_timestamps=True)
    parts, logprobs = [], []
    for seg in segments:
        if seg.no_speech_prob > 0.7 and seg.avg_logprob < -0.8:
            continue
        parts.append(seg.text.strip())
        logprobs.append(seg.avg_logprob)
    text = " ".join(p for p in parts if p).strip()
    prompt = PROMPTS.get(lang, "")
    if len(text) > 60 and text.rstrip(".") in prompt:   # Whisper echoing its prompt on silence/noise
        text = ""
    conf = float(np.exp(np.mean(logprobs))) if logprobs else None   # rough 0-1 confidence
    return {"text": text, "confidence": conf, "language": lang, "model": engine_name(),
            "audio_s": round(len(pcm) / 16000, 2), "ms": int((time.perf_counter() - t0) * 1000)}


# Post-correction: snap near-miss words to the catalogue's brand vocabulary ("Liven" -> "Livon",
# "Parchute" -> "Parachute", "Sett wet" -> "Set Wet"). Deterministic and cheap; runs on every engine.
VOCAB = ["Parachute", "Saffola", "Livon", "Nihar", "Naturals", "Advansed", "Jasmine", "Masala", "Serum",
         "Deodorant", "Marico", "Coconut", "Peanut", "Butter"]
BIGRAMS = {"set wet": "Set Wet", "aloe vera": "Aloe Vera"}
_COMMON = {"never", "naturally", "serious", "master", "parachuting", "liver", "lemon", "living", "saffron"}


def snap_vocab(text: str) -> str:
    import re
    from rapidfuzz import fuzz
    if not text:
        return text
    letters = [c for c in text if c.isalpha()]
    if letters and sum(c.isupper() for c in letters) / len(letters) > 0.6:   # "SAFFOLA GOLD 1 LITRE"
        text = text.lower().capitalize()
    for pat, canon in BIGRAMS.items():
        a, b = pat.split()
        text = re.sub(rf"\b{a[:2]}\w{{0,3}}[\s-]*{b[:2]}\w{{0,3}}\b",
                      lambda m: canon if fuzz.ratio(m.group(0).lower().replace("-", " "), pat) >= 75 else m.group(0),
                      text, flags=re.I)

    def fix(m):
        w = m.group(0)
        if len(w) < 4 or w.lower() in _COMMON:
            return w
        best = max(VOCAB, key=lambda v: fuzz.ratio(w.lower(), v.lower()))
        if best.lower() != w.lower() and best[0].lower() == w[0].lower() and fuzz.ratio(w.lower(), best.lower()) >= 80:
            return best
        return w
    return re.sub(r"[A-Za-z]+", fix, text)


def engine_name() -> str:
    return f"groq {GROQ_MODEL}" if ENGINE == "groq" else f"local {MODEL_NAME}"


def _norm_lang(lang: str) -> str:
    lang = (lang or "hi")[:2].lower()
    return lang if lang in ("hi", "en", "ta", "te", "kn", "ml", "mr", "gu", "bn", "pa", "or") else "hi"


def transcribe_groq(data: bytes, lang: str = "hi") -> dict:
    import httpx
    lang = _norm_lang(lang)
    t0 = time.perf_counter()
    form = {"model": GROQ_MODEL, "language": lang, "temperature": "0", "response_format": "verbose_json"}
    if PROMPTS.get(lang):
        form["prompt"] = PROMPTS[lang]
    r = httpx.post(GROQ_URL, headers={"Authorization": f"Bearer {GROQ_KEY}"}, data=form,
                   files={"file": ("turn.wav", data, "audio/wav")}, timeout=20)
    if r.status_code == 429:
        raise RuntimeError("Groq speech rate limit hit (free tier: 20 per minute) - wait a few seconds")
    if r.status_code in (401, 403):
        raise RuntimeError("Groq rejected GROQ_API_KEY")
    r.raise_for_status()
    j = r.json()
    segs = j.get("segments") or []
    keep = [sg for sg in segs if not (sg.get("no_speech_prob", 0) > 0.7 and sg.get("avg_logprob", 0) < -0.8)]
    text = " ".join(sg["text"].strip() for sg in keep).strip() if segs else (j.get("text") or "").strip()
    if len(text) > 60 and text.rstrip(".") in PROMPTS.get(lang, ""):
        text = ""
    lp = [sg["avg_logprob"] for sg in keep if "avg_logprob" in sg]
    return {"text": text, "confidence": float(np.exp(np.mean(lp))) if lp else None, "language": lang,
            "model": engine_name(), "audio_s": j.get("duration"), "ms": int((time.perf_counter() - t0) * 1000)}


def transcribe_wav(data: bytes, lang: str = "hi") -> dict:
    out = transcribe_groq(data, lang) if ENGINE == "groq" else transcribe_pcm(wav_to_pcm(data), lang)
    out["raw_text"] = out["text"]
    out["text"] = snap_vocab(out["text"])
    return out


if __name__ == "__main__":
    import sys
    if len(sys.argv) < 2:
        print(__doc__)
        raise SystemExit(1)
    lang = sys.argv[2] if len(sys.argv) > 2 else "hi"
    t = time.perf_counter()
    warm_up()
    print(f"engine {engine_name()} ready in {time.perf_counter() - t:.1f}s")
    for path in sys.argv[1:2]:
        with open(path, "rb") as f:
            print(transcribe_wav(f.read(), lang))
