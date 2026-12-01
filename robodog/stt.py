"""Speech input (bonus): a spoken English command -> text -> the Task 3 parser.

Owner: Student A — Chen ZiHan (Bonus: speech input)

Pipeline:
    microphone (WSLg PulseAudio) --wav--> SpeechToText.transcribe() --text--> ChatInterface.handle()
The transcription is printed as
    [STT] text="walk forward for three seconds" latency=1.4 s backend=gemini
and then goes through exactly the same CommandParser path as a typed command, so
nothing downstream (validation, executor, navigator) changes.

Two backends, chosen with --stt-backend:
  gemini  (default) Gemini accepts audio parts directly, so speech needs NO extra
          Python package and no model download - it reuses GEMINI_API_KEY.
  whisper (optional, fully offline) faster-whisper if it is installed; it is not a
          hard dependency because the lab machine has no GPU and the wheel is large.

Recording uses the tools already present in the distro (parecord / arecord); WSLg
exposes the Windows microphone through /mnt/wslg/PulseServer. If no microphone is
reachable, use --audio FILE.wav to feed a pre-recorded command instead (record it on
the Windows side - Voice Recorder, or ffmpeg - and point at the .wav).
"""
from __future__ import annotations

import os
import shutil
import subprocess
import time
import wave
from dataclasses import dataclass
from pathlib import Path

from robodog.log import log

DEFAULT_SECONDS = 5.0
SAMPLE_RATE = 16000
TRANSCRIBE_PROMPT = (
    "This is a short spoken command for a robot dog, in English. "
    "Write down exactly what was said, as plain text. "
    "Output only the transcription: no quotes, no punctuation commentary, no explanation. "
    "If the audio contains no intelligible speech, output exactly: <no speech>"
)


@dataclass
class Transcript:
    text: str = ""
    latency_s: float = 0.0
    backend: str = ""
    error: str = ""
    cost_usd: float = 0.0

    def stt_line(self):
        return (f'[STT] text="{self.text}" latency={self.latency_s:.1f} s '
                f"backend={self.backend}")


# ----------------------------------------------------------------- recording
def _wav_duration(path) -> float:
    try:
        with wave.open(str(path), "rb") as w:
            return w.getnframes() / float(w.getframerate() or 1)
    except Exception:
        return 0.0


def record_wav(path, seconds=DEFAULT_SECONDS, rate=SAMPLE_RATE) -> str:
    """Record `seconds` of mono audio to `path`. Returns "" on success, else an error string."""
    path = str(path)
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    if shutil.which("parecord"):
        cmd = ["parecord", "--channels=1", f"--rate={rate}", "--file-format=wav", path]
        try:
            p = subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
            try:
                p.wait(timeout=seconds)
            except subprocess.TimeoutExpired:
                p.terminate()                       # normal path: stop after `seconds`
                try:
                    p.wait(timeout=3)
                except subprocess.TimeoutExpired:
                    p.kill()
            if _wav_duration(path) > 0.2:
                return ""
            err = (p.stderr.read().decode(errors="replace").strip() if p.stderr else "")
            last = err.splitlines()[-1] if err else "empty recording"
            return f"parecord: {last[:160]}"
        except Exception as exc:
            return f"parecord: {type(exc).__name__}: {exc}"
    if shutil.which("arecord"):
        cmd = ["arecord", "-q", "-f", "S16_LE", "-r", str(rate), "-c", "1",
               "-d", str(int(round(seconds))), path]
        r = subprocess.run(cmd, capture_output=True, text=True)
        if r.returncode == 0 and _wav_duration(path) > 0.2:
            return ""
        return f"arecord: {(r.stderr or '').strip().splitlines()[-1][:160] if r.stderr else 'failed'}"
    return "no recorder found (install pulseaudio-utils or alsa-utils, or use --audio FILE.wav)"


def microphone_available() -> bool:
    """True if a PulseAudio source looks reachable (WSLg forwards the Windows mic)."""
    if not (shutil.which("parecord") or shutil.which("arecord")):
        return False
    if shutil.which("pactl"):
        try:
            r = subprocess.run(["pactl", "list", "short", "sources"],
                               capture_output=True, text=True, timeout=5)
            return r.returncode == 0 and bool(r.stdout.strip())
        except Exception:
            return False
    return True


# ----------------------------------------------------------------- backends
class GeminiSTT:
    """Transcribe with Gemini (audio part). No extra package, no model download."""
    name = "gemini"
    # audio is billed as input tokens at the text rate for flash-lite
    PRICE_IN, PRICE_OUT = 0.25, 1.50

    def __init__(self, model="gemini-3.1-flash-lite", timeout_s=60):
        from google import genai
        from google.genai import types
        key = os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")
        if not key:
            raise RuntimeError("GEMINI_API_KEY is not set (needed by the gemini STT backend)")
        self.client = genai.Client(api_key=key,
                                   http_options=types.HttpOptions(timeout=timeout_s * 1000))
        self.model = model

    def transcribe(self, wav_path) -> Transcript:
        from google.genai import types
        data = Path(wav_path).read_bytes()
        t0 = time.perf_counter()
        try:
            r = self.client.models.generate_content(
                model=self.model,
                contents=[types.Part.from_bytes(data=data, mime_type="audio/wav"),
                          types.Part(text=TRANSCRIBE_PROMPT)],
                config=types.GenerateContentConfig(temperature=0.0),
            )
        except Exception as exc:
            return Transcript(backend=self.name, latency_s=time.perf_counter() - t0,
                              error=f"{type(exc).__name__}: {str(exc)[:160]}")
        lat = time.perf_counter() - t0
        u = r.usage_metadata
        tin = (u.prompt_token_count or 0) if u else 0
        tout = (u.candidates_token_count or 0) if u else 0
        text = (r.text or "").strip().strip('"')
        if text == "<no speech>":
            return Transcript(backend=self.name, latency_s=lat, error="no speech detected")
        return Transcript(text=text, latency_s=lat, backend=self.name,
                          cost_usd=(tin * self.PRICE_IN + tout * self.PRICE_OUT) / 1e6)


class WhisperSTT:
    """Fully offline transcription with faster-whisper (optional dependency)."""
    name = "whisper"

    def __init__(self, model_size="base.en"):
        from faster_whisper import WhisperModel          # noqa: F401  (optional)
        self.model = WhisperModel(model_size, device="cpu", compute_type="int8")
        self.model_size = model_size

    def transcribe(self, wav_path) -> Transcript:
        t0 = time.perf_counter()
        try:
            segments, _info = self.model.transcribe(str(wav_path), language="en", beam_size=1)
            text = " ".join(s.text.strip() for s in segments).strip()
        except Exception as exc:
            return Transcript(backend=self.name, latency_s=time.perf_counter() - t0,
                              error=f"{type(exc).__name__}: {str(exc)[:160]}")
        lat = time.perf_counter() - t0
        if not text:
            return Transcript(backend=self.name, latency_s=lat, error="no speech detected")
        return Transcript(text=text, latency_s=lat, backend=f"{self.name}/{self.model_size}")


def make_backend(spec="gemini"):
    """'gemini[:model]' or 'whisper[:size]'."""
    kind, _, arg = (spec or "gemini").partition(":")
    if kind == "gemini":
        return GeminiSTT(arg or "gemini-3.1-flash-lite")
    if kind == "whisper":
        return WhisperSTT(arg or "base.en")
    raise ValueError(f"unknown STT backend {spec!r}")


# ----------------------------------------------------------------- front end
class SpeechInput:
    """record -> transcribe -> text, with [STT] logging. Used by main.py --speech."""

    def __init__(self, backend="gemini", seconds=DEFAULT_SECONDS, wav_dir=None):
        self.backend = make_backend(backend)
        self.seconds = float(seconds)
        self.wav_dir = Path(wav_dir) if wav_dir else Path("results/speech")
        self.history = []          # Transcript records (evidence / evaluation)

    def transcribe_file(self, wav_path) -> Transcript:
        tr = self.backend.transcribe(wav_path)
        self.history.append(tr)
        if tr.error:
            log(f"[STT] failed: {tr.error}")
        else:
            log(tr.stt_line())
        return tr

    def listen(self, seconds=None) -> Transcript:
        """Record from the microphone, then transcribe."""
        secs = float(seconds or self.seconds)
        self.wav_dir.mkdir(parents=True, exist_ok=True)
        wav = self.wav_dir / f"cmd_{len(self.history) + 1:02d}.wav"
        log(f"[STT] listening for {secs:.0f} s ... speak now")
        err = record_wav(wav, secs)
        if err:
            log(f"[STT] microphone unavailable: {err}")
            tr = Transcript(backend=self.backend.name, error=err)
            self.history.append(tr)
            return tr
        log(f"[STT] captured {_wav_duration(wav):.1f} s -> transcribing")
        return self.transcribe_file(wav)
