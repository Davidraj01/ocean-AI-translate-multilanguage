import os, uuid, shutil, subprocess, json, asyncio, threading, time, math, re
import requests
import numpy as np
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Optional
from fastapi import FastAPI, UploadFile, File, Form, HTTPException, BackgroundTasks
from fastapi.responses import FileResponse, HTMLResponse
from fastapi.staticfiles import StaticFiles
from faster_whisper import WhisperModel
from faster_whisper.audio import decode_audio
from faster_whisper.vad import get_speech_timestamps, VadOptions
from deep_translator import GoogleTranslator
import onnx_asr
import onnxruntime as ort
import edge_tts

# CPU runtime for the parakeet-tamil-kili ONNX model (Tamil + English code-mixed speech).
try:
    from .kili_asr import OnnxASR as KiliASR
except ImportError:
    from app.kili_asr import OnnxASR as KiliASR
try:
    from . import google_engine, gemini_engine, azure_tts, clone_tts
except ImportError:
    from app import google_engine, gemini_engine, azure_tts, clone_tts

ROOT = Path(__file__).resolve().parent.parent


def _load_dotenv(path):
    # Read KEY=VALUE lines from the local .env file so keys stay out of the shell and the chat.
    # Variables already set in the environment win over .env lines.
    try:
        for line in Path(path).read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            key, value = line.split("=", 1)
            key, value = key.strip(), value.strip().strip('"').strip("'")
            if key and key not in os.environ:
                os.environ[key] = value
    except OSError:
        pass


_load_dotenv(ROOT / ".env")
UPLOADS, OUTPUTS = ROOT / "uploads", ROOT / "outputs"
UPLOADS.mkdir(exist_ok=True); OUTPUTS.mkdir(exist_ok=True)
app = FastAPI(title="OceanVoice - Multilingual Video Dubbing")
app.mount("/static", StaticFiles(directory=str(ROOT / "static")), name="static")

LANGUAGES = {
    "ta": {"name":"Tamil","voice":"ta-IN-PallaviNeural","voice_male":"ta-IN-ValluvarNeural"},
    "en": {"name":"English","voice":"en-US-JennyNeural","voice_male":"en-US-AndrewNeural"}
}

def voice_for(code, gender=""):
    # Male speech gets the male voice, female speech gets the female voice.
    info = LANGUAGES[code]
    if gender == "male" and info.get("voice_male"):
        return info["voice_male"]
    return info["voice"]
jobs = {}
# MP4 language tags need 3-letter ISO 639-2 codes.
ISO_CODES = {"ta":"tam","en":"eng"}

# --- Fast settings: tiny model, single beam, keep model loaded between jobs ---
_model = None
_model_lock = threading.Lock()
_transcribe_lock = threading.Lock()
TTS_CONCURRENCY = int(os.getenv("TTS_CONCURRENCY", "32"))
# Natural voice timing: a voice is never slowed below normal speed. A line may use up to
# VOICE_EXTRA_TIME seconds of the pause after it. A line that is still too long is sped up
# only as much as it needs (hard limit HARD_VOICE_TEMPO), so no words are cut off the line.
HARD_VOICE_TEMPO = max(1.0, float(os.getenv("DUB_HARD_TEMPO", "1.9")))
VOICE_EXTRA_TIME = max(0.0, float(os.getenv("DUB_EXTRA_TIME", "1.0")))
# Engine: "google" uses Google Cloud Speech-to-Text, Translation and Chirp 3 HD voices and needs a
# service account key. "local" uses the built-in models. "auto" picks Google when a key is set.
ENGINE_ENV = os.getenv("DUBBING_ENGINE", "auto").strip().lower()
ENGINE = ENGINE_ENV if ENGINE_ENV in ("google", "local") else ("google" if google_engine.available() else "local")
# Voice service (when the Google engine is off): Azure Speech with an official key, or the
# free Edge TTS route. "auto" uses Azure when AZURE_SPEECH_KEY and AZURE_SPEECH_REGION are set.
TTS_ENV = os.getenv("DUBBING_TTS", "auto").strip().lower()
if ENGINE == "google":
    TTS_ENGINE = "google"
elif TTS_ENV == "azure":
    TTS_ENGINE = "azure" if azure_tts.available() else "edge"
elif TTS_ENV == "edge":
    TTS_ENGINE = "edge"
else:
    TTS_ENGINE = "azure" if azure_tts.available() else "edge"
# Translator: Google Cloud (paid, with the Google engine), Gemini free API key when set,
# else the free Google Translate web call. Gemini reads the whole transcript, so the
# translation keeps context (much better for Tamil -> English).
# Gemini speech-to-text (fast, cloud) replaces the local Tamil model when a Gemini key is set.
# It transcribes about 10 s of audio in 3 s, while the local model needs 2x real time on CPU.
GEMINI_ASR_ENV = os.getenv("GEMINI_ASR", "auto").strip().lower()
GEMINI_ASR_ON = GEMINI_ASR_ENV not in ("0", "off", "false", "no") and gemini_engine.available()
GEMINI_ASR_CHUNK = float(os.getenv("GEMINI_ASR_CHUNK", "45"))
GEMINI_ASR_WORKERS = max(1, int(os.getenv("GEMINI_ASR_WORKERS", "6")))
# Round-trip score (English back to the source language) is only a log number and costs one or
# more extra cloud calls. It is off by default to keep jobs fast. Set ENGLISH_SCORE=1 to turn it on.
ENGLISH_SCORE = os.getenv("ENGLISH_SCORE", "off").strip().lower() in ("1", "on", "true", "yes")
TRANSLATOR_ENV = os.getenv("DUBBING_TRANSLATOR", "auto").strip().lower()
if TRANSLATOR_ENV in ("google", "gemini", "free"):
    TRANSLATOR = TRANSLATOR_ENV
elif ENGINE == "google":
    TRANSLATOR = "google"
elif ENGINE_ENV != "local" and gemini_engine.available():
    TRANSLATOR = "gemini"
else:
    TRANSLATOR = "free"

def get_model():
    global _model
    if _model is None:
        with _model_lock:
            if _model is None:
                _model = WhisperModel(
                    os.getenv("WHISPER_MODEL", "tiny"),
                    device=os.getenv("WHISPER_DEVICE", "cpu"),
                    compute_type=os.getenv("WHISPER_COMPUTE_TYPE", "int8"),
                    cpu_threads=int(os.getenv("WHISPER_THREADS", str(os.cpu_count() or 4))),
                )
    return _model

SR = 16000
# Tamil speech: parakeet-tamil-kili (NVIDIA Parakeet TDT fine-tuned for conversational Tamil + English).
# It keeps English words in Latin script ("AI", "IT industry", "full stack"), adds punctuation and gives
# word timestamps, so the English translation is much more accurate. Model: shrirajh/parakeet-tamil-kili.
# Set TAMIL_ASR_BACKEND=indic to use the older AI4Bharat IndicConformer model instead.
_tamil_models = []
_kili_model = None
TAMIL_BACKEND = os.getenv("TAMIL_ASR_BACKEND", "kili").strip().lower()
KILI_REPO = os.getenv("KILI_ASR_REPO", "shrirajh/parakeet-tamil-kili")
KILI_LOCAL = ROOT / "models" / "kili"
KILI_ONNX = KILI_LOCAL / "onnx"
KILI_FILES = ["onnx/encoder.onnx", "onnx/encoder.onnx.data", "onnx/dec.npz", "onnx/frontend.npz", "onnx/meta.json"]
TAMIL_MODEL = os.getenv("TAMIL_ASR_MODEL", "OpenVoiceOS/ai4bharat-indicconformer-ta-onnx")
TAMIL_WORKERS = max(1, min(4, int(os.getenv("TAMIL_ASR_WORKERS", str(os.cpu_count() or 4)))))


def get_kili_model():
    global _kili_model
    if _kili_model is None:
        with _model_lock:
            if _kili_model is None:
                from huggingface_hub import snapshot_download
                if not all((KILI_LOCAL / f).exists() for f in KILI_FILES):
                    snapshot_download(KILI_REPO, allow_patterns=KILI_FILES, local_dir=str(KILI_LOCAL))
                threads = max(1, int(os.getenv("TAMIL_ASR_THREADS", str(os.cpu_count() or 4))))
                # fp32 is accurate. onnxruntime 1.20.1 is ~7x faster than 1.3x for this model.
                precision = os.getenv("TAMIL_ASR_PRECISION", "fp32").strip() or "fp32"
                _kili_model = KiliASR(str(KILI_ONNX), threads=threads, precision=precision)
    return _kili_model


def get_tamil_models():
    global _tamil_models
    if not _tamil_models:
        with _model_lock:
            if not _tamil_models:
                threads = max(1, int(os.getenv("WHISPER_THREADS", str(os.cpu_count() or 4))) // TAMIL_WORKERS)
                so = ort.SessionOptions()
                so.intra_op_num_threads = threads
                so.inter_op_num_threads = 1
                # fp32 is faster than int8 for this model on most CPUs. Set TAMIL_ASR_QUANT=int8 to try int8.
                quant = os.getenv("TAMIL_ASR_QUANT", "").strip() or None
                _tamil_models = [
                    onnx_asr.load_model(TAMIL_MODEL, quantization=quant, sess_options=so)
                    for _ in range(TAMIL_WORKERS)
                ]
    return _tamil_models

def detect_spoken_language(wav):
    # Find out which language is spoken before choosing the speech model.
    # The first 40 seconds are enough and keep the check fast on long videos.
    audio = decode_audio(str(wav), sampling_rate=SR)
    lang, prob, _ = get_model().detect_language(audio=audio[: SR * 40], vad_filter=True, language_detection_segments=3)
    return lang or "en"

def group_words(words):
    # Group word timestamps from the speech model into subtitle-sized sentences.
    segs, cur = [], []
    for w, s, e in words:
        if cur:
            gap = s - cur[-1][2]
            dur = e - cur[0][1]
            n = len(cur)
            tlen = len(" ".join(x[0] for x in cur))
            if n >= 3 and (gap >= 0.8 or (n >= 6 and gap >= 0.5) or dur >= 13.0 or tlen >= 110):
                segs.append(cur); cur = []
        cur.append((w, s, e))
        joined = " ".join(x[0] for x in cur)
        if len(cur) >= 4 and re.search(r"[.?!]$", w) and len(joined) >= 25:
            segs.append(cur); cur = []
        elif len(joined) > 150:
            segs.append(cur); cur = []
    if cur:
        segs.append(cur)
    out = []
    for c in segs:
        txt = " ".join(x[0] for x in c)
        txt = re.sub(r"\s+([,.?!])", r"\1", txt).strip()
        if txt:
            out.append({"start": round(c[0][1], 2), "end": round(c[-1][1], 2), "text": txt})
    return out


def transcribe_tamil_kili(wav, set_progress=None, check_cancel=None):
    audio = decode_audio(str(wav), sampling_rate=SR)
    if set_progress:
        set_progress("Transcribing Tamil speech (Tamil + English model)")
    model = get_kili_model()
    if check_cancel:
        check_cancel()
    _, words = model.transcribe_words(audio)
    if check_cancel:
        check_cancel()
    return group_words(words)


def transcribe_tamil(wav, set_progress=None, check_cancel=None):
    # Use the code-mixed Tamil + English model first; fall back to IndicConformer if it fails.
    if TAMIL_BACKEND != "indic":
        try:
            segs = transcribe_tamil_kili(wav, set_progress, check_cancel)
            if segs:
                return segs
        except JobCancelled:
            raise
        except Exception:
            pass
    return transcribe_tamil_indic(wav, set_progress, check_cancel)


def transcribe_tamil_indic(wav, set_progress=None, check_cancel=None):
    # The Tamil model works best on single sentences: cut speech at pauses into chunks (max 15s)
    # and transcribe each chunk separately. Chunk start/end times become the subtitle timing.
    audio = decode_audio(str(wav), sampling_rate=SR)
    regions = get_speech_timestamps(
        audio,
        VadOptions(threshold=0.5, min_speech_duration_ms=250, min_silence_duration_ms=300, speech_pad_ms=150),
    )
    max_chunk = 15.0
    chunks = []
    for r in regions:
        s, e = r["start"] / SR, r["end"] / SR
        if chunks and e - chunks[-1][0] <= max_chunk and s - chunks[-1][1] <= 0.6:
            chunks[-1][1] = e
        else:
            chunks.append([s, e])
    final = []
    for s, e in chunks:
        n = max(1, int(math.ceil((e - s) / max_chunk)))
        step = (e - s) / n
        for i in range(n):
            final.append([s + i * step, s + (i + 1) * step])
    models = get_tamil_models()

    def run_chunk(k, s, e):
        if check_cancel:
            check_cancel()
        part = audio[int(s * SR):int(e * SR)].astype(np.float32)
        if len(part) < int(SR * 0.3):
            return None
        try:
            text = str(models[k % len(models)].recognize(part, sample_rate=SR)).strip()
        except Exception:
            return None
        if not text:
            return None
        return {"start": round(s, 2), "end": round(e, 2), "text": text}

    results = {}
    done = 0
    with ThreadPoolExecutor(max_workers=len(models)) as tp:
        futures = {tp.submit(run_chunk, k, s, e): k for k, (s, e) in enumerate(final)}
        for fut in as_completed(futures):
            done += 1
            item = fut.result()
            if item:
                results[futures[fut]] = item
            if set_progress and (done % 5 == 0 or done == len(final)):
                set_progress(f"Transcribing Tamil speech - part {done}/{len(final)}")
    return [results[k] for k in sorted(results)]

GOOGLE_CHUNK_MAX = 45.0

def transcribe_google(wav, source_code, set_progress=None, check_cancel=None):
    # Google sync recognition accepts less than 1 minute of audio, so cut the speech at pauses
    # into chunks of at most 45 s and transcribe each chunk with the chosen language.
    audio = decode_audio(str(wav), sampling_rate=SR)
    regions = get_speech_timestamps(
        audio,
        VadOptions(threshold=0.5, min_speech_duration_ms=250, min_silence_duration_ms=300, speech_pad_ms=150),
    )
    chunks = []
    for r in regions:
        s, e = r["start"] / SR, r["end"] / SR
        if chunks and e - chunks[-1][0] <= GOOGLE_CHUNK_MAX and s - chunks[-1][1] <= 0.6:
            chunks[-1][1] = e
        else:
            chunks.append([s, e])
    if not chunks and len(audio):
        dur = len(audio) / SR
        n = max(1, int(math.ceil(dur / GOOGLE_CHUNK_MAX)))
        chunks = [[i * dur / n, (i + 1) * dur / n] for i in range(n)]
    final = []
    for s, e in chunks:
        n = max(1, int(math.ceil((e - s) / GOOGLE_CHUNK_MAX)))
        step = (e - s) / n
        for i in range(n):
            final.append([s + i * step, s + (i + 1) * step])
    words = []
    for i, (s, e) in enumerate(final):
        if check_cancel:
            check_cancel()
        if set_progress:
            set_progress(f"Transcribing with Google Cloud Speech-to-Text - part {i + 1}/{len(final)}")
        part = audio[int(s * SR):int(e * SR)].astype(np.float32)
        if len(part) < int(SR * 0.05):
            continue
        _, got = google_engine.transcribe_chunk(part, source_code)
        for w, ws, we in got:
            words.append((w, ws + s, we + s))
    if not words:
        raise RuntimeError("Google Cloud Speech-to-Text returned no speech.")
    return group_words(words)

def estimate_pitch(audio, start, end):
    # Measure the median base pitch (Hz) of the speech in one line. It uses only numpy:
    # keep the range below 500 Hz where the base pitch lives, reduce to 4 kHz, then run
    # the YIN pitch test on short frames. This gives no false high pitch from music or
    # noise. Returns 0.0 when the line has no clear voiced speech.
    s = max(0, int(start * SR)); e = min(len(audio), int(end * SR))
    if e - s < int(SR * 0.3):
        return 0.0
    x = np.asarray(audio[s:e], dtype=np.float32)
    if len(x) > SR * 4:  # the speaker gender does not change inside one line
        x = x[: int(SR * 4)]
    dsr = 4000
    spec = np.fft.rfft(x)
    spec[np.fft.rfftfreq(len(x), 1.0 / SR) > 500.0] = 0
    x = np.fft.irfft(spec, len(x))[:: SR // dsr].astype(np.float32)
    win, hop = 256, 128
    tmin, tmax = int(dsr / 350), int(dsr / 70)
    frames, rms_max = [], 0.0
    for i in range(0, max(0, len(x) - win - tmax), hop):
        fr = x[i:i + win + tmax]
        r = float(np.sqrt(np.mean(fr[:win] ** 2)))
        frames.append((fr, r))
        rms_max = max(rms_max, r)
    if rms_max <= 0:
        return 0.0
    f0 = []
    for fr, r in frames:
        if r < 0.15 * rms_max:  # skip pauses
            continue
        d = np.zeros(tmax + 1)
        for tau in range(1, tmax + 1):
            diff = fr[tau:tau + win] - fr[:win]
            d[tau] = float(np.dot(diff, diff))
        cm = np.ones(tmax + 1)
        cm[1:] = d[1:] * np.arange(1, tmax + 1) / np.maximum(np.cumsum(d[1:]), 1e-12)
        tau = 0
        for t in range(tmin, tmax):
            if cm[t] < 0.25 and cm[t] <= cm[t - 1] and cm[t] <= cm[t + 1]:
                tau = t
                break
        if tau == 0:
            k = int(np.argmin(cm[tmin:tmax])) + tmin
            if cm[k] < 0.5:
                tau = k
        if tau == 0:
            continue
        f0.append(dsr / tau)
        if len(f0) >= 120:
            break
    if len(f0) < 3:
        return 0.0
    return float(np.median(f0))


def assign_genders(audio, segments, male_below=165.0, hold=1.10):
    # Give every line the voice of its speaker.
    # 1. The Gemini speech-to-text model listens to the audio and gives "male" or
    #    "female" for each line. That label is the first choice: it also works for a
    #    man with a high voice, where pitch alone looks female.
    # 2. Lines with no label (for example when the local speech model runs) use the
    #    measured base pitch. Below about 165 Hz is male speech. When all pitches form
    #    one tight group (one speaker), every line uses that voice. When low (male)
    #    and high (female) pitch groups both exist, the middle point between the two
    #    groups is the limit. A line within 10% of that limit keeps the voice of the
    #    line before, so one unclear line cannot flip the voice.
    labels = []
    for seg in segments:
        g = (seg.get("gender") or "").strip().lower()
        labels.append(g if g in ("male", "female") else "")
    if all(labels):
        for seg, g in zip(segments, labels):
            seg["gender"] = g
        return
    if len(segments) > 2:
        with ThreadPoolExecutor(max_workers=min(8, len(segments))) as tp:
            pitches = list(tp.map(lambda seg: estimate_pitch(audio, seg["start"], seg["end"]), segments))
    else:
        pitches = [estimate_pitch(audio, seg["start"], seg["end"]) for seg in segments]
    known = [p for p in pitches if p > 0]
    single = ""
    if not any(labels) and len(known) >= 3:
        mid = float(np.median(known))
        far = [p for p in known if not (0.72 * mid <= p <= 1.38 * mid)]
        # A far pitch inside the normal human voice range is a second speaker.
        if not far or all(p < 60 or p > 280 for p in far):
            single = "male" if mid < male_below else "female"
    low_c = [p for p in known if p < male_below]
    high_c = [p for p in known if p >= male_below]
    if single or not (low_c and high_c):
        boundary = male_below
    else:
        boundary = math.sqrt(float(np.median(low_c)) * float(np.median(high_c)))
    prev = ""
    for seg, p, g_label in zip(segments, pitches, labels):
        if g_label:
            g = g_label
        elif single:
            g = single
        elif p > 0:
            if prev == "male" and p < boundary * hold:
                g = "male"
            elif prev == "female" and p > boundary / hold:
                g = "female"
            else:
                g = "male" if p < boundary else "female"
        else:
            # Too short or unclear to measure: keep the voice of the line before.
            g = prev or "female"
        seg["gender"] = g
        prev = g


def gemini_line_genders(audio, segments, set_progress=None, check_cancel=None):
    # The local speech model writes no speaker label. Ask Gemini to listen to the audio and
    # say male or female for each line. It judges the voice, so a man with a high voice keeps
    # the male voice (pitch alone would give him the female voice).
    chunks = []
    for i, seg in enumerate(segments):
        if chunks and seg["end"] - chunks[-1][0] <= GEMINI_ASR_CHUNK and len(chunks[-1][1]) < 30:
            chunks[-1][1].append(i)
        else:
            chunks.append([seg["start"], [i]])
    if not chunks:
        return 0

    def run_chunk(s0, ids):
        if check_cancel:
            check_cancel()
        s_end = max(segments[i]["end"] for i in ids)
        pcm = audio[int(s0 * SR):int(s_end * SR)].astype(np.float32)
        lines = [(n, segments[i]["text"], segments[i]["start"] - s0, segments[i]["end"] - s0)
                 for n, i in enumerate(ids)]
        return ids, gemini_engine.label_genders(pcm, lines)

    if set_progress:
        set_progress(f"Checking speaker voice for each line - part 1/{len(chunks)}")
    results = []
    with ThreadPoolExecutor(max_workers=min(GEMINI_ASR_WORKERS, len(chunks))) as tp:
        futs = [tp.submit(run_chunk, s0, ids) for s0, ids in chunks]
        done = 0
        for fut in as_completed(futs):
            results.append(fut.result())
            done += 1
            if set_progress:
                set_progress(f"Checking speaker voice for each line - part {done}/{len(chunks)}")
    filled = 0
    for ids, got in results:
        for n, i in enumerate(ids):
            g = got.get(n)
            if g in ("male", "female"):
                segments[i]["gender"] = g
                filled += 1
    return filled


def transcribe_gemini(wav, source_code, set_progress=None, check_cancel=None, with_english=False):
    # Cut speech at pauses into chunks (at most GEMINI_ASR_CHUNK seconds), send the chunks to
    # Gemini in parallel, then join the timed segments with the chunk offsets.
    # with_english=True: Gemini transcribes AND translates into English in the same call, so the
    # job skips the separate English translation step. Returns (segments, english_list).
    # Each item from a chunk is either (text, s, e) or (text, translation, s, e).
    audio = decode_audio(str(wav), sampling_rate=SR)
    regions = get_speech_timestamps(
        audio,
        VadOptions(threshold=0.5, min_speech_duration_ms=250, min_silence_duration_ms=300, speech_pad_ms=150),
    )
    chunks = []
    for r in regions:
        s, e = r["start"] / SR, r["end"] / SR
        # Pauses are fine inside one chunk: join until the chunk reaches the size limit.
        # This keeps the number of cloud requests low (a 10-minute video needs about 6).
        if chunks and e - chunks[-1][0] <= GEMINI_ASR_CHUNK:
            chunks[-1][1] = e
        else:
            chunks.append([s, e])
    if not chunks and len(audio):
        dur = len(audio) / SR
        n = max(1, int(math.ceil(dur / GEMINI_ASR_CHUNK)))
        chunks = [[i * dur / n, (i + 1) * dur / n] for i in range(n)]
    final = []
    for s, e in chunks:
        n = max(1, int(math.ceil((e - s) / GEMINI_ASR_CHUNK)))
        step = (e - s) / n
        for i in range(n):
            final.append([s + i * step, s + (i + 1) * step])
    if not final:
        raise RuntimeError("No speech chunk to transcribe.")

    def run_chunk(i, s, e):
        if check_cancel:
            check_cancel()
        part = audio[int(s * SR):int(e * SR)].astype(np.float32)
        if len(part) < int(SR * 0.05):
            return []
        if with_english:
            return gemini_engine.transcribe_translate_audio(part, source_code, "en")
        return gemini_engine.transcribe_audio(part, source_code)

    results = {}
    done = 0
    if set_progress:
        set_progress(f"{'Transcribing and translating' if with_english else 'Transcribing'} with Gemini - part 1/{len(final)}")
    with ThreadPoolExecutor(max_workers=min(GEMINI_ASR_WORKERS, len(final))) as tp:
        futures = {tp.submit(run_chunk, i, s, e): (i, s) for i, (s, e) in enumerate(final)}
        for fut in as_completed(futures):
            i, s = futures[fut]
            done += 1
            try:
                got = fut.result()
            except JobCancelled:
                raise
            except Exception as e:
                # One failed chunk: close this job and let the caller fall back to the local model.
                raise RuntimeError(f"Gemini transcription failed: {e}")
            if with_english:
                results[i] = [(text, trans, s + ws, s + we, g) for text, trans, ws, we, g in got]
            else:
                results[i] = [(text, s + ws, s + we, g) for text, ws, we, g in got]
            if set_progress:
                set_progress(f"Transcribing and translating with Gemini - part {done}/{len(final)}")
    words = []
    for i in sorted(results):
        words.extend(results[i])
    if not words:
        raise RuntimeError("Gemini returned no speech.")
    words.sort(key=lambda x: x[1] if not with_english else x[2])
    segs = []
    english = []
    for item in words:
        if with_english:
            text, trans, s, e, gender = item
        else:
            text, s, e, gender = item
            trans = ""
        text = re.sub(r"\s+", " ", text).strip()
        if not text:
            continue
        if segs and s < segs[-1]["end"]:
            # Chunk overlap: start this segment where the last one ends.
            s = segs[-1]["end"]
        if e <= s + 0.05:
            e = s + 0.4
        segs.append({"start": round(s, 2), "end": round(e, 2), "text": text, "gender": gender})
        english.append(re.sub(r"\s+", " ", trans).strip())
    if with_english:
        return segs, english
    return segs


# Load the speech models in the background as soon as the server starts.
def _preload():
    try:
        get_model()
        if ENGINE == "google" or GEMINI_ASR_ON:
            return
        if TAMIL_BACKEND == "indic":
            get_tamil_models()
        else:
            get_kili_model()
    except Exception:
        pass

threading.Thread(target=_preload, daemon=True).start()

def run(cmd, cwd=None):
    p = subprocess.run(cmd, cwd=cwd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    if p.returncode:
        raise RuntimeError(p.stderr[-2500:])
    return p.stdout

def audio_codec(path):
    try:
        return run(["ffprobe","-v","error","-select_streams","a:0","-show_entries","stream=codec_name","-of","default=noprint_wrappers=1:nokey=1",str(path)]).strip()
    except Exception:
        return ""

def ffprobe_duration(path):
    out = run(["ffprobe","-v","error","-show_entries","format=duration","-of","default=noprint_wrappers=1:nokey=1",str(path)])
    return float(out.strip())

def _translate_get(texts, code, source):
    # Send the texts in the POST body so long transcripts do not break the URL.
    r = requests.post(
        "https://clients5.google.com/translate_a/t",
        params={"client": "dict-chrome-ex", "sl": source, "tl": code},
        data={"q": texts},
        timeout=15,
    )
    r.raise_for_status()
    data = r.json()
    out = []
    for item in data:
        if isinstance(item, list):
            out.append(item[0] or "")
        elif isinstance(item, str):
            out.append(item)
        else:
            out.append("")
    return out

def translate_batch(texts, code, source="auto"):
    # Translate in small chunks with retries. Falls back to per-segment translation if needed.
    if not texts:
        return []
    result = []
    chunk_size = 30
    for start in range(0, len(texts), chunk_size):
        chunk = texts[start:start + chunk_size]
        done = None
        for attempt in range(3):
            try:
                out = _translate_get(chunk, code, source)
                if len(out) == len(chunk) and all(out):
                    done = out
                    break
            except Exception:
                pass
            time.sleep(0.6 * (attempt + 1))
        if done is None:
            done = []
            for text in chunk:
                translated = None
                for attempt in range(2):
                    try:
                        got = _translate_get([text], code, source)
                        if len(got) == 1 and got[0]:
                            translated = got[0]
                            break
                    except Exception:
                        pass
                    time.sleep(0.5 * (attempt + 1))
                if not translated:
                    try:
                        translated = GoogleTranslator(source="auto" if source == "auto" else source, target=code).translate(text)
                    except Exception:
                        translated = text
                done.append(translated or text)
        result.extend(done)
    return result

# English words that people mix into Tamil speech. The Tamil speech model writes them in
# Tamil script, and the translator then guesses the wrong English word.
# Put common words back in English before translation so the meaning stays correct.
_TA = "\u0B80-\u0BFF"
_TAMIL_MIXED_WORDS = [
    (r"இட\s+இண்டஸ்ட்ரி|இ\s+இண்டஸ்ட்ரி", "IT industry"),
    (r"இண்டஸ்ட்ரி", "industry"),
    (r"டெக்னாலஜி", "technology"),
    (r"லேட்டஸ்ட்|லடஸ்ட்", "latest"),
    (r"(?:ஆ|அ)ர்டிஃ?பிஷி\S*\s+இன்ட\S+|அர்டிஃபிஷியல்\s+இன்டல்லிகென்ஸ்", "Artificial Intelligence"),
    (r"இன்டல்லிகென்ஸ்|இன்டலஜென்ஸ்|இண்டல்லிகென்ஸ்", "intelligence"),
    (r"ஃ?புல்\s+ஸ்டாக\S*|ஃ?புல்\s+ஸ்டேக\S*|ஃபுல்\s+ஸ்டாக\S*", "full stack"),
    (r"டெ?வே?லப்ப(?:ர்|ர்ஸ்)", "developer"),
    (r"டெவலப்(?!\S)", "develop"),
    (r"ப்ராடக்டிவிட்டி|ப்ரடக்டிவிட்டி|புரொடக்டிவிட்டி|பரராடக்டிவிட்டி", "productivity"),
    (r"ரேபிளேஸ்|ரிப்ளேஸ்|ரிபேஸ்|ரிபிஸ்", "replace"),
    (r"டேலண்ட்\S*", "talent"),
    (r"ஆஃபீஸ்\S*|ஆபீஸ்\S*", "office"),
    (r"ஸ்கில்ஸ்", "skills"),
    (r"அப்ளிகேஷன்|ஆப்பிளிகேஷன்|அப்ளைஷன்", "application"),
    (r"இன்டர்வியூ", "interview"),
    (r"எம்ப்ளோய்மெண்ட்", "employment"),
    (r"ஆப்பர்சூனிட்டி|ஓப்போர்துனிட்டி|ஆபர்சுனிட்டி|ஓப்போர்துனிட்டி", "opportunity"),
    (r"ப்ரோஃ?பிட\S*|ப்ரோஃ?பித\S*|ப்ரோபிட\S*", "profit"),
    (r"கம்பெனி", "company"),
    (r"கம்பயூட்டர்|கம்பியூட்டர்|கம்புடர்|கம்பூட்டர்", "computer"),
    (r"டிகிரி\S*|டிக்ரீ\S*|டிகிரீ\S*|டெிரீ", "degree"),
    (r"டிஸ்கரேஜ்|டிஸ்கரேஜ்", "discourage"),
    (r"பாசிட்டிவ்\S*", "positive"),
    (r"நெகட்டிவ்", "negative"),
    (r"ஸ்பீட்\S*|ஸ்பீடாக", "speed"),
    (r"டே\s+பை\s+டே|டே\s+பிடே", "day by day"),
    (r"அப்?டேட்\S*|அப்டேட்\S*|உப்தேதி|உபஸ்கில்|அப்\s+ஸ்கில்", "update"),
    (r"மென்டன்\S*|மென்ஷன்\S*|மென்சன்\S*", "mention"),
    (r"பைத்தான்", "Python"),
    (r"ஜாவா", "Java"),
    (r"ஜிபிடி", "GPT"),
    (r"எச்ஆர்", "HR"),
    (r"ஏஐ|ஏ\s+ஐ", "AI"),
]
_TAMIL_MIXED_RX = [(re.compile(rf"(?<![{_TA}])(?:{p})(?![{_TA}])"), r) for p, r in _TAMIL_MIXED_WORDS]


def fix_code_mixed(text):
    for rx, rep in _TAMIL_MIXED_RX:
        text = rx.sub(rep, text)
    return text


def _tokens(text):
    return set(re.findall(r"[\w\u0B80-\u0BFF]+", (text or "").lower()))


def _overlap(a, b):
    # Token F1: how much of the back-translation matches the original Tamil text.
    ta, tb = _tokens(a), _tokens(b)
    if not ta or not tb:
        return 0.0
    return 2.0 * len(ta & tb) / (len(ta) + len(tb))


def _english_problem(en, src_fixed):
    # A real problem is easy to detect: the English line is empty, still holds Tamil text,
    # or is far shorter or longer than the source line.
    if not (en or "").strip():
        return True
    if re.search(r"[\u0B80-\u0BFF]", en):
        return True
    en_n, src_n = len(_tokens(en)), len(_tokens(src_fixed))
    if src_n >= 3 and (en_n <= 1 or en_n > src_n * 5):
        return True
    return False


def refine_english(english, raw_texts, fixed_texts, source_lang, log=None):
    # Self-check for English output. Step 1: flag broken lines (empty, Tamil text left in,
    # or far too short/long) and translate those again, per segment, with the raw text too.
    # Step 2: translate every English line back to the source language and report the
    # round-trip score in the log. Spoken Tamil and written Tamil use different words, so
    # the score is a rough quality signal only; it never replaces a good line.
    # This check never raises, so a failed check keeps the first result.
    try:
        if not english or not source_lang or source_lang == "en":
            return english
        texts = list(english)
        flagged = [i for i, t in enumerate(texts) if _english_problem(t, fixed_texts[i])][:30]
        changed = 0

        def fix_line(i):
            for alt_src in (fixed_texts[i], raw_texts[i]):
                try:
                    alt = translate_batch([alt_src], "en", source_lang)[0]
                except Exception:
                    continue
                if alt and not _english_problem(alt, fixed_texts[i]):
                    return alt
            return None

        if flagged:
            # Retry flagged lines in parallel, so many bad lines do not add many seconds.
            with ThreadPoolExecutor(max_workers=min(4, len(flagged))) as tp:
                fixed_alts = list(tp.map(fix_line, flagged))
            for i, best in zip(flagged, fixed_alts):
                if best and best != texts[i]:
                    texts[i] = best
                    changed += 1
        if not flagged:
            msg = "English self-check: flagged lines 0, fixed 0"
        elif not ENGLISH_SCORE:
            msg = f"English self-check: flagged lines {len(flagged)}, fixed {changed}"
        else:
            try:
                back = translate_batch(texts, source_lang, "en")
                scores = [_overlap(b, s) for b, s in zip(back, fixed_texts)]
                score = sum(scores) / max(1, len(scores))
                msg = f"English self-check: flagged lines {len(flagged)}, fixed {changed}, round-trip score {score:.2f}"
            except Exception:
                msg = f"English self-check: flagged lines {len(flagged)}, fixed {changed}"
        if log:
            log(msg)
        print(msg, flush=True)
        return texts
    except Exception as e:
        print(f"English self-check skipped: {e}", flush=True)
        return english


def polish_translation(text, code):
    # Small clean-up so subtitles look professional.
    text = re.sub(r"\s+", " ", (text or "").strip())
    if not text:
        return text
    if code == "en":
        text = re.sub(r"\bi\b", "I", text)
        text = re.sub(r"\bai\b", "AI", text)
    if text[0].isalpha():
        text = text[0].upper() + text[1:]
    return text


def make_vtt(segments):
    # Build WebVTT subtitles from timed text segments.
    def ts(t):
        ms = int(round(max(0.0, t) * 1000))
        h, ms = divmod(ms, 3600000); m, ms = divmod(ms, 60000); s, ms = divmod(ms, 1000)
        return f"{h:02d}:{m:02d}:{s:02d}.{ms:03d}"
    lines = ["WEBVTT", ""]
    for seg in segments:
        text = (seg.get("text") or "").strip()
        if not text:
            continue
        text = text.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
        lines.append(f"{ts(seg['start'])} --> {ts(seg['end'])}")
        lines.append(text)
        lines.append("")
    return "\n".join(lines)

def _sub_lines(segments):
    # Text lines for burned or soft subtitles: no braces, no line breaks.
    out = []
    for seg in segments:
        text = (seg.get("text") or "").replace("{", "(").replace("}", ")").replace("\r", " ").replace("\n", " ").strip()
        if text:
            out.append((max(0.0, seg["start"]), max(0.0, seg["end"]), text))
    return out

def make_ass(segments, code):
    # Build an ASS subtitle file to burn the text into the video. The font matches the language:
    # Nirmala UI has Tamil glyphs; Arial is used for English.
    def ts(t):
        cs = int(round(max(0.0, t) * 100))
        h, cs = divmod(cs, 360000); m, cs = divmod(cs, 6000); s, cs = divmod(cs, 100)
        return f"{h}:{m:02d}:{s:02d}.{cs:02d}"
    font = "Nirmala UI" if code == "ta" else "Arial"
    lines = [
        "[Script Info]", "ScriptType: v4.00+", "PlayResX: 1280", "PlayResY: 720", "WrapStyle: 0", "",
        "[V4+ Styles]",
        "Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding",
        f"Style: Default,{font},44,&H00FFFFFF,&H000000FF,&H00000000,&H80000000,-1,0,0,0,100,100,0,0,1,3,1,2,50,50,32,1",
        "", "[Events]", "Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text",
    ]
    for start, end, text in _sub_lines(segments):
        if end <= start:
            end = start + 0.5
        lines.append(f"Dialogue: 0,{ts(start)},{ts(end)},Default,,0,0,0,,{text}")
    return "\n".join(lines) + "\n"

def make_srt(segments):
    # Build SRT subtitles (UTF-8) for a soft subtitle track in the downloaded MP4.
    def ts(t):
        ms = int(round(max(0.0, t) * 1000))
        h, ms = divmod(ms, 3600000); m, ms = divmod(ms, 60000); s, ms = divmod(ms, 1000)
        return f"{h:02d}:{m:02d}:{s:02d},{ms:03d}"
    lines = []
    for i, (start, end, text) in enumerate(_sub_lines(segments), 1):
        if end <= start:
            end = start + 0.5
        lines += [str(i), f"{ts(start)} --> {ts(end)}", text, ""]
    return "\n".join(lines)

class JobCancelled(Exception):
    pass

def process_video(job_id, input_path, target_codes, source_lang="auto", ceo_voice=False):
    started = time.time()
    work = OUTPUTS / job_id
    work.mkdir(exist_ok=True)
    def set_progress(msg):
        jobs[job_id]["progress"] = f"{msg} ({time.time()-started:.1f}s)"
    jobs[job_id] = {"status":"processing","progress":"Starting","error":None,"started":started}
    def check_cancel():
        # The user changed the language choice: stop this job early.
        if jobs.get(job_id, {}).get("cancelled"):
            raise JobCancelled()
    try:
        wav = work / "source.wav"
        set_progress("Extracting audio")
        run(["ffmpeg","-y","-i",str(input_path),"-vn","-ac","1","-ar","16000",str(wav)])
        total_duration = ffprobe_duration(input_path)

        for code in target_codes:
            if not LANGUAGES[code]["voice"]:
                raise RuntimeError(f"No configured natural TTS voice for {LANGUAGES[code]['name']} yet. Remove it from selection or configure a compatible voice.")

        # Cloned CEO voice: when it is ready (a sample was uploaded), every male line of a
        # supported target language is spoken by the cloned voice instead of the male voice.
        # Female lines keep the female voice. No box on the page: this is automatic.
        ceo_codes = []
        if ceo_voice:
            if not clone_tts.available():
                raise RuntimeError("CEO voice is on, but FISH_API_KEY is not set in .env.")
            clone_tts.ensure_clone()
            ceo_codes = clone_tts.supported_codes(target_codes)
            skipped = [LANGUAGES[c]["name"] for c in target_codes if c not in ceo_codes]
            if skipped:
                print(f"Cloned CEO voice: model {clone_tts.model()} does not support {', '.join(skipped)}; normal voices used there", flush=True)
            if not ceo_codes:
                raise RuntimeError(f"The cloned CEO voice model ({clone_tts.model()}) does not support the selected language.")

        set_progress("Transcribing original speech")
        transcript = []
        preset_en = None  # English lines that came free with the Gemini transcription
        detect_result = {}
        source = (source_lang or "auto").strip().lower()
        check_cancel()
        with _transcribe_lock:
            check_cancel()
            if source == "auto":
                set_progress("Detecting spoken language")
                detected = detect_spoken_language(wav)
                if detected not in LANGUAGES:
                    raise RuntimeError("This version supports only Tamil and English speech.")
            else:
                detected = source
            google_code = detected
            if ENGINE == "google" and google_code in google_engine.STT_LOCALE:
                set_progress("Transcribing with Google Cloud Speech-to-Text")
                transcript = transcribe_google(wav, google_code, set_progress, check_cancel)
                info_lang = google_code
            elif GEMINI_ASR_ON and google_code in gemini_engine.LANG_NAMES:
                # Fast cloud speech-to-text with Gemini. Falls back to the local model on error.
                # For an English target, Gemini also translates in the same call (one less wait step).
                want_en = "en" in target_codes and TRANSLATOR == "gemini"
                set_progress("Transcribing and translating with Gemini" if want_en else "Transcribing with Gemini")
                try:
                    if want_en:
                        transcript, english = transcribe_gemini(wav, google_code, set_progress, check_cancel, with_english=True)
                        preset_en = english if english and all(english) else None
                    else:
                        transcript = transcribe_gemini(wav, google_code, set_progress, check_cancel)
                    info_lang = google_code
                except JobCancelled:
                    raise
                except Exception as e:
                    print(f"Gemini transcription failed, using local model: {e}", flush=True)
                    transcript = []
                if not transcript and detected == "ta":
                    set_progress("Transcribing Tamil speech")
                    transcript = transcribe_tamil(wav, set_progress, check_cancel)
                    info_lang = "ta"
                elif not transcript:
                    info_lang = detected
            if transcript:
                pass
            elif detected == "ta":
                # Tamil speech: use the Tamil fine-tuned model for a readable transcript.
                set_progress("Transcribing Tamil speech")
                transcript = transcribe_tamil(wav, set_progress, check_cancel)
                info_lang = "ta"
            else:
                model = get_model()
                opts = {"vad_filter": True, "beam_size": 1, "best_of": 1, "condition_on_previous_text": False, "word_timestamps": False}
                if source != "auto":
                    opts["language"] = detected
                segments, info = model.transcribe(str(wav), **opts)
                for s in segments:
                    text = s.text.strip()
                    if text:
                        transcript.append({"start":float(s.start),"end":float(s.end),"text":text})
                        if len(transcript) % 10 == 0:
                            set_progress(f"Transcribing original speech - {len(transcript)} segments")
                            check_cancel()
                info_lang = info.language
            detect_result["language"] = info_lang
        check_cancel()
        if not transcript:
            raise RuntimeError("No speech was detected in this video.")
        # Pick a male or female voice for every line. The speech model gives a voice label per
        # line; when it has none (local model), Gemini listens and labels each line, because
        # pitch alone gives a man with a high voice the female voice. Measured pitch fills any
        # line that is still unlabelled.
        gender_audio = decode_audio(str(wav), sampling_rate=SR)
        if transcript and not any((seg.get("gender") or "").strip().lower() in ("male", "female") for seg in transcript):
            if GEMINI_ASR_ON and gemini_engine.available() and (detect_result.get("language") or "") in gemini_engine.LANG_NAMES:
                set_progress("Checking speaker voice for each line")
                try:
                    got = gemini_line_genders(gender_audio, transcript, set_progress, check_cancel)
                    print(f"Gemini voice check: {got} of {len(transcript)} line(s) labelled", flush=True)
                except JobCancelled:
                    raise
                except Exception as e:
                    print(f"Gemini voice check skipped: {e}", flush=True)
        assign_genders(gender_audio, transcript)
        (work/"transcript.json").write_text(json.dumps({"language":detect_result.get("language"),"segments":transcript},ensure_ascii=False,indent=2),encoding="utf-8")

        texts = [seg["text"] for seg in transcript]
        source_lang = detect_result.get("language") or "auto"
        # For Tamil speech, put mixed-in English words back in English so the meaning is correct.
        tr_texts = [fix_code_mixed(t) for t in texts] if source_lang == "ta" else texts
        translations = {}
        if preset_en is not None and "en" in target_codes:
            translations["en"] = [polish_translation(t, "en") for t in preset_en]
        other_codes = [c for c in target_codes if c not in translations]

        # Speaking time per line: the Gemini translator keeps each line short enough to fit it.
        line_secs = [max(0.3, seg["end"] - seg["start"]) for seg in transcript]

        def translate_one(code):
            if TRANSLATOR == "google":
                try:
                    return google_engine.translate_batch(tr_texts, code, source_lang)
                except Exception as e:
                    print(f"Google Cloud Translation failed, using free fallback: {e}", flush=True)
            if TRANSLATOR == "gemini":
                try:
                    return gemini_engine.translate_segments(tr_texts, code, source_lang, line_secs)
                except Exception as e:
                    print(f"Gemini translation failed, using free fallback: {e}", flush=True)
            return translate_batch(tr_texts, code, source_lang)

        if other_codes:
            # Translate the remaining segments per language in one request each.
            set_progress(f"Translating into {len(other_codes)} language(s)")
            with ThreadPoolExecutor(max_workers=max(1, len(other_codes))) as tp:
                translated_lists = list(tp.map(translate_one, other_codes))
            for code, lst in zip(other_codes, translated_lists):
                translations[code] = [polish_translation(t, code) for t in lst]
        check_cancel()
        if "en" in translations:
            set_progress("Checking English translation quality")
            translations["en"] = [polish_translation(t, "en") for t in refine_english(translations["en"], texts, tr_texts, source_lang, set_progress)]
            check_cancel()

        # Second accuracy pass: Gemini compares every translated line with the source line and
        # fixes wrong meaning, names, numbers, idioms and terms. It starts now and runs while
        # the voices are generated, so the wait overlaps. A failed check keeps the first result.
        review_jobs = {}
        review_pool = None
        if TRANSLATOR == "gemini" and gemini_engine.available() and translations:
            review_codes = [c for c in translations if c != source_lang]
            if review_codes:
                def review_one(code, snapshot):
                    try:
                        return gemini_engine.review_segments(tr_texts, snapshot, code, source_lang, line_secs)
                    except Exception as e:
                        print(f"Gemini accuracy review skipped ({code}): {e}", flush=True)
                        return None

                review_pool = ThreadPoolExecutor(max_workers=max(1, min(len(review_codes), 4)))
                for code in review_codes:
                    snapshot = list(translations[code])
                    review_jobs[code] = (snapshot, review_pool.submit(review_one, code, snapshot))

        # Generate all voice segments in parallel with a timeout so a stuck request cannot stall the job.
        set_progress(f"Generating voices for {len(target_codes)} language(s)")
        loop = asyncio.new_event_loop()
        # One semaphore pair per event loop: the accuracy-review and long-line steps run in
        # their own new event loop, and an asyncio semaphore cannot be shared between loops.
        loop_sems = {}
        def sems():
            lp = asyncio.get_running_loop()
            pair = loop_sems.get(lp)
            if pair is None:
                pair = (
                    asyncio.Semaphore(TTS_CONCURRENCY),
                    asyncio.Semaphore(max(1, int(os.getenv("CLONE_TTS_CONCURRENCY", "4")))),
                )
                loop_sems[lp] = pair
            return pair
        tts_files = {code: {} for code in target_codes}
        failures = []
        azure_fallbacks = []
        durations = {}  # line length (seconds) per (language, line), read as soon as the voice is ready
        durations_lock = threading.Lock()

        async def dub_segment(code, n, text, gender, path=None):
            mp3 = path or (work / f"{code}_{n}.mp3")
            tts_sem, clone_sem = sems()
            async with tts_sem:
                if jobs.get(job_id, {}).get("cancelled"):
                    return
                last = None
                for attempt in range(3):
                    if jobs.get(job_id, {}).get("cancelled"):
                        return
                    try:
                        if code in ceo_codes and gender == "male":
                            # Cloned CEO voice (Fish Audio) as the male voice. Each line is
                            # cached as MP3, same as the other voices, then mixed the same way.
                            async with clone_sem:
                                audio_bytes = await asyncio.wait_for(
                                    asyncio.to_thread(clone_tts.synthesize, text, code),
                                    timeout=90,
                                )
                            mp3.write_bytes(audio_bytes)
                        elif ENGINE == "google":
                            # Google Cloud Text-to-Speech (Chirp 3 HD voice when the locale has one).
                            audio_bytes = await asyncio.wait_for(
                                asyncio.to_thread(google_engine.synthesize, text, code, google_engine.STT_LOCALE.get(code, code), gender),
                                timeout=30,
                            )
                            mp3.write_bytes(audio_bytes)
                        elif TTS_ENGINE == "azure":
                            # Official Azure Speech voice. If Azure fails or the free-tier rate
                            # limit is reached, the same line uses Edge TTS with the same voice.
                            voice = voice_for(code, gender)
                            try:
                                audio_bytes = await asyncio.wait_for(
                                    asyncio.to_thread(azure_tts.synthesize, text, voice),
                                    timeout=30,
                                )
                            except Exception as e:
                                azure_fallbacks.append(str(e))
                                await asyncio.wait_for(
                                    edge_tts.Communicate(text, voice).save(str(mp3)),
                                    timeout=12,
                                )
                            else:
                                mp3.write_bytes(audio_bytes)
                        else:
                            await asyncio.wait_for(
                                edge_tts.Communicate(text, voice_for(code, gender)).save(str(mp3)),
                                timeout=12,
                            )
                        if mp3.exists() and mp3.stat().st_size > 0:
                            tts_files[code][n] = mp3
                            # Read the line length now, while other voice lines are still downloading.
                            try:
                                dur = await asyncio.to_thread(ffprobe_duration, str(mp3))
                                with durations_lock:
                                    durations[(code, n)] = dur
                            except Exception:
                                pass
                            return
                        last = RuntimeError("Empty audio from TTS")
                    except Exception as e:
                        last = e
                    await asyncio.sleep(0.2 * (attempt + 1))
                failures.append(f"{LANGUAGES[code]['name']} segment {n}: {last}")

        async def dub_all():
            tasks = []
            for code in target_codes:
                for n, text in enumerate(translations[code]):
                    tasks.append(dub_segment(code, n, text or transcript[n]["text"], transcript[n].get("gender", "female")))
            await asyncio.gather(*tasks)

        loop.run_until_complete(dub_all())
        loop.close()

        # Apply the accuracy review results. Lines that did not change keep their voice. Lines
        # that changed (usually none or a few) get a new voice with the corrected text.
        if review_jobs:
            fixes = {}
            for code, (snapshot, fut) in review_jobs.items():
                fixed = fut.result()
                if not fixed or len(fixed) != len(snapshot):
                    continue
                new_lines = [polish_translation(t, code) for t in fixed]
                changed = [n for n, (a, b) in enumerate(zip(snapshot, new_lines)) if a != b]
                if changed:
                    translations[code] = new_lines
                    fixes[code] = changed
                print(f"Gemini accuracy review ({code}): improved {len(changed)} of {len(new_lines)} lines ({time.time()-started:.1f}s)", flush=True)
            review_pool.shutdown(wait=False)
            if fixes and not jobs.get(job_id, {}).get("cancelled"):
                set_progress("Updating voices for corrected lines")
                fix_loop = asyncio.new_event_loop()
                try:
                    async def refix_all():
                        await asyncio.gather(*[
                            dub_segment(code, n, translations[code][n] or transcript[n]["text"], transcript[n].get("gender", "female"))
                            for code, ns in fixes.items() for n in ns
                        ])
                    fix_loop.run_until_complete(refix_all())
                finally:
                    fix_loop.close()
                print(f"Accuracy review: new voice for {sum(len(v) for v in fixes.values())} corrected line(s) ({time.time()-started:.1f}s)", flush=True)
        if azure_fallbacks:
            print(f"Azure voice: {len(azure_fallbacks)} line(s) used the Edge TTS fallback ({azure_fallbacks[0]})", flush=True)
        check_cancel()
        if failures:
            raise RuntimeError(failures[0])

        check_cancel()
        set_progress("Measuring generated audio")
        def probe(item):
            code, n, path = item
            return code, n, ffprobe_duration(path)
        # Most lines were measured during voice generation. Measure only the rest.
        probe_items = [(code, n, p) for code in target_codes for n, p in tts_files[code].items() if (code, n) not in durations]
        if probe_items:
            with ThreadPoolExecutor(max_workers=32) as pp:
                for code, n, d in pp.map(probe, probe_items):
                    durations[(code, n)] = d
        for code in target_codes:
            if len(tts_files[code]) != len(transcript):
                raise RuntimeError(f"Could not generate all voice segments for {LANGUAGES[code]['name']}.")

        # Natural voice timing: the time a line can use (its own window plus a short part
        # of the pause after it).
        def voice_slot(n, seg):
            start = seg["start"]
            dur = max(0.25, seg["end"] - start)
            next_start = transcript[n + 1]["start"] if n + 1 < len(transcript) else total_duration
            return max(dur, min(next_start - start - 0.08, dur + VOICE_EXTRA_TIME))

        # Lines that are still too long even at the hard speed-up are rewritten shorter by
        # Gemini and voiced again. This stops words from being cut off and keeps the voice
        # near normal speed.
        if TRANSLATOR == "gemini" and gemini_engine.available():
            over = {}
            for code in target_codes:
                for n, seg in enumerate(transcript):
                    actual = durations.get((code, n), 0)
                    if actual > voice_slot(n, seg) * HARD_VOICE_TEMPO:
                        over.setdefault(code, []).append(n)
            if over:
                set_progress("Fitting long lines to normal voice speed")
                fit_loop = asyncio.new_event_loop()
                try:
                    refits = []
                    for code, ns in over.items():
                        texts = [translations[code][n] or transcript[n]["text"] for n in ns]
                        try:
                            shorter = gemini_engine.shorten_segments(texts, code, source_lang, [voice_slot(n, transcript[n]) for n in ns])
                        except Exception as e:
                            print(f"Shorten failed for {code}: {e}", flush=True)
                            continue
                        for k, n in enumerate(ns):
                            new_text = (shorter[k] or "").strip()
                            if not new_text or new_text == texts[k]:
                                continue
                            refits.append((code, n, new_text, tts_files[code][n], durations[(code, n)], work / f"{code}_{n}_fit.mp3"))
                    # Voice all short lines at the same time instead of one by one.
                    if refits:
                        async def refit_all():
                            await asyncio.gather(*[
                                dub_segment(code, n, new_text, transcript[n].get("gender", "female"), new_path)
                                for code, n, new_text, old_path, old_dur, new_path in refits
                            ])
                        fit_loop.run_until_complete(refit_all())
                    for code, n, new_text, old_path, old_dur, new_path in refits:
                        try:
                            new_dur = ffprobe_duration(new_path) if new_path.exists() else 0
                        except Exception as e:
                            print(f"Refit voice failed: {e}", flush=True)
                            new_dur = 0
                        if new_dur and new_dur < old_dur * 0.98:
                            translations[code][n] = new_text
                            durations[(code, n)] = new_dur
                            print(f"Fit line {n} ({code}): {old_dur:.2f}s -> {new_dur:.2f}s", flush=True)
                        else:
                            tts_files[code][n] = old_path
                            durations[(code, n)] = old_dur
                            try:
                                new_path.unlink()
                            except OSError:
                                pass
                finally:
                    fit_loop.close()
                check_cancel()

        check_cancel()
        set_progress("Mixing audio tracks into MP4")
        # Single FFmpeg pass: fit each segment to its time slot, place it at the segment start, mix, and mux.
        cmd = ["ffmpeg","-y","-i",str(input_path)]
        seg_inputs = {}
        input_index = 1
        for code in target_codes:
            for n in range(len(transcript)):
                mp3 = tts_files[code][n]
                cmd += ["-i", str(mp3)]
                seg_inputs[(code, n)] = input_index
                input_index += 1
        # Burned subtitles: the text of the default audio track is written into the video frames,
        # so every player shows it (English text for English audio, Tamil text for Tamil audio).
        # Other selected languages get a soft subtitle track in the MP4 for the player's menu.
        sub_texts = {code: [{"start":seg["start"],"end":seg["end"],"text":translations[code][n]} for n, seg in enumerate(transcript)] for code in target_codes}
        burned = target_codes[0]
        (work / "burn.ass").write_text(make_ass(sub_texts[burned], burned), encoding="utf-8")
        soft_index = {}
        for code in target_codes[1:]:
            srt_name = f"subs_{ISO_CODES.get(code, code)}.srt"
            (work / srt_name).write_text(make_srt(sub_texts[code]), encoding="utf-8")
            cmd += ["-i", srt_name]
            soft_index[code] = input_index
            input_index += 1
        filter_parts = ["[0:v:0]ass=burn.ass[v]"]
        for code in target_codes:
            sequence = []
            previous_end = 0.0
            natural = 0
            fastest = 1.0
            trimmed = 0
            fast_list = []
            for n, seg in enumerate(transcript):
                start = seg["start"]
                dur = max(0.25, seg["end"] - start)
                actual = durations.get((code, n), 0)
                if actual <= 0:
                    raise RuntimeError("Generated voice segment is empty.")
                # Natural speech: the line keeps its own window and may also use a short
                # part of the pause after it. The voice always plays at normal speed
                # (never slower). A line that is still too long is sped up only as much
                # as it needs, so no words are cut off. Most lines stay near x1.0-1.3.
                slot = voice_slot(n, seg)
                raw_speed = actual / slot
                speed = min(HARD_VOICE_TEMPO, raw_speed) if raw_speed > 1.0 else 1.0
                tempo = f"atempo={speed:.5f}," if speed > 1.02 else ""
                if speed > 1.02:
                    fastest = max(fastest, speed)
                else:
                    natural += 1
                if raw_speed > HARD_VOICE_TEMPO + 0.01:
                    trimmed += 1
                if raw_speed > 1.15:
                    fast_list.append(round(raw_speed, 2))
                idx = seg_inputs[(code, n)]
                gap = max(0.0, start - previous_end)
                if gap > 0.02:
                    glabel = f"g{code}{n}"
                    filter_parts.append(f"anullsrc=r=44100:cl=stereo,atrim=duration={gap:.3f}[{glabel}]")
                    sequence.append(f"[{glabel}]")
                label = f"s{code}{n}"
                filter_parts.append(
                    f"[{idx}:a]{tempo}apad,atrim=duration={slot:.3f},"
                    f"aresample=44100,aformat=channel_layouts=stereo[{label}]"
                )
                sequence.append(f"[{label}]")
                previous_end = start + slot
            print(f"Voice timing {code}: natural {natural}/{len(transcript)} lines, fastest x{fastest:.2f}, trimmed {trimmed}, faster than 1.15: {fast_list}", flush=True)
            # Normalize loudness so the dubbed voice is clear and easy to hear.
            # speechnorm is a fast speech peak normalizer: about 3x faster than loudnorm
            # (3.5 s instead of 10.6 s for a 100 s mix) and the voice level is the same.
            norm = ",speechnorm=e=6.25:r=0.0001:l=1,aresample=44100"
            if len(sequence) == 1:
                filter_parts.append(f"{sequence[0]}apad,atrim=duration={total_duration:.3f}{norm}[m{code}]")
            else:
                filter_parts.append(
                    f"{''.join(sequence)}concat=n={len(sequence)}:v=0:a=1,"
                    f"apad,atrim=duration={total_duration:.3f}{norm}[m{code}]"
                )
        cmd += ["-filter_complex", ";".join(filter_parts)]
        # The downloaded MP4 holds the dubbed tracks only, so every player plays the
        # translated audio at once (some players ignore the default-track flag and
        # play the original audio). The original audio stays as a selectable track in
        # the in-page player; it is built below from the uploaded file.
        cmd += ["-map","[v]"]
        for code in target_codes:
            cmd += ["-map", f"[m{code}]"]
        for code in target_codes[1:]:
            cmd += ["-map", f"{soft_index[code]}:s:0"]
        cmd += ["-c:v","libx264","-preset","veryfast","-crf","20","-pix_fmt","yuv420p","-c:a","aac","-b:a","160k"]
        orig_codec = audio_codec(input_path)
        for i, code in enumerate(target_codes):
            iso = ISO_CODES.get(code, code)
            cmd += [f"-metadata:s:a:{i}", f"language={iso}", f"-metadata:s:a:{i}", f"title={LANGUAGES[code]['name']}",
                    f"-disposition:a:{i}", "default" if i == 0 else "0"]
        for j, code in enumerate(target_codes[1:]):
            iso = ISO_CODES.get(code, code)
            cmd += ["-c:s","mov_text",f"-metadata:s:s:{j}", f"language={iso}", f"-metadata:s:s:{j}", f"title={LANGUAGES[code]['name']}",
                    f"-disposition:s:{j}", "0"]
        output = OUTPUTS / f"{job_id}_multilingual.mp4"
        cmd += ["-movflags","+faststart",str(output)]
        run(["ffmpeg","-nostdin","-loglevel","error"] + cmd[1:], cwd=str(work))

        # Build a temporary preview set for the in-page player: a video-only file and one
        # small audio file per track. This lets the user switch audio tracks like a pro player.
        # The files are removed after download or after PREVIEW_TTL seconds.
        set_progress("Preparing preview player")
        pv = OUTPUTS / f"{job_id}_preview"
        pv.mkdir(exist_ok=True)
        # The player mutes the video element and plays the audio files below, so the preview
        # video can be a hardlink to the finished MP4: no copy, no re-mux, no extra disk space.
        try:
            os.link(output, pv / "video.mp4")
        except OSError:
            shutil.copyfile(output, pv / "video.mp4")
        # Build the audio track files in parallel.
        jobs_pv = []
        for i in range(len(target_codes)):
            jobs_pv.append(["ffmpeg","-nostdin","-y","-loglevel","error","-i",str(output),"-map",f"0:a:{i}","-c","copy",str(pv / f"audio_{i}.m4a")])
        if orig_codec:
            # Original track for the player menu: copy it when it is already AAC, else re-encode.
            orig_args = ["ffmpeg","-nostdin","-y","-loglevel","error","-i",str(input_path),"-map","0:a:0","-vn"]
            orig_args += ["-c","copy"] if orig_codec == "aac" else ["-c:a","aac","-b:a","160k"]
            jobs_pv.append(orig_args + [str(pv / "audio_original.m4a")])
        with ThreadPoolExecutor(max_workers=4) as ptp:
            list(ptp.map(run, jobs_pv))
        tracks = []
        for i, code in enumerate(target_codes):
            # Subtitles in the same language as this audio track. The default track's text is
            # already burned into the video, so it needs no page subtitle file (no double text).
            if i == 0:
                tracks.append({"name":LANGUAGES[code]["name"],"src":f"/api/preview/{job_id}/audio_{i}.m4a"})
                continue
            sub_name = f"subs_{i}.vtt"
            (pv / sub_name).write_text(make_vtt(sub_texts[code]), encoding="utf-8")
            tracks.append({"name":LANGUAGES[code]["name"],"src":f"/api/preview/{job_id}/audio_{i}.m4a","subs":f"/api/preview/{job_id}/{sub_name}"})
        if orig_codec:
            orig_lang = detect_result.get("language") or ""
            orig_name = LANGUAGES.get(orig_lang,{}).get("name") or "Original"
            # Subtitles of the original speech, in the original language.
            (pv / "subs_original.vtt").write_text(make_vtt(transcript), encoding="utf-8")
            tracks.append({"name":f"{orig_name} [Original]","src":f"/api/preview/{job_id}/audio_original.m4a","subs":f"/api/preview/{job_id}/subs_original.vtt"})

        elapsed = time.time() - started
        voice_counts = {"male": sum(1 for s in transcript if s.get("gender") == "male"), "female": sum(1 for s in transcript if s.get("gender") != "male")}
        jobs[job_id] = {"status":"done","progress":f"Ready to download ({elapsed:.1f}s)","download":f"/api/download/{job_id}","languages":[LANGUAGES[c]["name"] for c in target_codes],"subtitles_language":LANGUAGES[burned]["name"],"voices":voice_counts,"ceo_voice":(", ".join(LANGUAGES[c]["name"] for c in ceo_codes) if ceo_codes else None),"elapsed_seconds":round(elapsed,1),"engine":ENGINE,"tts":("clone" if ceo_codes else TTS_ENGINE),"translator":TRANSLATOR,"preview":{"video":f"/api/preview/{job_id}/video.mp4","tracks":tracks}}
        # Do not keep the uploaded video or the temporary voice files on disk.
        Path(input_path).unlink(missing_ok=True)
        shutil.rmtree(work, ignore_errors=True)
        _purge_old_previews()
    except JobCancelled:
        jobs[job_id] = {"status":"cancelled","progress":"Cancelled"}
        Path(input_path).unlink(missing_ok=True)
        shutil.rmtree(work, ignore_errors=True)
    except Exception as e:
        import traceback; traceback.print_exc()
        jobs[job_id] = {"status":"error","progress":f"Processing failed ({time.time()-started:.1f}s)","error":str(e)}
        Path(input_path).unlink(missing_ok=True)
        shutil.rmtree(work, ignore_errors=True)

@app.get("/", response_class=HTMLResponse)
def home():
    return (ROOT/"static"/"index.html").read_text(encoding="utf-8")

@app.get("/api/languages")
def languages():
    return [{"code":k,"name":v["name"],"available":bool(v["voice"])} for k,v in LANGUAGES.items()]

@app.post("/api/upload")
async def upload(video: UploadFile = File(...)):
    ext = Path(video.filename or "").suffix.lower()
    if ext not in [".mp4",".mov",".mkv",".webm"]: raise HTTPException(400,"Upload an MP4, MOV, MKV, or WebM video.")
    job_id = uuid.uuid4().hex[:12]
    path = UPLOADS / f"{job_id}{ext}"
    size = 0
    with path.open("wb") as f:
        while chunk := await video.read(1024*1024):
            size += len(chunk)
            if size > 2*1024*1024*1024:
                path.unlink(missing_ok=True); raise HTTPException(413,"Maximum upload size is 2 GB.")
            f.write(chunk)
    try:
        duration = ffprobe_duration(path)
        if duration > 600: raise HTTPException(400,"This starter version accepts videos up to 10 minutes.")
        if duration < 1: raise HTTPException(400,"Video is too short.")
    except HTTPException:
        path.unlink(missing_ok=True); raise
    except Exception as e:
        path.unlink(missing_ok=True); raise HTTPException(400,f"Could not read video: {e}")
    jobs[job_id] = {"status":"uploaded","progress":"Video uploaded","filename":path.name}
    return {"job_id":job_id,"duration_seconds":round(duration,1)}

@app.get("/api/voice")
def voice_info():
    # Status of the cloned CEO voice for the page.
    return {
        "available": clone_tts.available(),
        "ready": clone_tts.ready(),
        "has_sample": bool(clone_tts.sample_path()),
        "name": clone_tts.NAME,
        "model": clone_tts.model(),
        "languages": [c for c in LANGUAGES if clone_tts.supports(c)],
    }

@app.post("/api/voice/sample")
async def voice_sample(sample: UploadFile = File(...)):
    # Upload the CEO voice sample once. The app clones the voice and keeps the voice id.
    if not clone_tts.available():
        raise HTTPException(400,"Set FISH_API_KEY in .env, then restart the server.")
    ext = Path(sample.filename or "").suffix.lower()
    if ext not in clone_tts.SAMPLE_EXTS:
        raise HTTPException(400,"Upload an MP3, WAV, M4A, OGG, FLAC or WebM voice sample.")
    data = await sample.read()
    if not data:
        raise HTTPException(400,"The voice sample file is empty.")
    if len(data) > 25*1024*1024:
        raise HTTPException(413,"Voice sample must be 25 MB or less.")
    path = clone_tts.save_sample(ext, data)
    try:
        duration = ffprobe_duration(path)
    except Exception:
        path.unlink(missing_ok=True)
        raise HTTPException(400,"Could not read the voice sample. Use an MP3, WAV or M4A file.")
    if duration < 5:
        path.unlink(missing_ok=True)
        raise HTTPException(400,"Voice sample is too short. Use 10 to 60 seconds of clear speech.")
    if duration > 300:
        path.unlink(missing_ok=True)
        raise HTTPException(400,"Voice sample is too long. Use 10 to 60 seconds of clear speech.")
    try:
        voice_id = await asyncio.to_thread(clone_tts.ensure_clone, True)
    except Exception as e:
        raise HTTPException(400, f"Could not clone the voice: {e}")
    return {"ok": True, "voice_id": voice_id, "name": clone_tts.NAME}

@app.post("/api/process/{job_id}")
async def start_process(job_id: str, languages: str = Form(...), source: str = Form("auto"), ceo: str = Form("0")):
    if job_id not in jobs: raise HTTPException(404,"Upload not found.")
    if jobs[job_id]["status"] == "processing": raise HTTPException(409,"Already processing.")
    codes = [c for c in languages.split(",") if c in LANGUAGES]
    if not codes: raise HTTPException(400,"Select at least one target language.")
    source = (source or "auto").strip().lower()
    if source != "auto" and source not in LANGUAGES: raise HTTPException(400,"Unknown spoken language.")
    # The cloned CEO voice works as the male voice as soon as a voice sample is ready.
    use_ceo = clone_tts.available() and clone_tts.ready() and bool(clone_tts.supported_codes(codes))
    path = UPLOADS / jobs[job_id]["filename"]
    # Process in a background thread so the browser can poll status.
    threading.Thread(target=process_video, args=(job_id,path,codes,source,use_ceo), daemon=True).start()
    return {"job_id":job_id,"status":"processing"}

@app.post("/api/cancel/{job_id}")
def cancel(job_id: str):
    # Stop a running job when the user starts a new one (for example after changing languages).
    if job_id in jobs and jobs[job_id].get("status") in ("processing", "uploaded"):
        jobs[job_id]["cancelled"] = True
    return {"ok": True}

@app.get("/api/status/{job_id}")
def status(job_id: str):
    if job_id not in jobs: raise HTTPException(404,"Job not found.")
    return jobs[job_id]

PREVIEW_TTL = int(os.getenv("PREVIEW_TTL", "1200"))

def _remove_output(path):
    try:
        Path(path).unlink(missing_ok=True)
        shutil.rmtree(OUTPUTS / f"{Path(path).stem.replace('_multilingual','')}_preview", ignore_errors=True)
    except Exception:
        pass

def _purge_old_previews():
    # Remove preview files for old jobs so nothing stays on disk.
    try:
        now = time.time()
        for d in OUTPUTS.glob("*_preview"):
            if now - d.stat().st_mtime > PREVIEW_TTL:
                shutil.rmtree(d, ignore_errors=True)
                job_id = d.name[:-len("_preview")]
                mp4 = OUTPUTS / f"{job_id}_multilingual.mp4"
                mp4.unlink(missing_ok=True)
    except Exception:
        pass

@app.get("/api/download/{job_id}")
def download(job_id: str, background_tasks: BackgroundTasks):
    if job_id not in jobs or jobs[job_id].get("status") != "done": raise HTTPException(404,"Download is not ready.")
    path = OUTPUTS / f"{job_id}_multilingual.mp4"
    if not path.exists(): raise HTTPException(404,"This video was already downloaded and removed.")
    # Remove the output file from disk right after the browser gets it.
    background_tasks.add_task(_remove_output, path)
    names = jobs[job_id].get("languages") or ["dubbed"]
    safe = "_".join(re.sub(r"[^A-Za-z0-9]+", "", n) or "track" for n in names)
    return FileResponse(path, filename=f"OceanVoice_{safe}.mp4", media_type="video/mp4", headers={"Cache-Control":"no-store"})

@app.get("/api/preview/{job_id}/{name}")
def preview(job_id: str, name: str):
    ok = name in ("video.mp4", "audio_original.m4a", "subs_original.vtt") or (name.startswith("audio_") and name.endswith(".m4a")) or (name.startswith("subs_") and name.endswith(".vtt"))
    if not job_id.isalnum() or not ok:
        raise HTTPException(404, "Not found.")
    path = OUTPUTS / f"{job_id}_preview" / name
    if not path.exists(): raise HTTPException(404, "Preview is not available.")
    job = jobs.get(job_id, {})
    if job.get("status") != "done": raise HTTPException(404, "Preview is not available.")
    if name.endswith(".vtt"):
        return FileResponse(path, media_type="text/vtt; charset=utf-8", headers={"Cache-Control":"no-store"})
    media = "video/mp4" if name.endswith(".mp4") else "audio/mp4"
    return FileResponse(path, media_type=media, headers={"Cache-Control":"no-store"})

if __name__ == "__main__":
    import uvicorn
    uvicorn.run("app.main:app", host="127.0.0.1", port=int(os.getenv("PORT", "8000")))
