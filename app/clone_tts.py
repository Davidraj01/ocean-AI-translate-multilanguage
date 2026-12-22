# Cloned "CEO" voice through Fish Audio voice cloning (free developer model s3-pro-free).
# Set FISH_API_KEY in .env (and optionally FISH_MODEL, FISH_VOICE_ID).
# The user uploads a short voice sample once. Two clone routes:
#   1. Persistent voice model: POST /model (needs the models:write key scope). The voice id
#      is kept in voices/ceo_voice.json (not committed) and sent as reference_id on each line.
#   2. Inline clone (fallback, needs only tts:write): a 10-25 s clip of the sample and its
#      transcript are kept in voices/ceo_ref.wav and voices/ceo_ref.json (not committed) and
#      sent as `references` with each line. Used when the key has no models:write scope.
# Each dubbed line then uses the cloned voice instead of the male and female voices.
import hashlib
import json
import os
import threading
import wave
from pathlib import Path

import msgpack
import numpy as np
import requests

ROOT = Path(__file__).resolve().parent.parent
VOICES = ROOT / "voices"
STATE = VOICES / "ceo_voice.json"
REF_WAV = VOICES / "ceo_ref.wav"
REF_STATE = VOICES / "ceo_ref.json"
SAMPLE_STEM = "ceo_sample"
SAMPLE_EXTS = (".mp3", ".wav", ".m4a", ".ogg", ".flac", ".webm")
BASE = "https://api.fish.audio"
NAME = "OceanVoice CEO"
DEFAULT_MODEL = "s3-pro-free"
REF_MIN_SECONDS = 10.0
REF_MAX_SECONDS = 25.0
SR = 16000

_lock = threading.Lock()


def _key():
    return os.getenv("FISH_API_KEY", "").strip()


def model():
    return os.getenv("FISH_MODEL", DEFAULT_MODEL).strip() or DEFAULT_MODEL


def available():
    return bool(_key())


def supports(code):
    # Fish Audio S3 speaks 68 languages (Tamil, English, Hindi, Malayalam, Sinhala and more).
    # For other codes, let the service decide.
    return True


def supported_codes(codes):
    return [c for c in codes if supports(c)]


def sample_path():
    for ext in SAMPLE_EXTS:
        p = VOICES / f"{SAMPLE_STEM}{ext}"
        if p.exists():
            return p
    return None


def _read_state():
    try:
        return json.loads(STATE.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}


def _read_ref():
    try:
        d = json.loads(REF_STATE.read_text(encoding="utf-8"))
        if isinstance(d, dict) and d.get("text") and REF_WAV.exists():
            return d
    except (OSError, ValueError):
        pass
    return {}


def voice_id():
    # FISH_VOICE_ID skips cloning when a voice is already made on the Fish Audio site.
    env_id = os.getenv("FISH_VOICE_ID", "").strip()
    if env_id:
        return env_id
    return (_read_state().get("voice_id") or "").strip()


def ready():
    return available() and bool(voice_id() or _read_ref())


def _sample_hash(path):
    return hashlib.sha1(Path(path).read_bytes()).hexdigest()


def _save_state(voice, sample_hash):
    VOICES.mkdir(exist_ok=True)
    STATE.write_text(
        json.dumps({"voice_id": voice, "name": NAME, "sample_hash": sample_hash, "model": model()}, indent=2),
        encoding="utf-8",
    )


def _api_msg(r):
    # Short text from a Fish Audio error body. Never includes the key.
    try:
        d = r.json()
        if isinstance(d, dict):
            return str(d.get("message") or d.get("reason") or "")[:200]
    except ValueError:
        pass
    return ""


def _delete_voice(voice):
    try:
        requests.delete(f"{BASE}/model/{voice}", headers={"Authorization": f"Bearer {_key()}"}, timeout=20)
    except requests.RequestException:
        pass


def save_sample(ext, data):
    # Store one sample only. Old samples are removed so nothing extra stays on disk.
    VOICES.mkdir(exist_ok=True)
    for old in VOICES.glob(f"{SAMPLE_STEM}.*"):
        try:
            old.unlink()
        except OSError:
            pass
    path = VOICES / f"{SAMPLE_STEM}{ext.lower()}"
    path.write_bytes(data)
    return path


def _create_model(path):
    """Create a persistent Fish Audio voice model from the sample. Return the voice id."""
    headers = {"Authorization": f"Bearer {_key()}"}
    with path.open("rb") as fh:
        try:
            r = requests.post(
                f"{BASE}/model",
                headers=headers,
                data={
                    "type": "tts",
                    "title": NAME,
                    "description": "OceanVoice cloned voice",
                    "visibility": "private",
                    "train_mode": "fast",
                },
                files={"voices": (path.name, fh, "application/octet-stream")},
                timeout=180,
            )
        except requests.RequestException as e:
            raise RuntimeError(f"Fish Audio connection failed: {e.__class__.__name__}")
    if r.status_code >= 400:
        # Short message only. The key is in the request header, never in the log.
        hint = " (check FISH_API_KEY)" if r.status_code in (401, 403) else ""
        raise RuntimeError(f"Fish Audio voice clone error {r.status_code}{hint}: {_api_msg(r)}")
    try:
        d = r.json()
    except ValueError:
        d = {}
    new_id = (d.get("_id") or d.get("id") or "").strip()
    if not new_id:
        raise RuntimeError("Fish Audio returned no voice id.")
    return new_id


def _pick_clip(audio, sr=SR, lo=REF_MIN_SECONDS, hi=REF_MAX_SECONDS):
    """Pick a clip whose edges sit in quiet audio, between lo and hi seconds long.
    A clip that starts and ends in a pause gives a clean transcript for inline cloning."""
    hop = sr // 10
    n = len(audio) // hop
    if n < int(lo * 10):
        return 0, len(audio)
    rms = np.sqrt(np.mean(audio[: n * hop].reshape(n, hop) ** 2, axis=1))
    top = float(rms.max()) or 1.0
    csum = np.concatenate(([0.0], np.cumsum(rms)))
    i_lo, i_hi = int(lo * 10), int(hi * 10)
    for frac in (0.08, 0.15, 0.25, 0.4):
        thr = top * frac
        pts = [0] + [i for i in range(n) if rms[i] <= thr] + [n]
        best = None
        for a in pts:
            for b in pts:
                d = b - a
                if d < i_lo or d > i_hi:
                    continue
                score = csum[b] - csum[a]
                if best is None or score > best[0]:
                    best = (score, a, b)
        if best:
            _, a, b = best
            return a * hop, b * hop
    # No quiet edges found: keep the highest-energy window of hi seconds.
    w = int(hi * sr)
    if len(audio) <= w:
        return 0, len(audio)
    csum2 = np.concatenate(([0.0], np.cumsum(audio.astype(np.float64) ** 2)))
    energy = csum2[w:] - csum2[:-w]
    start = int(np.argmax(energy[:: sr // 4])) * (sr // 4)
    return start, min(len(audio), start + w)


def _write_wav(path, audio, sr=SR):
    arr = (np.clip(np.asarray(audio, dtype=np.float32), -1.0, 1.0) * 32767.0).astype("<i2").tobytes()
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(sr)
        w.writeframes(arr)


def _ensure_reference(path, sample_hash, force=False):
    """Make the inline clone clip and its transcript. Returns the reference data."""
    ref = _read_ref()
    if ref and not force and ref.get("sample_hash") == sample_hash:
        return ref
    try:
        from . import gemini_engine
    except ImportError:
        from app import gemini_engine
    if not gemini_engine.available():
        raise RuntimeError(
            "Fish Audio voice clone needs the models:write permission on FISH_API_KEY "
            "(or GEMINI_API_KEY for the inline fallback)."
        )
    from faster_whisper.audio import decode_audio

    audio = decode_audio(str(path), sampling_rate=SR).astype(np.float32)
    start, end = _pick_clip(audio)
    clip = audio[start:end]
    if len(clip) < SR * 5:
        raise RuntimeError("The voice sample has too little speech for cloning.")
    segs = gemini_engine.transcribe_audio(clip, None)
    text = " ".join(s[0] for s in segs).strip()
    if not text:
        raise RuntimeError("Could not transcribe the voice sample for cloning.")
    VOICES.mkdir(exist_ok=True)
    _write_wav(REF_WAV, clip)
    ref = {
        "sample_hash": sample_hash,
        "text": text,
        "start": round(start / SR, 2),
        "seconds": round(len(clip) / SR, 2),
        "model": model(),
    }
    REF_STATE.write_text(json.dumps(ref, indent=2), encoding="utf-8")
    return ref


def ensure_clone(force=False):
    """Prepare the cloned voice from the saved sample. Return the voice id, or "inline"."""
    if not available():
        raise RuntimeError("FISH_API_KEY is not set.")
    env_id = os.getenv("FISH_VOICE_ID", "").strip()
    if env_id:
        return env_id
    with _lock:
        path = sample_path()
        state = _read_state()
        if not path:
            raise RuntimeError("No CEO voice sample uploaded yet.")
        h = _sample_hash(path)
        if not force and state.get("voice_id") and state.get("sample_hash") == h:
            return state["voice_id"]
        # Try the persistent model first. With no models:write scope, use the inline clone.
        try:
            new_id = _create_model(path)
        except RuntimeError as e:
            if "models:write" not in str(e):
                raise
            print("Fish Audio key has no models:write scope; using inline voice clone", flush=True)
            _ensure_reference(path, h, force=force)
            return "inline"
        old_id = (state.get("voice_id") or "").strip()
        if old_id and old_id != new_id:
            _delete_voice(old_id)
        _save_state(new_id, h)
        return new_id


def synthesize(text, code):
    """Return MP3 bytes for one line, spoken by the cloned voice."""
    vid = voice_id()
    headers = {"Authorization": f"Bearer {_key()}", "model": model()}
    payload = {
        "text": text or "",
        "format": "mp3",
        "sample_rate": 44100,
        "mp3_bitrate": 128,
        "latency": "normal",
    }
    if vid:
        payload["reference_id"] = vid
        body = payload
        headers["Content-Type"] = "application/json"
    else:
        ref = _read_ref()
        if not ref:
            raise RuntimeError("The CEO voice is not cloned yet. Upload a voice sample first.")
        payload["references"] = [{"audio": REF_WAV.read_bytes(), "text": ref["text"]}]
        body = msgpack.packb(payload, use_bin_type=True)
        headers["Content-Type"] = "application/msgpack"
    try:
        r = requests.post(f"{BASE}/v1/tts", headers=headers, data=body, timeout=90)
    except requests.RequestException as e:
        raise RuntimeError(f"Fish Audio connection failed: {e.__class__.__name__}")
    if r.status_code >= 400:
        hint = " (check FISH_API_KEY)" if r.status_code in (401, 403) else ""
        raise RuntimeError(f"Fish Audio cloned voice error {r.status_code}{hint}: {_api_msg(r)}")
    if not r.content:
        raise RuntimeError("Fish Audio returned no audio.")
    return r.content
