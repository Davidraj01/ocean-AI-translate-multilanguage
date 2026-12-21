"""Google Cloud engine for production accuracy: Speech-to-Text (Chirp 3), Translation, Text-to-Speech (Chirp 3 HD).

Enable it with DUBBING_ENGINE=google and GOOGLE_APPLICATION_CREDENTIALS pointing to a
Google Cloud service account JSON key. Without a key the app stays on the local engine.
All calls use the REST APIs with an OAuth token from google-auth.
"""
import base64
import io
import json
import os
import threading
import wave

import numpy as np
import requests

# App language code -> BCP-47 locale used by Speech-to-Text and Text-to-Speech.
STT_LOCALE = {
    "ta": "ta-IN", "en": "en-US", "hi": "hi-IN", "ml": "ml-IN", "si": "si-LK",
    "bn": "bn-IN", "id": "id-ID", "ms": "ms-MY", "fil": "fil-PH", "th": "th-TH",
    "vi": "vi-VN", "mi": "mi-NZ", "sw": "sw-KE", "ar": "ar-SA", "fr": "fr-FR",
}
# App language code -> Cloud Translation language code.
TR_CODE = {"fil": "fil"}

_lock = threading.Lock()
_creds = None
_project = ""
_voice_lock = threading.Lock()
_voice_cache = {}
_ok_models = {}  # bcp47 -> (model, location) that worked before


def credentials_path():
    return os.getenv("GOOGLE_APPLICATION_CREDENTIALS", "").strip().strip('"')


def available():
    # True when a service account key file is configured and google-auth is installed.
    path = credentials_path()
    if not path or not os.path.exists(path):
        return False
    try:
        import google.auth  # noqa: F401
        from google.oauth2 import service_account  # noqa: F401
        return True
    except Exception:
        return False


def _auth_headers():
    global _creds, _project
    with _lock:
        if _creds is None:
            from google.auth.transport.requests import Request
            import google.auth
            scopes = ["https://www.googleapis.com/auth/cloud-platform"]
            path = credentials_path()
            if path and os.path.exists(path):
                from google.oauth2 import service_account
                try:
                    _creds = service_account.Credentials.from_service_account_file(path, scopes=scopes)
                    with open(path, "r", encoding="utf-8") as f:
                        _project = json.load(f).get("project_id") or ""
                except Exception as e:
                    raise RuntimeError(f"Could not read the Google Cloud service account key: {e}")
            else:
                try:
                    _creds, _project = google.auth.default(scopes=scopes)
                except Exception as e:
                    raise RuntimeError(f"Google Cloud credentials not found: {e}")
            try:
                _creds.refresh(Request())
            except Exception as e:
                raise RuntimeError(f"Google Cloud sign-in failed. Check the service account key: {e}")
        elif not _creds.valid:
            from google.auth.transport.requests import Request
            try:
                _creds.refresh(Request())
            except Exception as e:
                raise RuntimeError(f"Google Cloud sign-in failed. Check the service account key: {e}")
        project = os.getenv("GOOGLE_CLOUD_PROJECT", "").strip() or _project
    if not project:
        raise RuntimeError("Google Cloud project id not found. Set GOOGLE_CLOUD_PROJECT in the environment.")
    headers = {"Authorization": f"Bearer {_creds.token}", "Content-Type": "application/json; charset=utf-8"}
    return headers, project


def _fail(what, r):
    msg = ""
    try:
        j = r.json()
        msg = (j.get("error") or {}).get("message") or j.get("error_description") or ""
    except Exception:
        msg = r.text[:300]
    raise RuntimeError(f"Google Cloud {what} failed ({r.status_code}): {msg}")


# ---------- Translation (Cloud Translation v2) ----------
def translate_batch(texts, target, source=None):
    if not texts:
        return []
    headers, _ = _auth_headers()
    target_code = TR_CODE.get(target, target)
    src = TR_CODE.get(source, source) if source and source != "auto" else None
    out = []

    def flush(part):
        body = {"q": part, "target": target_code, "format": "text"}
        if src:
            body["source"] = src
        r = requests.post("https://translation.googleapis.com/language/translate/v2", headers=headers, json=body, timeout=60)
        if r.status_code >= 400:
            _fail("Translation", r)
        trs = (r.json().get("data") or {}).get("translations") or []
        if len(trs) != len(part):
            raise RuntimeError("Google Cloud Translation returned an unexpected number of results.")
        out.extend(t.get("translatedText", "") for t in trs)

    # API limits: 128 strings, about 30K code points and 100 KB per request.
    chunk, chars, size = [], 0, 0
    for text in texts:
        t = text or ""
        if chunk and (len(chunk) >= 100 or chars + len(t) > 25000 or size + len(t.encode("utf-8")) > 90000):
            flush(chunk)
            chunk, chars, size = [], 0, 0
        chunk.append(t)
        chars += len(t)
        size += len(t.encode("utf-8"))
    if chunk:
        flush(chunk)
    return out


# ---------- Text-to-Speech (Chirp 3 HD when available) ----------
def voice_for(locale, gender=""):
    key = (locale, gender if gender in ("male", "female") else "")
    with _voice_lock:
        if key in _voice_cache:
            return _voice_cache[key]
    headers, _ = _auth_headers()
    r = requests.get(
        "https://texttospeech.googleapis.com/v1/voices",
        params={"languageCode": locale},
        headers={"Authorization": headers["Authorization"]},
        timeout=60,
    )
    if r.status_code >= 400:
        _fail("Text-to-Speech voice list", r)
    voices = r.json().get("voices") or []
    # Google reports MALE/FEMALE per voice. Some voices (Chirp 3 HD) have no gender in the
    # name, so read the ssmlGender field and only keep the ones with the needed gender.
    names = [
        v.get("name", "") for v in voices
        if locale in (v.get("languageCodes") or [])
        and (not key[1] or str(v.get("ssmlGender") or "").lower() == key[1])
    ]
    pick = None
    # Best voice first: Chirp 3 HD, then Chirp HD, then Neural2, Wavenet and Standard.
    for family in ("Chirp3-HD", "Chirp-HD", "Neural2", "Wavenet", "Standard"):
        hit = sorted(n for n in names if family in n)
        if hit:
            pick = hit[0]
            break
    if not pick and key[1]:
        # No voice with that gender listed for this locale: use the best voice of any gender.
        with _voice_lock:
            _voice_cache.pop(key, None)
        return voice_for(locale, "")
    with _voice_lock:
        _voice_cache[key] = pick
    return pick


def synthesize(text, code, locale, gender=""):
    name = voice_for(locale, gender)
    if not name:
        raise RuntimeError(f"Google Cloud Text-to-Speech has no voice for {locale}.")
    headers, _ = _auth_headers()
    body = {
        "input": {"text": text},
        "voice": {"languageCode": locale, "name": name},
        "audioConfig": {"audioEncoding": "MP3"},
    }
    r = requests.post("https://texttospeech.googleapis.com/v1/text:synthesize", headers=headers, json=body, timeout=60)
    if r.status_code >= 400:
        _fail("Text-to-Speech", r)
    data = r.json().get("audioContent")
    if not data:
        raise RuntimeError("Google Cloud Text-to-Speech returned no audio.")
    return base64.b64decode(data)


# ---------- Speech-to-Text (Chirp 3, one chunk under 60 seconds) ----------
def _duration_seconds(value):
    if not value:
        return 0.0
    return float(str(value).rstrip("s"))


def _wav_bytes(pcm):
    pcm = np.asarray(pcm, dtype=np.float32)
    arr = (np.clip(pcm, -1.0, 1.0) * 32767.0).astype("<i2").tobytes()
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(16000)
        w.writeframes(arr)
    return buf.getvalue()


def _recognize(project, location, model, bcp47, wav_bytes):
    host = "speech.googleapis.com" if location == "global" else f"{location}-speech.googleapis.com"
    headers, _ = _auth_headers()
    body = {
        "config": {
            "autoDecodingConfig": {},
            "languageCodes": [bcp47],
            "model": model,
            "features": {"enableWordTimeOffsets": True},
        },
        "content": base64.b64encode(wav_bytes).decode("ascii"),
    }
    url = f"https://{host}/v2/projects/{project}/locations/{location}/recognizers/_:recognize"
    return requests.post(url, headers=headers, json=body, timeout=120)


def transcribe_chunk(pcm, language_code):
    """Return (text, words) for one PCM chunk under 60 s. words = [(word, start_sec, end_sec)]."""
    bcp47 = STT_LOCALE.get(language_code)
    if not bcp47:
        raise RuntimeError(f"Google Cloud Speech-to-Text has no language mapping for '{language_code}'.")
    _, project = _auth_headers()
    wav = _wav_bytes(pcm)
    preferred = os.getenv("GOOGLE_SPEECH_MODEL", "chirp_3").strip() or "chirp_3"
    location = os.getenv("GOOGLE_SPEECH_LOCATION", "us").strip() or "us"
    attempts = []
    if bcp47 in _ok_models:
        attempts.append(_ok_models[bcp47])
    for a in ((preferred, location), ("long", "global")):
        if a not in attempts:
            attempts.append(a)
    r = None
    last_error = None
    for model, loc in attempts:
        r = _recognize(project, loc, model, bcp47, wav)
        if r.status_code < 400:
            _ok_models[bcp47] = (model, loc)
            break
        last_error = r
        if r.status_code in (401, 403, 429, 500, 503):
            break  # account or quota problem: another model call will not help
    if r is None or r.status_code >= 400:
        if last_error is not None:
            _fail("Speech-to-Text", last_error)
        raise RuntimeError("Google Cloud Speech-to-Text failed.")
    data = r.json()
    words, texts = [], []
    for res in data.get("results") or []:
        alts = res.get("alternatives") or []
        if not alts:
            continue
        alt = alts[0]
        t = (alt.get("transcript") or "").strip()
        if t:
            texts.append(t)
        for w in alt.get("words") or []:
            word = (w.get("word") or "").strip()
            if word:
                words.append((word, _duration_seconds(w.get("startOffset")), _duration_seconds(w.get("endOffset"))))
    return " ".join(texts).strip(), words
