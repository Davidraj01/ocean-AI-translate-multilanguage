# Official Microsoft Azure Speech text-to-speech (REST, short audio).
# Free F0 tier: 0.5 million neural characters a month and 20 requests per 60 seconds.
# Set AZURE_SPEECH_KEY and AZURE_SPEECH_REGION (for example centralindia) in .env or the shell.
# The voice names are the same Microsoft neural voices the app already uses for Edge TTS.
import os
import threading
import time
import xml.sax.saxutils as saxutils
from collections import deque

import requests

# Endpoint and audio format for the short-audio REST call (MP3 is what the mixer expects).
OUTPUT_FORMAT = "audio-24khz-48kbitrate-mono-mp3"

# Free tier allows 20 requests in 60 seconds. Stay a little below it so a burst of lines
# does not trip the limit. Lines over the limit use the Edge TTS fallback in main.py.
RATE_LIMIT = max(1, int(os.getenv("AZURE_TTS_RPM", "18")))
_limit_lock = threading.Lock()
_stamps = deque()


def available():
    return bool(os.getenv("AZURE_SPEECH_KEY", "").strip() and os.getenv("AZURE_SPEECH_REGION", "").strip())


def _reserve():
    # Sliding 60 second window: True when this request can go to Azure now.
    now = time.time()
    with _limit_lock:
        while _stamps and now - _stamps[0] >= 60.0:
            _stamps.popleft()
        if len(_stamps) >= RATE_LIMIT:
            return False
        _stamps.append(now)
        return True


def locale_for(voice):
    # "en-US-JennyNeural" -> "en-US"; "fil-PH-BlessicaNeural" -> "fil-PH".
    parts = (voice or "").split("-")
    return "-".join(parts[:2]) if len(parts) >= 3 else "en-US"


def ssml(text, voice):
    # Voice and locale are fixed names from the app list. The line text is escaped for XML.
    body = saxutils.escape("".join(ch for ch in (text or "") if ch >= " " or ch == "\n"))
    return (
        f"<speak version='1.0' xmlns='http://www.w3.org/2001/10/synthesis' xml:lang='{locale_for(voice)}'>"
        f"<voice name='{voice}'>{body}</voice></speak>"
    )


def synthesize(text, voice):
    """Return MP3 bytes for one line. Raises RuntimeError when Azure cannot be used now."""
    key = os.getenv("AZURE_SPEECH_KEY", "").strip()
    region = os.getenv("AZURE_SPEECH_REGION", "").strip()
    if not key or not region:
        raise RuntimeError("Azure Speech key or region is not set.")
    if not _reserve():
        raise RuntimeError(f"Azure free-tier rate limit ({RATE_LIMIT} requests per 60 s) reached.")
    url = f"https://{region}.tts.speech.microsoft.com/cognitiveservices/v1"
    headers = {
        "Ocp-Apim-Subscription-Key": key,
        "Content-Type": "application/ssml+xml",
        "X-Microsoft-OutputFormat": OUTPUT_FORMAT,
        "User-Agent": "OceanVoice",
    }
    try:
        r = requests.post(url, headers=headers, data=ssml(text, voice).encode("utf-8"), timeout=30)
    except requests.RequestException as e:
        raise RuntimeError(f"Azure Speech connection failed: {e.__class__.__name__}")
    if r.status_code >= 400:
        # Short message only. The key is in the request header, never in the log.
        raise RuntimeError(f"Azure Speech error {r.status_code} for voice {voice}")
    if not r.content:
        raise RuntimeError("Azure Speech returned no audio.")
    return r.content
