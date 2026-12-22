"""Free Google AI Studio (Gemini) translator for accurate, context-aware dubbing text.

Set GEMINI_API_KEY (free key from https://aistudio.google.com/api-keys) and the app uses
Gemini to translate the whole transcript with context instead of translating each subtitle
segment alone. It is much better for Tamil -> English: idioms, mixed English words, names
and technical terms stay correct. On any error the app falls back to free Google Translate.

REST API: https://generativelanguage.googleapis.com/v1beta/models/<model>:generateContent
Header: x-goog-api-key. Output is JSON: {"segments":[{"id":0,"text":"..."}]}.
"""
import json
import os
import re
import threading
from concurrent.futures import ThreadPoolExecutor
import time

import requests

API_BASE = "https://generativelanguage.googleapis.com/v1beta/models"
DEFAULT_MODEL = "gemini-3.5-flash-lite"
FALLBACK_MODELS = ["gemini-3.5-flash-lite", "gemini-3.8-flash"]

LANG_NAMES = {"ta": "Tamil", "en": "English"}

SEGMENT_SCHEMA = {
    "type": "OBJECT",
    "properties": {
        "segments": {
            "type": "ARRAY",
            "items": {
                "type": "OBJECT",
                "properties": {"id": {"type": "INTEGER"}, "text": {"type": "STRING"}},
                "required": ["id", "text"],
            },
        }
    },
    "required": ["segments"],
}

TIMED_SCHEMA = {
    "type": "OBJECT",
    "properties": {
        "segments": {
            "type": "ARRAY",
            "items": {
                "type": "OBJECT",
                "properties": {
                    "start": {"type": "NUMBER"},
                    "end": {"type": "NUMBER"},
                    "text": {"type": "STRING"},
                    "gender": {"type": "STRING"},
                },
                "required": ["start", "end", "text", "gender"],
            },
        }
    },
    "required": ["segments"],
}

_bad_models = set()
_model_lock = threading.Lock()


def api_key():
    return os.getenv("GEMINI_API_KEY", "").strip().strip('"')


def available():
    return bool(api_key())


def models():
    first = os.getenv("GEMINI_MODEL", "").strip()
    seen, out = set(), []
    for m in ([first] if first else []) + FALLBACK_MODELS:
        if m and m not in seen and m not in _bad_models:
            seen.add(m)
            out.append(m)
    return out


def _clean(text):
    text = (text or "").strip()
    text = re.sub(r"^```(?:json)?\s*|\s*```$", "", text)
    return text


def _parse_json(text):
    text = _clean(text)
    try:
        return json.loads(text)
    except Exception:
        m = re.search(r"\{.*\}", text, re.S)
        if not m:
            raise
        return json.loads(m.group(0))


def _text_from(resp_json):
    cands = resp_json.get("candidates") or []
    if not cands:
        fb = (resp_json.get("promptFeedback") or {}).get("blockReason")
        raise RuntimeError(f"Gemini returned no answer{f' ({fb})' if fb else ''}.")
    parts = ((cands[0].get("content") or {}).get("parts")) or []
    return "".join(p.get("text", "") for p in parts if not p.get("thought"))


def _generate(prompt, use_schema=True, schema=None, thinking=None):
    """Send one prompt. Tries the configured model, then fallback models, with retries."""
    if schema is None:
        schema = SEGMENT_SCHEMA
    parts = prompt if isinstance(prompt, list) else [{"text": prompt}]
    last = None
    for model in models():
        gen = {"temperature": 0.2, "responseMimeType": "application/json"}
        # Low thinking keeps subtitle translation fast (about 2-12 s per batch) without losing quality.
        level = (thinking if thinking is not None else os.getenv("GEMINI_THINKING", "low")).strip().lower()
        if level and level != "off":
            gen["thinkingConfig"] = {"thinkingLevel": level}
        if use_schema:
            gen["responseSchema"] = schema
        body = {"contents": [{"role": "user", "parts": parts}], "generationConfig": gen}
        for attempt in range(3):
            try:
                r = requests.post(
                    f"{API_BASE}/{model}:generateContent",
                    headers={"x-goog-api-key": api_key(), "Content-Type": "application/json"},
                    json=body, timeout=120,
                )
            except Exception as e:
                last = e
                time.sleep(1.5 * (attempt + 1))
                continue
            if r.status_code < 400:
                return model, _text_from(r.json())
            msg = ""
            try:
                msg = ((r.json().get("error") or {}).get("message") or "")[:300]
            except Exception:
                msg = r.text[:300]
            last = RuntimeError(f"Gemini failed ({r.status_code}): {msg}")
            if r.status_code == 400 and use_schema:
                # Some models reject responseSchema: retry with JSON mime type only.
                body["generationConfig"] = {"temperature": 0.2, "responseMimeType": "application/json"}
                use_schema = False
                continue
            if r.status_code == 404:
                # Model is not open for this API key: try the next model name.
                _bad_models.add(model)
                break
            if r.status_code in (401, 403):
                break  # bad or blocked key: another model call will not help
            if r.status_code in (429, 500, 502, 503, 504):
                # Retry the same model with a short wait: a busy model ("high demand")
                # often answers after a few seconds. After two waits, try the next model.
                if attempt < 2:
                    time.sleep(1.5 * (attempt + 1) ** 2)
                    continue
                break
            break
        if last is not None and "404" in str(last):
            continue
        elif isinstance(last, RuntimeError) and ("401" in str(last) or "403" in str(last)):
            break
    raise RuntimeError(str(last) if last else "Gemini translation failed.")


def _prompt(batch, target, source, context, secs=None):
    src = LANG_NAMES.get(source, source or "the source language")
    tgt = LANG_NAMES.get(target, target)
    lines = [
        f"You are a senior subtitle translator in a professional video dubbing studio.",
        f"Translate each numbered subtitle segment from {src} into {tgt}.",
        "",
        "Rules:",
        f"- The speech can mix {src} with English words. Read the full context first, then translate the meaning.",
        f"- Write natural, fluent {tgt} that a native speaker would use in a professional video.",
        "- Keep names of people, companies and places, numbers, and technical terms correct.",
        "- Keep the same meaning and tone. Do not add, remove, explain, merge or split segments.",
        "- Be exact: keep every fact, number, name and negation (no, not, never). Do not add facts or drop details.",
        "- Translate idioms and proverbs by their meaning, not word for word.",
        "- Use the same word for a repeated term through the whole video, so the subtitles stay consistent.",
        f"- Do not leave words in {src} script unless they are names.",
        f"- Keep each line short enough to speak in about the same time as the original line. The voice plays at normal speed, so use fewer words when the original line is short.",
        "- Every segment id must appear exactly once, in the same order, with ids unchanged.",
        "- Each segment has a \"secs\" value: the time in seconds the original speaker used for that line.\n"
        "  Write the translation so a native speaker can say it comfortably in about that time. Drop filler words and use fewer words when needed, but keep the full meaning.\n"
        "  The dubbed voice plays at normal speed, so a line that is too long sounds fast. Do not write more words than fit in \"secs\".",
        "- Output JSON only, in this shape: {\"segments\":[{\"id\":0,\"text\":\"...\"}]}",
    ]
    if context:
        lines += ["", f"Full {src} transcript for context (do not translate here):", context]
    items = []
    for i, t in batch:
        item = {"id": i, "text": t}
        if secs is not None and i < len(secs):
            item["secs"] = round(float(secs[i]), 1)
        items.append(item)
    lines += ["", "Segments to translate (JSON):", json.dumps(items, ensure_ascii=False)]
    return "\n".join(lines)


def translate_segments(texts, target, source=None, durations=None):
    """Translate a whole transcript with context. Returns a list with the same length as texts.
    durations (optional): speaking time in seconds per line, so lines fit a natural voice."""
    texts = [t or "" for t in texts]
    if not texts:
        return []
    secs = list(durations) if durations is not None and len(durations) == len(texts) else None
    if not api_key():
        raise RuntimeError("GEMINI_API_KEY is not set.")
    if source and source == target:
        return list(texts)
    # Batches: at most 50 segments and about 7000 characters per request.
    batches, cur, chars = [], [], 0
    for i, t in enumerate(texts):
        if cur and (len(cur) >= 50 or chars + len(t) > 7000):
            batches.append(cur)
            cur, chars = [], 0
        cur.append((i, t.strip()))
        chars += len(t)
    if cur:
        batches.append(cur)

    out = [None] * len(texts)

    def run_batch(batch):
        # Context around this batch: full transcript when short, nearest lines when long.
        ctx = _window_context(texts, batch[0][0], batch[-1][0])
        _, raw = _generate(_prompt(batch, target, source, ctx, secs))
        data = _parse_json(raw)
        items = data.get("segments") if isinstance(data, dict) else data
        got = {}
        if isinstance(items, list):
            for item in items:
                if isinstance(item, dict) and "id" in item and "text" in item:
                    try:
                        got[int(item["id"])] = str(item["text"] or "").strip()
                    except Exception:
                        pass
        for i, _t in batch:
            text = got.get(i, "")
            out[i] = text if text else texts[i]

    # All batches at the same time: long videos finish in about the time of one batch.
    if len(batches) > 1:
        workers = max(1, min(int(os.getenv("GEMINI_TRANSLATE_WORKERS", "4")), len(batches)))
        with ThreadPoolExecutor(max_workers=workers) as tp:
            for fut in [tp.submit(run_batch, b) for b in batches]:
                fut.result()
    else:
        for batch in batches:
            run_batch(batch)
    return [o if o is not None else texts[i] for i, o in enumerate(out)]


def translate_batch(texts, target, source=None):
    # Same name and result shape as google_engine.translate_batch, for easy switching.
    return translate_segments(texts, target, source)


def _window_context(texts, first, last, budget=7000):
    """Context text around one batch: up to 15 lines before, the batch lines, up to 15 lines
    after. It stays inside about budget characters, so long videos keep the nearest context."""
    before, size = [], 0
    for k in range(first - 1, max(-1, first - 16), -1):
        t = (texts[k] or "").strip()
        if not t:
            continue
        if size + len(t) > budget // 2:
            break
        before.insert(0, t)
        size += len(t)
    after = []
    for k in range(last + 1, min(len(texts), last + 16)):
        t = (texts[k] or "").strip()
        if not t:
            continue
        if size + len(t) > budget:
            break
        after.append(t)
        size += len(t)
    mid = [(texts[k] or "").strip() for k in range(first, last + 1) if (texts[k] or "").strip()]
    return " ".join(before + mid + after)


REVIEW_SCHEMA = {
    "type": "OBJECT",
    "properties": {
        "segments": {
            "type": "ARRAY",
            "items": {
                "type": "OBJECT",
                "properties": {"id": {"type": "INTEGER"}, "text": {"type": "STRING"}},
                "required": ["id", "text"],
            },
        }
    },
    "required": ["segments"],
}


def _review_prompt(items, target, source, context):
    src = LANG_NAMES.get(source, source or "the source language")
    tgt = LANG_NAMES.get(target, target)
    lines = [
        "You are a senior translation quality reviewer in a professional video dubbing studio.",
        f"Each item has an id, the original {src} line (\"source\") and its {tgt} subtitle translation (\"target\").",
        f"Check each {tgt} line against the {src} line and the surrounding lines for context.",
        "Fix every accuracy problem:",
        "- Wrong or missing meaning, added facts, or a dropped negation (no, not, never).",
        "- Names of people, companies and places, numbers, dates and technical terms must be exact.",
        "- Idioms and mixed English words must be translated by meaning, not word for word.",
        "- Use one consistent term for the same thing through the whole video.",
        f"- Write natural, fluent {tgt} that a native speaker would use in a professional video.",
        "- Keep good lines unchanged. Do not rewrite a line that is already correct.",
        "- Keep each line speakable in about its \"secs\" time at normal speed. Keep close to the current length.",
        f"- Do not leave words in {src} script unless they are names.",
        "- Keep every id exactly once, in the same order. Do not merge, split or drop lines.",
        'Output JSON only, in this shape: {"segments":[{"id":0,"text":"..."}]}',
    ]
    if context:
        lines += ["", f"Full {src} transcript for context (do not translate here):", context]
    lines += ["", "Items to check (JSON):", json.dumps(items, ensure_ascii=False)]
    return "\n".join(lines)


def _bad_review_text(text, source, target, old):
    # Guard: reject a review answer that is empty, leaves the source script in an English
    # line, or copies the source line instead of translating it.
    if not text.strip():
        return True
    if target == "en" and re.search(r"[\u0B80-\u0BFF]", text):
        return True
    if source and source != target:
        src_script = r"[\u0B80-\u0BFF]"
        if source == "ta" and re.search(src_script, source) and re.search(src_script, text):
            return True
    return False


def review_segments(source_texts, translations, target, source=None, durations=None):
    """Second accuracy pass: check each translated line against the source line and fix wrong
    meaning, names, numbers, terms and tone. Returns a list with the same length as translations.
    A line that cannot be reviewed keeps its first translation."""
    translations = [t or "" for t in translations]
    sources = [s or "" for s in source_texts]
    if not translations:
        return []
    if len(sources) != len(translations):
        return list(translations)
    if source and source == target:
        return list(translations)
    if not api_key():
        raise RuntimeError("GEMINI_API_KEY is not set.")
    secs = list(durations) if durations is not None and len(durations) == len(translations) else None

    # Small batches (at most 25 lines and about 4000 characters) run in parallel, so a short
    # video gets 2-3 quick review answers instead of one long one.
    batches, cur, chars = [], [], 0
    for i, (s, t) in enumerate(zip(sources, translations)):
        if not s.strip() or not t.strip():
            continue
        size = len(s) + len(t)
        if cur and (len(cur) >= 25 or chars + size > 4000):
            batches.append(cur)
            cur, chars = [], 0
        cur.append((i, s.strip(), t.strip()))
        chars += size
    if cur:
        batches.append(cur)

    out = list(translations)

    def run_batch(batch):
        items = []
        for i, s, t in batch:
            item = {"id": i, "source": s, "target": t}
            if secs is not None and i < len(secs):
                item["secs"] = round(float(secs[i]), 1)
            items.append(item)
        ctx = _window_context(sources, batch[0][0], batch[-1][0])
        _, raw = _generate(_review_prompt(items, target, source, ctx), schema=REVIEW_SCHEMA)
        data = _parse_json(raw)
        got = data.get("segments") if isinstance(data, dict) else data
        if isinstance(got, list):
            for item in got:
                if not isinstance(item, dict) or "id" not in item or "text" not in item:
                    continue
                try:
                    i = int(item["id"])
                except Exception:
                    continue
                if not (0 <= i < len(out)):
                    continue
                text = re.sub(r"\s+", " ", str(item["text"] or "")).strip()
                if _bad_review_text(text, sources[i], target, translations[i]):
                    continue
                out[i] = text

    if len(batches) > 1:
        workers = max(1, min(int(os.getenv("GEMINI_REVIEW_WORKERS", "8")), len(batches)))
        with ThreadPoolExecutor(max_workers=workers) as tp:
            for fut in [tp.submit(run_batch, b) for b in batches]:
                fut.result()
    else:
        for batch in batches:
            run_batch(batch)
    return out


def shorten_segments(texts, target, source=None, secs=None):
    """Rewrite lines shorter so a native speaker can say each one in about secs[i] seconds.
    Keep the full meaning and tone. Returns a list with the same length as texts."""
    texts = [t or "" for t in texts]
    if not texts:
        return []
    if not api_key():
        raise RuntimeError("GEMINI_API_KEY is not set.")
    tgt = LANG_NAMES.get(target, target)
    src = LANG_NAMES.get(source, source or "the source language")
    items = []
    for i, t in enumerate(texts):
        item = {"id": i, "text": t}
        if secs is not None and i < len(secs):
            item["secs"] = round(float(secs[i]), 1)
        items.append(item)
    prompt = "\n".join([
        "You are a senior dubbing script adaptor in a professional studio.",
        f"Each line below is a {tgt} subtitle line for a video. The dubbed voice must say each line in about its \"secs\" time at normal speaking speed.",
        f"The lines come from {src} speech. Rewrite each line in natural, fluent {tgt} with fewer words so it fits the time. Keep the full meaning and tone.",
        "Use short common words and contractions. Do not add new facts. Keep names, numbers and technical terms correct.",
        "Every id must appear exactly once, in the same order, with ids unchanged.",
        'Output JSON only, in this shape: {"segments":[{"id":0,"text":"..."}]}',
        "",
        "Lines to shorten (JSON):",
        json.dumps(items, ensure_ascii=False),
    ])
    _, raw = _generate(prompt)
    data = _parse_json(raw)
    got = data.get("segments") if isinstance(data, dict) else data
    out = list(texts)
    if isinstance(got, list):
        for item in got:
            if isinstance(item, dict) and "id" in item and "text" in item:
                try:
                    i = int(item["id"])
                    t = str(item["text"] or "").strip()
                except Exception:
                    continue
                if 0 <= i < len(out) and t:
                    out[i] = t
    return out


def _transcribe_prompt(source):
    src = LANG_NAMES.get(source, source or "the spoken language")
    return (
        f"You are a professional speech-to-text engine for a video dubbing studio.\n"
        f"Transcribe the speech in this audio exactly as spoken, in {src} script.\n"
        "Rules:\n"
        "- The speaker may mix English words into the speech. Write those words in English (Latin script), for example: AI, IT industry, full stack, developer, opportunity.\n"
        "- Keep names of people, companies and places correct.\n"
        "- Split the speech into short subtitle segments: one sentence or clause per segment, about 4 to 14 words.\n"
        "- Give start and end time in seconds from the beginning of this audio, as numbers. Segments must not overlap.\n"
        "- For each segment add \"gender\": \"male\" or \"female\" - the voice of the person who speaks in that segment, judged from the sound of the voice (a man can have a high voice).\n"
        "- Do not translate. Do not add comments. If there is no speech, return an empty list.\n"
        'Output JSON only: {"segments":[{"start":0.0,"end":2.5,"text":"...","gender":"female"}]}'
    )


def _audio_part(pcm):
    """Make a Gemini inline audio part (16 kHz mono WAV) from float PCM."""
    import base64
    import io
    import wave

    import numpy as np

    arr = (np.clip(np.asarray(pcm, dtype=np.float32), -1.0, 1.0) * 32767.0).astype("<i2").tobytes()
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(16000)
        w.writeframes(arr)
    return {"inlineData": {"mimeType": "audio/wav", "data": base64.b64encode(buf.getvalue()).decode("ascii")}}


GENDER_LINES_SCHEMA = {
    "type": "OBJECT",
    "properties": {
        "lines": {
            "type": "ARRAY",
            "items": {
                "type": "OBJECT",
                "properties": {"id": {"type": "INTEGER"}, "gender": {"type": "STRING"}},
                "required": ["id", "gender"],
            },
        }
    },
    "required": ["lines"],
}


def _clean_gender(value):
    g = str(value or "").strip().lower()
    if g in ("m", "man", "boy", "male voice"):
        return "male"
    if g in ("f", "woman", "girl", "female voice"):
        return "female"
    return g if g in ("male", "female") else ""


def label_genders(pcm, lines):
    """Ask Gemini for the speaker voice of each line in one audio chunk.
    lines = [(id, text, start_sec, end_sec)], times from the start of this audio chunk.
    Returns {id: "male" | "female"}."""
    if not api_key():
        raise RuntimeError("GEMINI_API_KEY is not set.")
    if not lines:
        return {}
    items = [{"id": int(i), "start": round(float(s), 2), "end": round(float(e), 2), "text": t}
             for i, t, s, e in lines]
    prompt = (
        "You are a casting director for a video dubbing studio.\n"
        "Listen to this audio. Each line below is one spoken line in this audio, with its start and end time in seconds from the start of this audio, and its transcript.\n"
        "For each line decide who speaks: \"male\" or \"female\". Judge from the sound of the voice only: a man can have a high voice and a woman can have a low voice. Do not guess from the words.\n"
        "Every id must appear exactly once, with the id unchanged.\n"
        'Output JSON only: {"lines":[{"id":0,"gender":"male"}]}'
    )
    parts = [_audio_part(pcm), {"text": prompt}, {"text": "Lines (JSON):\n" + json.dumps(items, ensure_ascii=False)}]
    _, raw = _generate(parts, schema=GENDER_LINES_SCHEMA, thinking=os.getenv("GEMINI_ASR_THINKING", "off"))
    data = _parse_json(raw)
    got = data.get("lines") if isinstance(data, dict) else data
    out = {}
    if isinstance(got, list):
        for item in got:
            if not isinstance(item, dict):
                continue
            try:
                i = int(item.get("id"))
            except Exception:
                continue
            g = _clean_gender(item.get("gender"))
            if g in ("male", "female"):
                out[i] = g
    return out


def transcribe_audio(pcm, source):
    """Transcribe one 16 kHz mono float PCM chunk with Gemini.
    Returns [(text, start_sec, end_sec, gender)]."""
    if not api_key():
        raise RuntimeError("GEMINI_API_KEY is not set.")
    parts = [_audio_part(pcm), {"text": _transcribe_prompt(source)}]
    # Thinking off is faster for speech-to-text (about 5-10 s for 45-100 s of speech) and keeps the same quality.
    _, raw = _generate(parts, schema=TIMED_SCHEMA, thinking=os.getenv("GEMINI_ASR_THINKING", "off"))
    data = _parse_json(raw)
    items = data.get("segments") if isinstance(data, dict) else data
    out = []
    if isinstance(items, list):
        for item in items:
            if not isinstance(item, dict):
                continue
            text = str(item.get("text") or "").strip()
            if not text:
                continue
            try:
                s = max(0.0, float(item.get("start", 0.0)))
                e = max(s + 0.2, float(item.get("end", s + 1.0)))
            except Exception:
                continue
            out.append((text, s, e, _clean_gender(item.get("gender"))))
    out.sort(key=lambda x: x[1])
    return out


FUSED_SCHEMA = {
    "type": "OBJECT",
    "properties": {
        "segments": {
            "type": "ARRAY",
            "items": {
                "type": "OBJECT",
                "properties": {
                    "start": {"type": "NUMBER"},
                    "end": {"type": "NUMBER"},
                    "text": {"type": "STRING"},
                    "translation": {"type": "STRING"},
                    "gender": {"type": "STRING"},
                },
                "required": ["start", "end", "text", "translation", "gender"],
            },
        }
    },
    "required": ["segments"],
}


def _fused_prompt(source, target):
    src = LANG_NAMES.get(source, source or "the spoken language")
    tgt = LANG_NAMES.get(target, target)
    return (
        f"You are a professional speech-to-text and subtitle translation engine for a dubbing studio.\n"
        f"Listen to this audio. The speech is in {src}; the speaker may mix English words into it.\n"
        f"1. Transcribe the speech exactly as spoken, in {src} script. Keep mixed English words (AI, IT industry, full stack, developer, ChatGPT and so on) in English.\n"
        f"2. Translate each segment into natural, fluent {tgt} that a native speaker would use in a professional video. Translate the meaning, not the words. Keep names, numbers and technical terms correct.\n"
        f"   Keep each translation short enough to say comfortably in the same time as the original segment. Drop filler words when needed; do not drop the meaning.\n"
        f"   Be exact: keep every fact and number, and keep negation (no, not, never) correct. Translate idioms by meaning, not word for word. Use the same {tgt} word for a repeated {src} term. Do not leave {src} words in the {tgt} line unless they are names.\n"
        "3. Split at sentences or clauses: 4 to 12 words per segment, at most 5 seconds per segment. Do not merge many sentences into one segment.\n"
        "4. Give start and end time in seconds from the beginning of this audio. Segments must not overlap.\n"
        "5. For each segment add \"gender\": \"male\" or \"female\" - the voice of the person who speaks in that segment, judged from the sound of the voice (a man can have a high voice).\n"
        "6. Do not add comments. If there is no speech, return an empty list.\n"
        'Output JSON only: {"segments":[{"start":0.0,"end":2.5,"text":"...","translation":"...","gender":"female"}]}'
    )


def transcribe_translate_audio(pcm, source, target="en"):
    """Transcribe and translate one PCM chunk in ONE Gemini call.
    Returns [(source_text, translated_text, start_sec, end_sec, gender)]. This removes one full cloud
    round trip for the common Tamil to English job."""
    if not api_key():
        raise RuntimeError("GEMINI_API_KEY is not set.")
    parts = [_audio_part(pcm), {"text": _fused_prompt(source, target)}]
    _, raw = _generate(parts, schema=FUSED_SCHEMA, thinking=os.getenv("GEMINI_ASR_THINKING", "off"))
    data = _parse_json(raw)
    items = data.get("segments") if isinstance(data, dict) else data
    out = []
    if isinstance(items, list):
        for item in items:
            if not isinstance(item, dict):
                continue
            text = str(item.get("text") or "").strip()
            trans = str(item.get("translation") or "").strip()
            if not text:
                continue
            try:
                s = max(0.0, float(item.get("start", 0.0)))
                e = max(s + 0.2, float(item.get("end", s + 1.0)))
            except Exception:
                continue
            out.append((text, trans, s, e, _clean_gender(item.get("gender"))))
    out.sort(key=lambda x: x[2])
    return out
