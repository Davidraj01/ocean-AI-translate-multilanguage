import os, uuid, shutil, subprocess, json, asyncio, threading, time
import requests
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Optional
from fastapi import FastAPI, UploadFile, File, Form, HTTPException, BackgroundTasks
from fastapi.responses import FileResponse, HTMLResponse
from fastapi.staticfiles import StaticFiles
from faster_whisper import WhisperModel
from deep_translator import GoogleTranslator
import edge_tts

ROOT = Path(__file__).resolve().parent.parent
UPLOADS, OUTPUTS = ROOT / "uploads", ROOT / "outputs"
UPLOADS.mkdir(exist_ok=True); OUTPUTS.mkdir(exist_ok=True)
app = FastAPI(title="OceanVoice - Multilingual Video Dubbing")
app.mount("/static", StaticFiles(directory=str(ROOT / "static")), name="static")

LANGUAGES = {
    "ta": {"name":"Tamil","voice":"ta-IN-PallaviNeural"},
    "en": {"name":"English","voice":"en-US-JennyNeural"},
    "hi": {"name":"Hindi","voice":"hi-IN-SwaraNeural"},
    "ml": {"name":"Malayalam","voice":"ml-IN-SobhanaNeural"},
    "si": {"name":"Sinhala","voice":"si-LK-ThiliniNeural"},
    "bn": {"name":"Bengali","voice":"bn-IN-TanishaaNeural"},
    "id": {"name":"Indonesian","voice":"id-ID-GadisNeural"},
    "ms": {"name":"Malay","voice":"ms-MY-YasminNeural"},
    "fil": {"name":"Filipino","voice":"fil-PH-BlessicaNeural"},
    "th": {"name":"Thai","voice":"th-TH-PremwadeeNeural"},
    "vi": {"name":"Vietnamese","voice":"vi-VN-HoaiMyNeural"},
    "fj": {"name":"Fijian (translation support varies)","voice":None},
    "sm": {"name":"Samoan (translation support varies)","voice":None},
    "mi": {"name":"Māori","voice":"mi-NZ-MaiaNeural"},
    "to": {"name":"Tongan (translation support varies)","voice":None},
    "sw": {"name":"Swahili","voice":"sw-KE-ZuriNeural"},
    "ar": {"name":"Arabic","voice":"ar-SA-ZariyahNeural"},
    "fr": {"name":"French","voice":"fr-FR-DeniseNeural"}
}
jobs = {}
# MP4 language tags need 3-letter ISO 639-2 codes.
ISO_CODES = {
    "ta":"tam","en":"eng","hi":"hin","ml":"mal","si":"sin","bn":"ben","id":"ind",
    "ms":"msa","fil":"fil","th":"tha","vi":"vie","fj":"fij","sm":"smo","mi":"mri",
    "to":"ton","sw":"swa","ar":"ara","fr":"fra"
}

# --- Fast settings: tiny model, single beam, keep model loaded between jobs ---
_model = None
_model_lock = threading.Lock()
_transcribe_lock = threading.Lock()
TTS_CONCURRENCY = int(os.getenv("TTS_CONCURRENCY", "16"))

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

# Load the speech model in the background as soon as the server starts.
threading.Thread(target=get_model, daemon=True).start()

def run(cmd):
    p = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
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
    r = requests.get(
        "https://clients5.google.com/translate_a/t",
        params={"client": "dict-chrome-ex", "sl": source, "tl": code, "q": texts},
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

class JobCancelled(Exception):
    pass

def process_video(job_id, input_path, target_codes):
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

        set_progress("Transcribing original speech")
        transcript = []
        detect_result = {}
        check_cancel()
        with _transcribe_lock:
            check_cancel()
            model = get_model()
            segments, info = model.transcribe(
                str(wav),
                vad_filter=True,
                beam_size=1,
                best_of=1,
                condition_on_previous_text=False,
                word_timestamps=False,
            )
            for s in segments:
                text = s.text.strip()
                if text:
                    transcript.append({"start":float(s.start),"end":float(s.end),"text":text})
                    if len(transcript) % 10 == 0:
                        set_progress(f"Transcribing original speech - {len(transcript)} segments")
                        check_cancel()
            detect_result["language"] = info.language
        check_cancel()
        if not transcript:
            raise RuntimeError("No speech was detected in this video.")
        (work/"transcript.json").write_text(json.dumps({"language":detect_result.get("language"),"segments":transcript},ensure_ascii=False,indent=2),encoding="utf-8")

        # Translate all segments per language in one request each (in parallel across languages).
        set_progress(f"Translating into {len(target_codes)} language(s)")
        texts = [seg["text"] for seg in transcript]
        source_lang = detect_result.get("language") or "auto"
        with ThreadPoolExecutor(max_workers=max(1, len(target_codes))) as tp:
            translated_lists = list(tp.map(lambda code: translate_batch(texts, code, source_lang), target_codes))
        translations = dict(zip(target_codes, translated_lists))
        check_cancel()

        # Generate all voice segments in parallel with a timeout so a stuck request cannot stall the job.
        set_progress(f"Generating voices for {len(target_codes)} language(s)")
        loop = asyncio.new_event_loop()
        tts_sem = asyncio.Semaphore(TTS_CONCURRENCY)
        tts_files = {code: {} for code in target_codes}
        failures = []

        async def dub_segment(code, n, text):
            mp3 = work / f"{code}_{n}.mp3"
            async with tts_sem:
                if jobs.get(job_id, {}).get("cancelled"):
                    return
                last = None
                for attempt in range(3):
                    if jobs.get(job_id, {}).get("cancelled"):
                        return
                    try:
                        await asyncio.wait_for(
                            edge_tts.Communicate(text, LANGUAGES[code]["voice"]).save(str(mp3)),
                            timeout=12,
                        )
                        if mp3.exists() and mp3.stat().st_size > 0:
                            tts_files[code][n] = mp3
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
                    tasks.append(dub_segment(code, n, text or transcript[n]["text"]))
            await asyncio.gather(*tasks)

        loop.run_until_complete(dub_all())
        loop.close()
        check_cancel()
        if failures:
            raise RuntimeError(failures[0])

        check_cancel()
        set_progress("Measuring generated audio")
        def probe(item):
            code, n, path = item
            return code, n, ffprobe_duration(path)
        probe_items = [(code, n, p) for code in target_codes for n, p in tts_files[code].items()]
        with ThreadPoolExecutor(max_workers=8) as pp:
            durations = {(code, n): d for code, n, d in pp.map(probe, probe_items)}
        for code in target_codes:
            if len(tts_files[code]) != len(transcript):
                raise RuntimeError(f"Could not generate all voice segments for {LANGUAGES[code]['name']}.")

        check_cancel()
        set_progress("Mixing audio tracks into MP4")
        # Single FFmpeg pass: fit each segment to its time slot, place it at the segment start, mix, and mux.
        cmd = ["ffmpeg","-y","-i",str(input_path)]
        filter_parts = []
        input_index = 1
        seg_inputs = {}
        for code in target_codes:
            for n in range(len(transcript)):
                mp3 = tts_files[code][n]
                cmd += ["-i", str(mp3)]
                seg_inputs[(code, n)] = input_index
                input_index += 1
        for code in target_codes:
            sequence = []
            previous_end = 0.0
            for n, seg in enumerate(transcript):
                dur = max(0.25, seg["end"] - seg["start"])
                actual = durations.get((code, n), 0)
                if actual <= 0:
                    raise RuntimeError("Generated voice segment is empty.")
                # Speed up the voice so it fits the original segment window (same limits as before).
                speed = max(0.5, min(2.0, actual / dur))
                tempo = f"atempo={speed:.5f}," if abs(speed - 1.0) > 0.02 else ""
                idx = seg_inputs[(code, n)]
                gap = max(0.0, seg["start"] - previous_end)
                if gap > 0.02:
                    glabel = f"g{code}{n}"
                    filter_parts.append(f"anullsrc=r=44100:cl=stereo,atrim=duration={gap:.3f}[{glabel}]")
                    sequence.append(f"[{glabel}]")
                label = f"s{code}{n}"
                filter_parts.append(
                    f"[{idx}:a]{tempo}apad,atrim=duration={dur:.3f},"
                    f"aresample=44100,aformat=channel_layouts=stereo[{label}]"
                )
                sequence.append(f"[{label}]")
                previous_end = seg["end"]
            # Normalize loudness so the dubbed voice is clear and easy to hear.
            norm = ",loudnorm=I=-16:TP=-1.5:LRA=11,aresample=44100"
            if len(sequence) == 1:
                filter_parts.append(f"{sequence[0]}apad,atrim=duration={total_duration:.3f}{norm}[m{code}]")
            else:
                filter_parts.append(
                    f"{''.join(sequence)}concat=n={len(sequence)}:v=0:a=1,"
                    f"apad,atrim=duration={total_duration:.3f}{norm}[m{code}]"
                )
        cmd += ["-filter_complex", ";".join(filter_parts)]
        # Put the dubbed tracks first so every player plays the translation by default.
        # The original audio is kept as the last selectable track.
        cmd += ["-map","0:v:0"]
        for code in target_codes:
            cmd += ["-map", f"[m{code}]"]
        cmd += ["-map","0:a?"]
        cmd += ["-c:v","copy","-c:a","aac","-b:a","160k"]
        orig_codec = audio_codec(input_path)
        if orig_codec == "aac":
            # Copy the original audio when it is already AAC (faster than re-encoding).
            cmd += [f"-c:a:{len(target_codes)}", "copy"]
        for i, code in enumerate(target_codes):
            iso = ISO_CODES.get(code, code)
            cmd += [f"-metadata:s:a:{i}", f"language={iso}", f"-metadata:s:a:{i}", f"title={LANGUAGES[code]['name']}",
                    f"-disposition:a:{i}", "default" if i == 0 else "0"]
        cmd += [f"-metadata:s:a:{len(target_codes)}", "title=Original audio", f"-disposition:a:{len(target_codes)}", "0"]
        output = OUTPUTS / f"{job_id}_multilingual.mp4"
        cmd += ["-movflags","+faststart",str(output)]
        run(["ffmpeg","-nostdin","-loglevel","error"] + cmd[1:])

        # Build a temporary preview set for the in-page player: a video-only file and one
        # small audio file per track. This lets the user switch audio tracks like a pro player.
        # The files are removed after download or after PREVIEW_TTL seconds.
        set_progress("Preparing preview player")
        pv = OUTPUTS / f"{job_id}_preview"
        pv.mkdir(exist_ok=True)
        run(["ffmpeg","-nostdin","-y","-loglevel","error","-i",str(output),"-map","0:v:0","-c","copy","-movflags","+faststart",str(pv / "video.mp4")])
        tracks = []
        for i, code in enumerate(target_codes):
            name = f"audio_{i}.m4a"
            run(["ffmpeg","-nostdin","-y","-loglevel","error","-i",str(output),"-map",f"0:a:{i}","-c","copy",str(pv / name)])
            # Subtitles in the same language as this audio track.
            subs = [{"start":seg["start"],"end":seg["end"],"text":translations[code][n]} for n, seg in enumerate(transcript)]
            sub_name = f"subs_{i}.vtt"
            (pv / sub_name).write_text(make_vtt(subs), encoding="utf-8")
            tracks.append({"name":LANGUAGES[code]["name"],"src":f"/api/preview/{job_id}/{name}","subs":f"/api/preview/{job_id}/{sub_name}"})
        if orig_codec:
            name = "audio_original.m4a"
            run(["ffmpeg","-nostdin","-y","-loglevel","error","-i",str(output),"-map",f"0:a:{len(target_codes)}","-c","copy",str(pv / name)])
            orig_lang = detect_result.get("language") or ""
            orig_name = LANGUAGES.get(orig_lang,{}).get("name") or "Original"
            # Subtitles of the original speech, in the original language.
            (pv / "subs_original.vtt").write_text(make_vtt(transcript), encoding="utf-8")
            tracks.append({"name":f"{orig_name} [Original]","src":f"/api/preview/{job_id}/{name}","subs":f"/api/preview/{job_id}/subs_original.vtt"})

        elapsed = time.time() - started
        jobs[job_id] = {"status":"done","progress":f"Ready to download ({elapsed:.1f}s)","download":f"/api/download/{job_id}","languages":[LANGUAGES[c]["name"] for c in target_codes],"elapsed_seconds":round(elapsed,1),"preview":{"video":f"/api/preview/{job_id}/video.mp4","tracks":tracks}}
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

@app.post("/api/process/{job_id}")
async def start_process(job_id: str, languages: str = Form(...)):
    if job_id not in jobs: raise HTTPException(404,"Upload not found.")
    if jobs[job_id]["status"] == "processing": raise HTTPException(409,"Already processing.")
    codes = [c for c in languages.split(",") if c in LANGUAGES]
    if not codes: raise HTTPException(400,"Select at least one target language.")
    path = UPLOADS / jobs[job_id]["filename"]
    # Process in a background thread so the browser can poll status.
    threading.Thread(target=process_video, args=(job_id,path,codes), daemon=True).start()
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
    return FileResponse(path, filename="multilingual_video.mp4", media_type="video/mp4")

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
