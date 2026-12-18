# OceanVoice — Multilingual Video Dubbing Studio

A standalone Windows-friendly prototype for creating a single MP4 containing the original audio plus additional selectable dubbed audio tracks.

## Features
- Upload MP4, MOV, MKV or WebM videos up to 10 minutes / 2 GB.
- Transcribe speech with faster-whisper (`tiny` model by default).
- Translate transcript segments into 15 languages: Tamil, English, Hindi, Malayalam, Sinhala, Bengali, Indonesian, Malay, Filipino, Thai, Vietnamese, Māori, Swahili, Arabic, French.
- Generate natural neural speech with Microsoft Edge TTS.
- Mux dubbed tracks and the original audio track into one MP4 using FFmpeg.
- In-page preview player with an Audio track menu, mute/volume controls and subtitles in the selected audio language.
- Generation starts automatically when you choose a video. Changing the language choice stops the old job and starts a new one.
- Videos are not stored: uploads and temporary files are deleted after processing, results after download.
- Download the finished MP4.

## Port
The app runs on port **8000** by default.
- Start: `run_windows.bat`, or `.venv\Scripts\python.exe -m uvicorn app.main:app --host 127.0.0.1 --port 8000`
- Open: http://127.0.0.1:8000
- Change the port: set `PORT` before start, for example `set PORT=8080` and `python -m app.main`.
- API base URL: `http://127.0.0.1:8000` (endpoints: `/api/languages`, `/api/upload`, `/api/process/{job_id}`, `/api/cancel/{job_id}`, `/api/status/{job_id}`, `/api/download/{job_id}`, `/api/preview/{job_id}/{name}`).

## Important prototype limitations
- This is a local development prototype, **not a production-secure company deployment**. It has no employee login, access control, audit logs, cloud storage, retention policy, or job queue.
- Translation uses an unofficial Google Translate wrapper and Edge TTS is an online service. They are not guaranteed service-level APIs; check their terms and your company's policies before business use.
- Speech timing is approximate. Segment-by-segment dubbing may sound unnatural or be sped up to fit. Review every output before publishing.
- Languages without a configured voice are shown as unavailable. The language list is extensible, but translation and voice availability must be tested individually. Fijian, Samoan and Tongan are not enabled in this starter.
- MP4 audio-track selection depends on the player. The generated MP4 has language metadata; VLC and many desktop players support track selection. Browsers vary. For a reliable website language selector, a later production version should use HLS with separate audio renditions and an HLS-capable web player.
- First run downloads the Whisper model and requires internet. CPU processing can take a while. 5–10 minute videos may require substantial RAM and disk space.

## Requirements
- Windows 10/11
- Python 3.11 recommended
- FFmpeg and FFprobe installed and added to PATH
- Internet connection for package installation, translation and Edge TTS
- 8 GB RAM minimum recommended; 16 GB preferred

## Install FFmpeg
Install FFmpeg from https://ffmpeg.org/download.html or a trusted Windows package manager. Confirm these commands work in a new terminal:
```powershell
ffmpeg -version
ffprobe -version
```

## Run
1. Extract the ZIP.
2. Install Python 3.11.
3. Install FFmpeg and add its `bin` folder to PATH.
4. Double-click `run_windows.bat` (port 8000).
5. Open http://127.0.0.1:8000.
6. Upload a short test video, choose one or more available target languages, and start processing.
7. Download the finished MP4. Use VLC → Audio → Audio Track to switch tracks.

## Optional Whisper settings
Set environment variables before launching:
```powershell
$env:WHISPER_MODEL="tiny"   # tiny (default, fastest), base, small, medium, large-v3
$env:WHISPER_DEVICE="cpu"
$env:WHISPER_COMPUTE_TYPE="int8"
```
For a GPU setup, install the appropriate CUDA/cuDNN dependencies and configure the device and compute type carefully.

## Project layout
```text
ocean_multilingual_dubbing/
  app/main.py
  static/index.html
  static/style.css
  static/app.js
  uploads/
  outputs/
  requirements.txt
  run_windows.bat
```

## Company deployment checklist
Before hosting this for employees or customers, add:
- SSO or secure employee authentication and role-based authorization.
- HTTPS, upload validation, malware scanning, rate limits and quotas.
- Private object storage, signed download links and automatic deletion/retention.
- A background worker queue, progress persistence and retry handling.
- Proper licensed translation/TTS services or self-hosted models.
- Per-language human review and consent/rights checks for uploaded video and voices.
- HLS packaging and browser audio-language selector for dependable web playback.
- Monitoring, backups, privacy notice and company-approved data handling.
