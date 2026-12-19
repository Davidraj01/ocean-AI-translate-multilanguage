# OceanVoice — Multilingual Video Dubbing Studio

A standalone Windows-friendly prototype for creating a single MP4 with dubbed audio tracks. The in-page player keeps the original audio as a selectable track. The downloaded MP4 holds only the dubbed tracks, so every player plays the translated audio.

## Features
- Upload MP4, MOV, MKV or WebM videos up to 10 minutes / 2 GB.
- Transcribe speech with faster-whisper (`tiny` model by default). Tamil speech uses `shrirajh/parakeet-tamil-kili` (Parakeet TDT fine-tuned for conversational Tamil + English), because Whisper tiny/small give a poor Tamil transcript. It keeps mixed English words in Latin script ("AI", "IT industry", "full stack", "productivity"), adds punctuation, and gives word timestamps for clean subtitle timing, so the English translation is accurate. A Tamil-script word clean-up (Python, Java, HR, full stack, ...) runs before translation for any English words that stay in Tamil script. The older AI4Bharat IndicConformer model is kept as a fallback (`TAMIL_ASR_BACKEND=indic`).
- "Spoken language in the video" selector: Auto-detect (default) or pick the spoken language. If the video is Tamil, the app translates Tamil to English or any other selected language.
- Download button inside the preview player.
- Translate transcript segments into 15 languages: Tamil, English, Hindi, Malayalam, Sinhala, Bengali, Indonesian, Malay, Filipino, Thai, Vietnamese, Māori, Swahili, Arabic, French.
- Generate natural neural speech with Microsoft Edge TTS.
- Mux the dubbed audio tracks into one MP4 using FFmpeg. The original audio is kept as a selectable track in the page player, not in the downloaded MP4.
- In-page preview player with an Audio track menu, mute/volume controls and subtitles in the selected audio language.
- Generation starts automatically when you choose a video. Changing the language choice stops the old job and starts a new one.
- Videos are not stored: uploads and temporary files are deleted after processing, results after download.
- Download the finished MP4.



## Important prototype limitations
- This is a local development prototype, **not a production-secure company deployment**. It has no employee login, access control, audit logs, cloud storage, retention policy, or job queue.
- Translation uses an unofficial Google Translate wrapper and Edge TTS is an online service. They are not guaranteed service-level APIs; check their terms and your company's policies before business use.
- Speech timing is approximate. Segment-by-segment dubbing may sound unnatural or be sped up to fit. Review every output before publishing.
- Languages without a configured voice are shown as unavailable. The language list is extensible, but translation and voice availability must be tested individually. Fijian, Samoan and Tongan are not enabled in this starter.
- MP4 audio-track selection depends on the player. The generated MP4 has language metadata; VLC and many desktop players support track selection. Browsers vary. For a reliable website language selector, a later production version should use HLS with separate audio renditions and an HLS-capable web player.
- First run downloads the Whisper model and the Tamil model (`models/kili/onnx`, ~2.5 GB) and requires internet. The Tamil model needs about 3 GB of RAM and runs about 2× real time on a 2-core CPU. onnxruntime is pinned to 1.20.1 because newer versions run this model much slower.

## Requirements
- Windows 10/11
- Python 3.11 recommended
- FFmpeg and FFprobe installed and added to PATH
- Internet connection for package installation, translation and Edge TTS
- 8 GB RAM minimum recommended; 16 GB preferred
- 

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
4. Double-click `run_windows.bat` .
5. Upload a short test video, choose one or more available target languages, and start processing.
6. Download the finished MP4. Use VLC → Audio → Audio Track to switch tracks.

## Optional Whisper settings
Set environment variables before launching:
```powershell
$env:WHISPER_MODEL="tiny"   # tiny (default, fastest), base, small, medium, large-v3
$env:TAMIL_ASR_BACKEND="kili"                                        # kili (default, best accuracy) or indic (AI4Bharat IndicConformer)
$env:KILI_ASR_REPO="shrirajh/parakeet-tamil-kili"                    # Tamil + English model repository
$env:TAMIL_ASR_THREADS="4"                                           # CPU threads for the Tamil model
$env:TAMIL_ASR_PRECISION="fp32"                                      # fp32 (default, accurate); int8 is not used
# Only for TAMIL_ASR_BACKEND=indic:
$env:TAMIL_ASR_MODEL="OpenVoiceOS/ai4bharat-indicconformer-ta-onnx"
$env:TAMIL_ASR_QUANT=""                                              # empty = fp32, or int8
$env:TAMIL_ASR_WORKERS="4"                                           # parallel Tamil workers (default: CPU core count, max 4)
$env:WHISPER_DEVICE="cpu"
$env:WHISPER_COMPUTE_TYPE="int8"
```
For a GPU setup, install the appropriate CUDA/cuDNN dependencies and configure the device and compute type carefully.

## Project layout
```text
ocean_multilingual_dubbing/
  app/main.py
  app/kili_asr.py
  models/kili/onnx/  (downloaded on first run, not in git)
  static/index.html
  static/style.css
  static/app.js
  uploads/
  outputs/
  requirements.txt
  run_windows.bat
```

## Company deployment checklist
app starts on port 8000 at http://127.0.0.1:8000
Before hosting this for employees or customers, add:
- SSO or secure employee authentication and role-based authorization.
- HTTPS, upload validation, malware scanning, rate limits and quotas.
- Private object storage, signed download links and automatic deletion/retention.
- A background worker queue, progress persistence and retry handling.
- Proper licensed translation/TTS services or self-hosted models.
- Per-language human review and consent/rights checks for uploaded video and voices.
- HLS packaging and browser audio-language selector for dependable web playback.
- Monitoring, backups, privacy notice and company-approved data handling.
