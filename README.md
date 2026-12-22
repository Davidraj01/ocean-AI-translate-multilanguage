# OceanVoice — Multilingual Video Dubbing Studio

A standalone Windows-friendly prototype for creating a single MP4 with dubbed audio tracks. The in-page player keeps the original audio as a selectable track. The downloaded MP4 holds only the dubbed tracks, so every player plays the translated audio.

## Features
- Upload MP4, MOV, MKV or WebM videos up to 10 minutes / 2 GB.
- Transcribe speech with faster-whisper (`tiny` model by default). Tamil speech uses `shrirajh/parakeet-tamil-kili` (Parakeet TDT fine-tuned for conversational Tamil + English), because Whisper tiny/small give a poor Tamil transcript. It keeps mixed English words in Latin script ("AI", "IT industry", "full stack", "productivity"), adds punctuation, and gives word timestamps for clean subtitle timing, so the English translation is accurate. A Tamil-script word clean-up (Python, Java, HR, full stack, ...) runs before translation for any English words that stay in Tamil script. The older AI4Bharat IndicConformer model is kept as a fallback (`TAMIL_ASR_BACKEND=indic`).
- "Spoken language in the video" selector: Auto-detect (default) or pick the spoken language (Tamil or English). The app translates Tamil to English, or English to Tamil. Other languages are not supported in this version.
- Download button inside the preview player.
- Translate transcript segments into 2 languages: Tamil and English.
- Generate natural neural speech with Microsoft Edge TTS.
- Mux the dubbed audio tracks into one MP4 using FFmpeg. The original audio is kept as a selectable track in the page player, not in the downloaded MP4.
- In-page preview player with an Audio track menu, mute/volume controls and subtitles in the selected audio language.
- The downloaded MP4 has subtitles burned into the video in the default audio language: English text for English audio, Tamil text for Tamil audio. Other selected languages are added as soft subtitle tracks.
- Generation starts automatically when you choose a video. Changing the language choice stops the old job and starts a new one.
- Videos are not stored: uploads and temporary files are deleted after processing, results after download.
- Download the finished MP4.



## Important prototype limitations
- This is a local development prototype, **not a production-secure company deployment**. It has no employee login, access control, audit logs, cloud storage, retention policy, or job queue.
- Translation uses an unofficial Google Translate wrapper and Edge TTS is an online service. They are not guaranteed service-level APIs; check their terms and your company's policies before business use.
- Speech timing is approximate. Segment-by-segment dubbing may sound unnatural or be sped up to fit. Review every output before publishing.
- Only Tamil and English are enabled. If auto-detect finds another spoken language, the job stops with an error.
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
4. Double-click `run_windows.bat` . The app starts on port 8000 at http://127.0.0.1:8000 . To use a different port, set `PORT` before launch, for example `set PORT=8080`.
5. Open http://127.0.0.1:8000 in your browser. Upload a short test video, choose one or more available target languages, and start processing.
6. Download the finished MP4. Use VLC → Audio → Audio Track to switch tracks.

## Production accuracy: Google Cloud engine (optional, paid)
For Google-level accuracy, set `DUBBING_ENGINE=google`. The app then uses Google Cloud Speech-to-Text (the `chirp_3` model), Cloud Translation and Cloud Text-to-Speech (Chirp 3 HD voices when the locale has one). Without a key, the app stays on the local models.
1. Create a Google Cloud project and enable billing.
2. Enable these APIs in the project: Speech-to-Text, Cloud Translation, Cloud Text-to-Speech.
3. Create a service account, give it access to these APIs (for a quick test the Editor role works; for production use the least-privilege client roles), and download its JSON key.
4. Set these environment variables, then start the app with `run_windows.bat`:
```powershell
$env:GOOGLE_APPLICATION_CREDENTIALS="C:\keys\oceanvoice.json"   # path to your service account JSON key
$env:DUBBING_ENGINE="google"                                    # google (cloud, paid) or local
$env:GOOGLE_CLOUD_PROJECT="your-project-id"                     # optional, read from the key file
$env:GOOGLE_SPEECH_MODEL="chirp_3"                              # chirp_3 (best), falls back to long
$env:GOOGLE_SPEECH_LOCATION="us"                                # chirp_3 needs a regional endpoint such as us
```
What changes with the Google engine:
- Speech is cut at pauses into chunks under 1 minute (the sync limit). Each chunk goes to Google Speech-to-Text with word timestamps.
- Translation uses the paid Cloud Translation API. The free Google Translate wrapper is the fallback if a call fails.
- Voices use Cloud Text-to-Speech. The app picks the best voice for each locale: Chirp 3 HD, then Chirp HD, Neural2, Wavenet or Standard.
- Cost: Google bills per minute of speech, per character of translation and per character of speech. Chirp 3 HD voices cost more than standard voices. Check the Google Cloud pricing pages before you use it.
- Accuracy is still not 100%. Review names, numbers and fast speech before publishing.

## Free accuracy boost: Gemini translator (Google AI Studio, free key)
Tamil -> English accuracy is mostly a translation problem. By default the app translates each subtitle segment alone through the free Google Translate web call. When you set a free `GEMINI_API_KEY`, the app sends the whole transcript to Gemini with context, so idioms, mixed English words, names and technical terms come out correct.
1. Open https://aistudio.google.com/api-keys and create a free API key.
2. Put the key in a local `.env` file (easiest, and it stays out of git and chat). Copy `.env.example` to `.env` and paste the key:
```text
GEMINI_API_KEY=your-free-key
GEMINI_MODEL=gemini-3.5-flash-lite
```
Or set it in the shell before you start `run_windows.bat`:
```powershell
$env:GEMINI_API_KEY="your-free-key"
$env:GEMINI_MODEL="gemini-3.5-flash-lite"   # optional, this is the default; falls back to gemini-3.8-flash
$env:GEMINI_THINKING="low"                  # optional, low (default) keeps batches fast; off disables thinking
```
The default model `gemini-3.5-flash-lite` with low thinking translates 5 lines in about 4 seconds. `gemini-3.8-flash` gives slightly richer wording but is slower and is often busy (503) on the free tier; the app then retries it with short waits and moves to the next model.
`.env` is read when the app starts. A variable already set in the shell wins over `.env`. `.env` is in `.gitignore`, so it is not committed. Never paste keys in chat, issues or screenshots.
What changes with the Gemini translator:
- All subtitle segments go to Gemini in batches with the full transcript as context. Long videos send the lines around each batch, so the nearest context is always kept. Output is JSON, so segment order and timing stay the same.
- Accuracy review: a second Gemini pass reads each original line next to its translation and fixes wrong meaning, dropped negation, names, numbers, idioms and inconsistent terms. Good lines stay the same. A failed review keeps the first result. The review runs at the same time as voice generation, so it adds almost no wait: only the lines it changed get a new voice. Review batches are small (at most 25 lines and about 4000 characters) and run in parallel (`GEMINI_REVIEW_WORKERS=8`).
- Accuracy rules in the prompts: keep facts, numbers and negation exact; translate idioms by meaning; use one term for a repeated word; do not leave source-script words in the line.
- No machine translation is 100% exact. For the highest accuracy, add context in the spoken-language selector (pick Tamil instead of Auto) and read the subtitles once after the job.
- If Gemini fails (quota, network, bad key), the app logs the reason and uses the free Google Translate fallback. The job does not stop.
- Free-tier limits apply (requests per minute and per day). Long videos use more requests.
- Set `DUBBING_TRANSLATOR=google|gemini|free` to force one translator. Default `auto` picks Google Cloud when the Google engine is on, else Gemini when a key is set, else free Google Translate.

### Speed: Gemini speech-to-text (free, cloud)
With `GEMINI_API_KEY` set, the app also uses Gemini to transcribe the speech. The local Tamil model needs about 2x the video length on CPU; Gemini transcribes 100 seconds of Tamil in about 8 seconds with parallel chunks. If Gemini fails, the app falls back to the local model.
Measured on a 2-core laptop with the 100 s Tamil test clip: upload 0.5 s, speech-to-text with English translation in one Gemini call 10 s, English self-check 0 s (only broken lines are retried), voices 3.5 s, MP4 mix 2.5-5 s, preview 0.3 s. Process total 22-34 s; the range comes from Gemini cloud response time.
One call for English: when English is a target, Gemini transcribes the speech and translates it into English in the same request (same speed as transcription alone, about 7.5 s per 100 s of speech). The separate English translation step is skipped. Tamil is translated after the transcription. A 5-second total is not possible for a full video: speech recognition, translation and voice generation each need at least one cloud round trip. Short clips (up to about 20 s) finish in about 10-15 s.
How the speed is kept high:
- Speech chunks: the app cuts speech into chunks of about `GEMINI_ASR_CHUNK` seconds (default 45) and sends them in parallel, 6 at a time. A shorter chunk gets a faster answer: 50 s of speech took 5.2 s and 100 s took 10.0 s in one fused Gemini call, so a 100 s video now sends 2-3 chunks at the same time. A 10-minute video should finish in about 1 minute (estimate, not measured).
- Transcription uses thinking off (`GEMINI_ASR_THINKING=off`); translation uses low thinking.
- Voice level is set with `speechnorm` instead of `loudnorm`: 4x faster (3.7 s instead of 10.6 s for a 100 s mix) with the same voice level (mean about -17.6 dB, peak -0.4 dB in the test).
- Translation batches run in parallel (`GEMINI_TRANSLATE_WORKERS=4`).
- The English self-check only calls Gemini for broken lines. The round-trip score is off by default (`ENGLISH_SCORE=1` turns it on).
- The preview player reuses the finished MP4 as a hardlink, so no second video copy is made.
Settings: `GEMINI_ASR=off` uses the local speech model only; `GEMINI_ASR_CHUNK=45` is the audio seconds per request (default 45); `GEMINI_ASR_WORKERS=6` is the number of parallel speech requests; `TTS_CONCURRENCY=32` is the number of parallel voice requests.

### Male and female voices
Each speech segment gets a voice that matches the speaker. First, the Gemini speech-to-text model listens to the audio and gives a male or female label for each line; the app uses that label as is. This also works for a man with a high voice, where pitch alone looks female. When the local speech model runs (no Gemini), the app measures the base pitch of each line with a small numpy check (YIN test below 500 Hz): below about 165 Hz is male speech, above is female. When a male and a female speaker both talk, every line gets the voice that matches its own speaker. The limit is the middle point between the male and female pitch groups. A line within 10% of that limit keeps the voice of the line before, and a line with no clear pitch keeps the voice of the line before. When all lines have the same pitch range (one speaker), every line uses the same voice, so one unclear line cannot flip the voice. Male speech uses the male voice of the target language (for example `ta-IN-ValluvarNeural`, `en-US-AndrewNeural`), female speech uses the female voice (`ta-IN-PallaviNeural`, `en-US-JennyNeural`). The Google Cloud engine picks the voice by its `ssmlGender` field.

### Cloned CEO voice (optional, Fish Audio)
When a voice sample is uploaded, the page uses the cloned voice (for example a CEO voice) as the male voice: every male line is spoken by the clone, and female lines keep the female voice. There is no box to tick; it works automatically. It uses Fish Audio instant voice cloning with the free developer model `s3-pro-free`. Check the Fish Audio terms of use for your company before business use.
1. Create a Fish Audio account and an API key at https://fish.audio/app/api-keys. Paste it in `.env`:
```text
FISH_API_KEY=your-fish-audio-key
```
2. Restart the server. In step 02 of the page, choose the voice sample (MP3, WAV, M4A, OGG, FLAC or WebM, 10 to 60 seconds of clear speech, one speaker, no music). The app clones the voice one time and keeps the voice id in `voices/ceo_voice.json`. The `voices/` folder is not committed to git.
3. Choose the target language and upload the video. Every male line is spoken by the cloned voice. If you upload a new sample, the app makes a new clone and deletes the old one.
- The sample is stored on disk in `voices/` (like `.env`, it stays local). Remove the folder to reset.
- Clone routes: the app first makes a saved voice model (`POST /model`, needs the `models:write` scope on the API key) and keeps its id in `voices/ceo_voice.json`. If the key has no `models:write` scope, the app makes an inline clone instead: it keeps a 10 to 25 second clip and its transcript in `voices/ceo_ref.wav` and `voices/ceo_ref.json` and sends them with each line. Inline clone needs only `tts:write` and `GEMINI_API_KEY`.
- Model: `FISH_MODEL=s3-pro-free` (default, free under fair-use limits). Fish Audio says it speaks 68 languages, including Tamil, English, Hindi, Malayalam, Telugu, Kannada, Sinhala, Arabic and French. Set `FISH_MODEL=s3-pro` (paid) or another Fish Audio model if you have API credit.
- `FISH_VOICE_ID` uses a voice that is already cloned on the Fish Audio site (the sample upload is skipped). `CLONE_TTS_CONCURRENCY` (default 4) sets parallel requests to the cloned voice.
- The cloned CEO voice replaces the male voice only. Female lines still use the female voice. Remove the `voices/` folder to stop using the clone and go back to the normal male voice.

### Free official voices: Azure Speech (optional, free tier)
Edge TTS is free but unofficial. For an official Microsoft license at no cost, add an Azure Speech resource on the Free F0 tier. It gives 0.5 million neural characters a month (about 80,000 English words) and uses the same Microsoft neural voices the app already picks (for example `en-US-JennyNeural`, `en-US-AndrewNeural`, `ta-IN-PallaviNeural`).
1. Sign in to https://portal.azure.com and create a **Speech service** resource (Create a resource → AI services → Speech).
2. For Pricing tier choose **Free F0**. Pick a region near you, for example `centralindia`.
3. After the resource is ready, open **Keys and Endpoint**. Copy **KEY 1** and the **Location/Region**.
4. Put them in the local `.env` file (copy `.env.example` to `.env`):
```text
AZURE_SPEECH_KEY=your-azure-key
AZURE_SPEECH_REGION=centralindia
```
Or set them in the shell before you start `run_windows.bat`:
```powershell
$env:AZURE_SPEECH_KEY="your-azure-key"
$env:AZURE_SPEECH_REGION="centralindia"
$env:DUBBING_TTS="auto"          # auto (default), azure or edge
```
What changes with Azure voices:
- Each line goes to the official Azure Speech REST call with the same male/female voice the app already selects.
- The free tier allows 20 voice requests per 60 seconds. The app sends up to `AZURE_TTS_RPM` (default 18) lines per minute to Azure. Extra lines, or lines that fail, use Edge TTS with the same voice, so the job never stops. The server log prints `Azure voice: N line(s) used the Edge TTS fallback (reason)`.
- Azure asks for a phone number and a card to verify your identity when you sign up. A Free F0 resource does not charge you; when the monthly allowance is used up, Azure refuses requests and the app uses Edge TTS.
- `DUBBING_TTS=edge` turns Azure voices off. The Google Cloud engine (`DUBBING_ENGINE=google`) has its own voices and is not changed by this setting.
- The Speech resource itself is a Microsoft service with its own terms of use. Check them for your company before business use.

### Natural voice speed
Each dubbed line plays at normal speaking speed. The app never slows a voice below normal speed. A line may use up to `DUB_EXTRA_TIME` seconds (default 1.0) from the pause after it, so a slightly longer translation still fits. If a line is still too long, the voice is sped up only as much as it needs, so no word is cut off. Normal lines stay near x1.0-1.3. The Gemini translation prompt also asks for short lines that fit the original speaking time. The server log prints one line per language, for example `Voice timing en: natural 13/23 lines, fastest x1.30, trimmed 0`. Set `DUB_HARD_TEMPO` (default 1.9) to change the speed-up limit; a lower value makes the voice slower but can cut the end of long lines.

### English self-check (always on)
After translation, the app checks every English line. A line is flagged when it is empty, still has Tamil text, or is far shorter or longer than the source line. Flagged lines are translated again per segment, and the fixed line is kept. Then every English line is translated back to Tamil and the round-trip score goes to the server log, for example `English self-check: flagged lines 1, fixed 1, round-trip score 0.25`. Spoken Tamil and written Tamil use different words, so the score is a rough signal only (about 0.2–0.4 is normal). This check never stops a job.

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
  app/azure_tts.py
  app/gemini_engine.py
  app/google_engine.py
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
