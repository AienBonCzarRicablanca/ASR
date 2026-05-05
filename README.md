This folder contains files to deploy the Whisper ASR scoring service to a Hugging Face "Docker" Space.

Files:
- Dockerfile            : Docker image including ffmpeg and Python deps
- requirements.txt      : Python requirements
- asr_api.py            : Flask app; accepts multipart file uploads at POST /analyze

Quick steps to deploy to Hugging Face Spaces (Docker Space):
1. Create a new Space on Hugging Face and choose "Docker" as the SDK.
2. Upload the contents of this folder (Dockerfile, requirements.txt, asr_api.py, README.md).
3. Optionally set these repository secrets / env vars in the Space settings:
   - `WHISPER_MODEL` (default: `openai/whisper-small`) to change model
   - `PORT` (optional, default 7860)

Usage (after running):
- Health: GET /health
- Analyze (multipart upload): POST /analyze with form-data:
    - `audio_file` : binary file (wav/mp3/ogg)
    - `reference_text` : optional reference string for scoring

Example curl (upload):
```bash
curl -X POST "http://<HOST>/analyze" \
  -F "audio_file=@/path/to/file.mp3" \
  -F "reference_text=This is the reference text"
```

Notes:
- The container installs `ffmpeg` and expects it to be available for normalization.
- Model download may take time on first startup (cold start). Choose a smaller model (e.g., `openai/whisper-small`) if startup time and size are concerns.
- Hugging Face Spaces has resource limits; large Whisper models may not fit. Use a smaller model if you hit memory limits.
