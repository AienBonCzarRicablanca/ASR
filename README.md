# ASR API for Render (Testing)

This service exposes:
- GET /health
- POST /analyze

## Important
This version supports two request modes:
1. multipart/form-data (recommended for Laravel + Hostinger)
   - fields:
     - audio: audio file
     - reference_text: expected text
2. application/json (legacy/local only)
   - body:
     - audio_path
     - reference_text

## Deploy to Render
1. Push this repository to GitHub.
2. In Render, create a new Web Service from this repo.
3. Choose Docker environment.
4. Free plan is fine for testing.
5. Deploy.

Render reads settings from render.yaml.

## Test endpoint
Health:
- GET https://YOUR-RENDER-URL/health

Analyze with multipart:
- POST https://YOUR-RENDER-URL/analyze
- form-data:
  - audio: <file>
  - reference_text: The quick brown fox jumps over the lazy dog

## Local run
Install ffmpeg first, then:

pip install -r requirements.txt
python asr_api.py

## Laravel integration idea
Use Laravel HTTP client multipart upload to /analyze.
Do not send local filesystem audio_path from shared hosting to Render.

## Model notes
If whisper_finetuned folder exists, app loads that local model.
If not present, app loads HF_MODEL_ID (default openai/whisper-tiny.en).
