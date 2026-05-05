import os
import tempfile
import subprocess
import json
from flask import Flask, request, jsonify
from transformers import pipeline
import soundfile as sf
from jiwer import wer
import torch

app = Flask(__name__)

# Model selection via env var
MODEL_NAME = os.environ.get("WHISPER_MODEL", "openai/whisper-small")

# Device selection: use GPU if available
DEVICE = 0 if torch.cuda.is_available() else -1

# Lazy load pipeline
asr_pipeline = None

def get_pipeline():
    global asr_pipeline
    if asr_pipeline is None:
        asr_pipeline = pipeline(
            "automatic-speech-recognition",
            model=MODEL_NAME,
            device=DEVICE
        )
    return asr_pipeline


def normalize_to_wav(input_path, output_path):
    # Convert to 16kHz mono wav using ffmpeg
    cmd = [
        "ffmpeg", "-y",
        "-i", input_path,
        "-ar", "16000",
        "-ac", "1",
        output_path
    ]
    subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)


def score_reading(wav_path, reference_text):
    pipe = get_pipeline()
    # run ASR
    res = pipe(wav_path)
    hypothesis = res.get("text", "").strip()
    # compute WER (jiwer expects strings)
    score = wer(reference_text or "", hypothesis or "")
    return {"hypothesis": hypothesis, "wer": score}


@app.route("/health", methods=["GET"]) 
def health():
    return jsonify({"status": "ok", "model": MODEL_NAME})


@app.route("/analyze", methods=["POST"])
def analyze():
    # Accept either multipart file upload or JSON with local path (legacy)
    reference_text = request.form.get("reference_text") or request.args.get("reference_text")
    # uploaded file preferred
    if "audio_file" in request.files:
        f = request.files["audio_file"]
        suffix = os.path.splitext(f.filename)[1] or ".wav"
        with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as tmp_in:
            f.save(tmp_in.name)
            tmp_in_path = tmp_in.name
        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp_out:
            tmp_out_path = tmp_out.name
        try:
            normalize_to_wav(tmp_in_path, tmp_out_path)
            result = score_reading(tmp_out_path, reference_text)
            return jsonify({"ok": True, "result": result})
        except subprocess.CalledProcessError as e:
            return jsonify({"ok": False, "error": "ffmpeg failed"}), 500
        finally:
            try:
                os.remove(tmp_in_path)
            except Exception:
                pass
            try:
                os.remove(tmp_out_path)
            except Exception:
                pass

    # Fallback: expect JSON with audio_path on server filesystem (legacy)
    if request.is_json:
        payload = request.get_json()
        audio_path = payload.get("audio_path")
        reference_text = payload.get("reference_text")
        if not audio_path or not os.path.exists(audio_path):
            return jsonify({"ok": False, "error": "audio_path missing or not found"}), 400
        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp_out:
            tmp_out_path = tmp_out.name
        try:
            normalize_to_wav(audio_path, tmp_out_path)
            result = score_reading(tmp_out_path, reference_text)
            return jsonify({"ok": True, "result": result})
        except subprocess.CalledProcessError:
            return jsonify({"ok": False, "error": "ffmpeg failed"}), 500
        finally:
            try:
                os.remove(tmp_out_path)
            except Exception:
                pass

    return jsonify({"ok": False, "error": "No audio provided"}), 400


if __name__ == "__main__":
    port = int(os.environ.get("PORT", 7860))
    # Allow model to be loaded eagerly to surface errors on startup
    try:
        get_pipeline()
    except Exception as e:
        print("Model load failed:", e)
    app.run(host="0.0.0.0", port=port)
