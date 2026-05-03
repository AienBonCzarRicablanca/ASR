import os
import tempfile
import subprocess
from collections import Counter

import soundfile as sf
import torch
from flask import Flask, request, jsonify
from jiwer import wer as compute_wer, process_words
from transformers import WhisperFeatureExtractor, WhisperTokenizer, pipeline


PORT = int(os.getenv("PORT", "5000"))
MAX_UPLOAD_MB = int(os.getenv("MAX_UPLOAD_MB", "30"))
MAX_CONTENT_LENGTH = MAX_UPLOAD_MB * 1024 * 1024

MODEL_DIR = os.path.join(os.path.dirname(__file__), "whisper_finetuned")
MODEL_ID = os.getenv("HF_MODEL_ID", "openai/whisper-tiny.en")
MODEL_SOURCE = MODEL_DIR if os.path.isdir(MODEL_DIR) else MODEL_ID
DEVICE = 0 if torch.cuda.is_available() else -1

print(f"Loading model from: {MODEL_SOURCE}")
feat_ex = WhisperFeatureExtractor.from_pretrained(MODEL_SOURCE)
tok = WhisperTokenizer.from_pretrained(MODEL_SOURCE)
asr = pipeline(
    "automatic-speech-recognition",
    model=MODEL_SOURCE,
    tokenizer=tok,
    feature_extractor=feat_ex,
    device=DEVICE,
    return_timestamps=True,
)
print("Model ready")

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = MAX_CONTENT_LENGTH


def build_recommendations(accuracy_score, wpm, fluency_score, errors, reference, transcription):
    recommendations = []

    error_counts = Counter(error.get("type") for error in errors)
    omissions = int(error_counts.get("omission", 0))
    substitutions = int(error_counts.get("substitution", 0))
    insertions = int(error_counts.get("insertion", 0))

    reference_words = [w for w in reference.split() if w]
    total_ref_words = max(len(reference_words), 1)

    weak_words = [
        e.get("expected", "")
        for e in errors
        if e.get("type") in ("substitution", "omission") and e.get("expected")
    ]
    top_weak_words = [w for w, _ in Counter(weak_words).most_common(4)]

    if accuracy_score >= 92 and 80 <= wpm <= 140:
        recommendations.append("Excellent reading today. Keep this same pace and clear pronunciation.")
    elif accuracy_score >= 80:
        recommendations.append("Good effort. You are close to mastery; focus on a few tricky words.")
    else:
        recommendations.append("Nice effort. Let's improve step by step by practicing the hardest parts first.")

    if wpm < 70:
        recommendations.append("Try to read a little faster by grouping words into short phrases, not one word at a time.")
    elif wpm > 155:
        recommendations.append("Your pace is very fast. Slow down a bit so each word is pronounced clearly.")
    else:
        recommendations.append("Your reading speed is in a healthy range. Keep a steady rhythm.")

    omission_ratio = omissions / total_ref_words
    if omissions >= 3 or omission_ratio >= 0.12:
        recommendations.append("Some words were skipped. Track each line with your finger and pause briefly at punctuation.")

    if substitutions >= 3:
        recommendations.append("Some words were misread. Practice syllable blending and repeat difficult words 3 times.")

    if insertions >= 3:
        recommendations.append("Extra words were added. Focus on reading exactly what is written on the page.")

    if top_weak_words:
        recommendations.append(f"Focus words for next practice: {', '.join(top_weak_words)}.")

    if fluency_score < 60:
        recommendations.append("Work on smoothness: read short sentences aloud, then repeat with better expression.")
    elif fluency_score >= 85:
        recommendations.append("Great fluency. Next target: improve expression by emphasizing punctuation and key words.")

    if not transcription.strip():
        recommendations = ["No clear speech was detected. Check microphone quality and record again in a quiet place."]

    deduped = []
    seen = set()
    for rec in recommendations:
        key = rec.lower().strip()
        if key and key not in seen:
            seen.add(key)
            deduped.append(rec)

    return deduped[:6]


def normalize_audio_to_wav(audio_path):
    fd, normalized_path = tempfile.mkstemp(suffix=".wav", prefix="asr_norm_")
    os.close(fd)

    command = [
        "ffmpeg",
        "-y",
        "-i",
        audio_path,
        "-ac",
        "1",
        "-ar",
        "16000",
        "-f",
        "wav",
        normalized_path,
    ]
    process = subprocess.run(command, capture_output=True, text=True)
    if process.returncode != 0:
        error_message = (process.stderr or "Failed to normalize audio with ffmpeg").strip()
        raise RuntimeError(error_message)

    return normalized_path


def score_reading(audio_path, reference_text):
    normalized_audio_path = normalize_audio_to_wav(audio_path)
    try:
        result = asr(normalized_audio_path)
        transcription = result.get("text", "").lower().strip()
        reference = reference_text.lower().strip()

        duration_seconds = None
        chunks = result.get("chunks") if isinstance(result, dict) else None
        if isinstance(chunks, list) and chunks:
            start_points = []
            end_points = []
            for chunk in chunks:
                timestamp = chunk.get("timestamp") if isinstance(chunk, dict) else None
                if isinstance(timestamp, (list, tuple)) and len(timestamp) == 2:
                    start, end = timestamp
                    if isinstance(start, (int, float)):
                        start_points.append(float(start))
                    if isinstance(end, (int, float)):
                        end_points.append(float(end))

            if end_points:
                start_time = min(start_points) if start_points else 0.0
                duration_seconds = max(max(end_points) - start_time, 0.0)

        if not duration_seconds:
            audio_array, sample_rate = sf.read(normalized_audio_path)
            if getattr(audio_array, "ndim", 1) > 1:
                audio_array = audio_array.mean(axis=1)
            duration_seconds = len(audio_array) / sample_rate

        wer_val = compute_wer(reference, transcription)
        accuracy_score = round(max(0.0, 1.0 - wer_val) * 100, 2)
        word_count = len(transcription.split())

        if not duration_seconds or duration_seconds <= 0:
            duration_seconds = max(word_count / 2.5, 1.0)
        minutes = max(duration_seconds / 60, 0.001)
        wpm = round(word_count / minutes)

        target_wpm = 100
        wpm_score = min(100, (wpm / target_wpm) * 100)
        fluency_score = round((accuracy_score * 0.7) + (wpm_score * 0.3), 2)

        measures = process_words(reference, transcription)
        errors = []
        ref_words = reference.split()
        hyp_words = transcription.split()

        for chunk in measures.alignments[0]:
            if chunk.type == "substitute":
                errors.append(
                    {
                        "type": "substitution",
                        "expected": ref_words[chunk.ref_start_idx] if chunk.ref_start_idx < len(ref_words) else "",
                        "said": hyp_words[chunk.hyp_start_idx] if chunk.hyp_start_idx < len(hyp_words) else "",
                    }
                )
            elif chunk.type == "delete":
                errors.append(
                    {
                        "type": "omission",
                        "expected": ref_words[chunk.ref_start_idx] if chunk.ref_start_idx < len(ref_words) else "",
                        "said": "",
                    }
                )
            elif chunk.type == "insert":
                errors.append(
                    {
                        "type": "insertion",
                        "expected": "",
                        "said": hyp_words[chunk.hyp_start_idx] if chunk.hyp_start_idx < len(hyp_words) else "",
                    }
                )

        if accuracy_score >= 95:
            grade = "A"
        elif accuracy_score >= 85:
            grade = "B"
        elif accuracy_score >= 75:
            grade = "C"
        elif accuracy_score >= 60:
            grade = "D"
        else:
            grade = "F"

        recommendations = build_recommendations(
            accuracy_score=accuracy_score,
            wpm=wpm,
            fluency_score=fluency_score,
            errors=errors,
            reference=reference,
            transcription=transcription,
        )

        return {
            "transcription": transcription,
            "accuracy_score": accuracy_score,
            "words_per_minute": wpm,
            "fluency_score": fluency_score,
            "grade": grade,
            "errors": errors[:20],
            "recommendations": recommendations,
            "duration_seconds": round(duration_seconds),
        }
    finally:
        if os.path.exists(normalized_audio_path):
            os.remove(normalized_audio_path)


def _save_uploaded_file(file_storage):
    original_name = file_storage.filename or "upload.wav"
    _, ext = os.path.splitext(original_name)
    suffix = ext if ext else ".wav"

    fd, path = tempfile.mkstemp(suffix=suffix, prefix="asr_upload_")
    os.close(fd)
    file_storage.save(path)
    return path


@app.route("/analyze", methods=["POST"])
def analyze():
    reference_text = ""
    audio_path = None
    cleanup_uploaded = False

    try:
        if request.content_type and request.content_type.startswith("multipart/form-data"):
            reference_text = (request.form.get("reference_text") or "").strip()
            audio_file = request.files.get("audio")
            if not reference_text or audio_file is None:
                return jsonify({"error": "multipart requires audio file and reference_text"}), 400
            audio_path = _save_uploaded_file(audio_file)
            cleanup_uploaded = True
        else:
            data = request.get_json(silent=True) or {}
            audio_path = data.get("audio_path")
            reference_text = (data.get("reference_text") or "").strip()
            if not audio_path or not reference_text:
                return jsonify({"error": "provide multipart(audio, reference_text) or json(audio_path, reference_text)"}), 400

        if not os.path.exists(audio_path):
            return jsonify({"error": f"Audio file not found: {audio_path}"}), 404

        result = score_reading(audio_path, reference_text)
        return jsonify({"ok": True, **result})
    except Exception as exc:
        return jsonify({"ok": False, "error": str(exc)}), 500
    finally:
        if cleanup_uploaded and audio_path and os.path.exists(audio_path):
            os.remove(audio_path)


@app.route("/health", methods=["GET"])
def health():
    return jsonify({"status": "ok", "model_source": MODEL_SOURCE})


if __name__ == "__main__":
    print(f"Starting ASR API on port {PORT}...")
    app.run(host="0.0.0.0", port=PORT, debug=False)
