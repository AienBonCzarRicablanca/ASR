FROM python:3.10-slim

# Install system deps (ffmpeg + soundfile libs)
RUN apt-get update && \
    apt-get install -y --no-install-recommends ffmpeg libsndfile1 && \
    rm -rf /var/lib/apt/lists/*

WORKDIR /app

# Copy sources
COPY . /app

# Install python deps
RUN pip install --no-cache-dir -r requirements.txt

# Expose port used by HF Spaces (use $PORT at runtime)
ENV PORT=7860
EXPOSE 7860

# Run the Flask app
CMD ["sh", "-c", "python asr_api.py"]
