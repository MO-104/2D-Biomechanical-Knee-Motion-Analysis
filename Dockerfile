# Production Dockerfile for 2D Biomechanical Knee Motion Analysis System
# Compatible with Hugging Face Spaces (Docker SDK, port 7860), Render, Railway, and local Docker.
FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    OMP_NUM_THREADS=2 \
    OPENBLAS_NUM_THREADS=2 \
    MKL_NUM_THREADS=2 \
    VECLIB_MAXIMUM_THREADS=2 \
    NUMEXPR_NUM_THREADS=2 \
    MPLCONFIGDIR=/tmp/matplotlib \
    KNEE_STORAGE_DIR=/tmp/knee_analysis_storage \
    HOST=0.0.0.0 \
    PORT=7860 \
    MAX_UPLOAD_MB=150

# System shared libraries required for OpenCV (cv2) and native FFmpeg H.264 video transcoding
RUN apt-get update && apt-get install -y --no-install-recommends \
    ffmpeg \
    libgl1 \
    libglib2.0-0 \
    libsm6 \
    libxext6 \
    libxrender1 \
    && rm -rf /var/lib/apt/lists/*

# Create non-root user (UID 1000 matches Hugging Face Spaces runtime security policy)
RUN useradd -m -u 1000 appuser && \
    mkdir -p /app /tmp/knee_analysis_storage /tmp/matplotlib && \
    chown -R appuser:appuser /app /tmp/knee_analysis_storage /tmp/matplotlib

WORKDIR /app

COPY --chown=appuser:appuser requirements.txt ./
RUN pip install --no-cache-dir -r requirements.txt

COPY --chown=appuser:appuser . .

USER appuser

EXPOSE 7860

CMD ["sh", "-c", "uvicorn app:app --host ${HOST:-0.0.0.0} --port ${PORT:-7860}"]
