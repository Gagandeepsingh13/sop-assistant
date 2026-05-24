# ── Multi-platform Dockerfile ─────────────────────────────
# Supports: linux/amd64 (VM/servers) and linux/arm64 (Mac M series)
# Base: Python 3.11 slim — supported by all dependencies
FROM python:3.11-slim

# ── System dependencies ────────────────────────────────────
# build-essential: compiles Python packages that need C extensions
# curl: used for health checks
# git: needed by some Python packages
# sqlite3: needed by ChromaDB
RUN apt-get update && apt-get install -y \
    build-essential \
    curl \
    git \
    sqlite3 \
    && rm -rf /var/lib/apt/lists/*

# ── Working directory ──────────────────────────────────────
WORKDIR /app

# ── Install Python dependencies ────────────────────────────
# Copy requirements first so Docker caches this layer
# Only re-runs if requirements.txt changes
COPY requirements.txt .
RUN pip install --no-cache-dir --upgrade pip && \
    pip install --no-cache-dir -r requirements.txt

# ── Copy application files ─────────────────────────────────
COPY app.py .
COPY ingest.py .
RUN mkdir -p sop_docs chroma_db

# ── Create empty folders ───────────────────────────────────
# sop_docs: will be mounted via Kubernetes volume or Docker volume
# chroma_db: will be mounted via Kubernetes volume or Docker volume
# Do NOT bake SOPs into the image — mount them at runtime
RUN mkdir -p sop_docs chroma_db

# ── Environment variables ──────────────────────────────────
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    OLLAMA_HOST=http://ollama-service:11434

# ── Expose port ────────────────────────────────────────────
EXPOSE 8000

# ── Start the application ──────────────────────────────────
CMD ["python", "-m", "chainlit", "run", "app.py", "--host", "0.0.0.0", "--port", "8000"]
