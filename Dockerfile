# ─── PolyQuant Docker Image ─────────────────────────────────────────────────
# Multi-stage build: deps → app
# Python 3.11-slim base for small image size

FROM python:3.11-slim AS base

WORKDIR /app

# System dependencies
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    curl \
    git \
    libpq-dev \
    gcc \
    g++ \
    libgomp1 \
    && rm -rf /var/lib/apt/lists/*

# Python dependencies (cached separately from code)
COPY pyproject.toml ./
RUN pip install --upgrade pip && \
    pip install --no-cache-dir -e "." 2>&1 | tail -20

# ── Application code ─────────────────────────────────────────────────────────
COPY . .

# Create required directories
RUN mkdir -p data logs config notebooks/figures

# Default environment
ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    LOG_LEVEL=INFO

# Expose ports
EXPOSE 8501 8888

# Default command (overridden in docker-compose)
CMD ["python", "scripts/run_pipeline.py"]
