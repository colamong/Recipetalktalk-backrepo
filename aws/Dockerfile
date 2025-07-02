# Build stage
FROM python:3.11-slim AS builder

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

WORKDIR /build

# Install system dependencies for building
RUN apt-get update && apt-get install -y \
    gcc \
    g++ \
    && rm -rf /var/lib/apt/lists/*

# Copy requirements
COPY requirements-optimized.txt ./requirements.txt

# Create wheels for all dependencies (including PyTorch CPU)
RUN pip install --upgrade pip && \
    pip wheel --wheel-dir=/wheels torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cpu && \
    pip wheel --wheel-dir=/wheels -r requirements.txt

# Production stage
FROM python:3.11-slim

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

WORKDIR /app

# Create non-root user
RUN adduser --disabled-password --gecos '' --uid 1000 appuser

# Copy wheels from builder
COPY --from=builder /wheels /tmp/wheels
COPY requirements-optimized.txt ./

# Install dependencies from pre-built wheels
RUN pip install --upgrade pip && \
    pip install --find-links /tmp/wheels torch torchvision torchaudio && \
    pip install --find-links /tmp/wheels -r requirements-optimized.txt && \
    rm -rf /tmp/wheels

# Copy application code
COPY --chown=appuser:appuser . .

# Switch to non-root user
USER appuser

# Expose port
EXPOSE 8000

# Health check
HEALTHCHECK --interval=30s --timeout=30s --start-period=5s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8000/')" || exit 1

# Run the application (uvicorn is now in system PATH)
CMD ["uvicorn", "main:app", "--host", "0.0.0.0", "--port", "8000"]
