FROM python:3.11-slim

ARG PIP_EXTRAS=worker,media,audio,indexing

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

RUN apt-get update \
    && apt-get install -y --no-install-recommends ffmpeg libglib2.0-0 libgomp1 \
    && rm -rf /var/lib/apt/lists/*

RUN useradd --create-home --shell /bin/bash appuser

WORKDIR /app

COPY pyproject.toml README.md ./
COPY src/ ./src/
COPY workers/ ./workers/

RUN pip install --upgrade pip \
    && if [ -n "$PIP_EXTRAS" ]; then \
        pip install --extra-index-url https://download.pytorch.org/whl/cpu ".[${PIP_EXTRAS}]"; \
    else \
        pip install .; \
    fi \
    && mkdir -p /app/data \
    && chown -R appuser:appuser /app

USER appuser

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=10s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health', timeout=3)" || exit 1

CMD ["uvicorn", "video_ai.api.app:app", "--host", "0.0.0.0", "--port", "8000"]
