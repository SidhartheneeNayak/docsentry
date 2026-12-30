FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1 \
    DOCSENTRY_CACHE_DIR=/app/.cache FASTEMBED_CACHE_PATH=/app/.cache/fastembed
WORKDIR /app

COPY pyproject.toml README.md ./
COPY docsentry ./docsentry
RUN pip install ".[local-embeddings,tracing]"

COPY data ./data
RUN useradd -m app && mkdir -p /app/storage /app/.cache && chown -R app /app
USER app

EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s CMD python -c "import urllib.request;urllib.request.urlopen('http://localhost:8000/healthz')"
CMD ["docsentry", "serve", "--port", "8000"]
