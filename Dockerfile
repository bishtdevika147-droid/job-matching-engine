FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

WORKDIR /app

# Install dependencies first so the layer caches when only source changes.
COPY pyproject.toml ./
COPY src ./src
RUN pip install --no-cache-dir .

COPY . .

# Build the index at image build time so the container starts ready to serve.
RUN python -m jobmatch.data_gen --n 2000 \
 && python -m jobmatch index

RUN useradd --create-home --uid 10001 appuser \
 && chown -R appuser:appuser /app
USER appuser

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=10s --retries=3 \
    CMD python -c "import urllib.request,sys; sys.exit(0 if urllib.request.urlopen('http://127.0.0.1:8000/health',timeout=3).status==200 else 1)"

CMD ["uvicorn", "jobmatch.api:app", "--host", "0.0.0.0", "--port", "8000"]
