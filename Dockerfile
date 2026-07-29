FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    DF_HOST=0.0.0.0 \
    DF_PORT=8000 \
    DF_DATA_DIR=/data

WORKDIR /workspace

COPY requirements.txt .
RUN python -m pip install --no-cache-dir -r requirements.txt

COPY app ./app
COPY web ./web

RUN addgroup --system forge \
    && adduser --system --ingroup forge forge \
    && mkdir -p /data \
    && chown -R forge:forge /workspace /data

USER forge
EXPOSE 8000
VOLUME ["/data"]

HEALTHCHECK --interval=20s --timeout=3s --start-period=10s --retries=3 \
    CMD ["python", "-c", "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/api/health', timeout=2)"]

CMD ["python", "-m", "uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
