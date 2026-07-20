# GPU-capable base so app/train.py and app/export_gguf.py can actually run;
# the API endpoints themselves (app/main.py) don't need a GPU, but sharing
# one image keeps the MVP simple — see README "Scaling up" to split these.
FROM pytorch/pytorch:2.3.1-cuda12.1-cudnn8-runtime

WORKDIR /srv

RUN apt-get update && apt-get install -y --no-install-recommends \
    git cmake build-essential libcurl4-openssl-dev \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt requirements-api.txt ./
RUN pip install --no-cache-dir -r requirements.txt

COPY app ./app
COPY web ./web

RUN useradd --create-home --uid 10001 forge \
    && mkdir -p /srv/runs /home/forge/.cache/huggingface \
    && chown -R forge:forge /srv /home/forge

USER forge

EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=20s --retries=3 \
  CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/api/system', timeout=3)" || exit 1
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
