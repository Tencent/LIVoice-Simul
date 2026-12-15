FROM python:3.11-slim-bookworm

RUN apt-get update \
    && apt-get install -y --no-install-recommends ca-certificates gcc libc6-dev libgomp1 libsndfile1 \
    && rm -rf /var/lib/apt/lists/*

ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 HF_HUB_OFFLINE=1
WORKDIR /app
COPY requirements.txt .
COPY deploy/requirements-live.txt deploy/requirements-live.txt
RUN python -m pip install --no-cache-dir torch==2.9.1 torchaudio==2.9.1 \
        --index-url https://download.pytorch.org/whl/cu128
RUN python -m pip install --no-cache-dir "torch==2.9.1+cu128" "torchaudio==2.9.1+cu128" \
        -r requirements.txt -r deploy/requirements-live.txt \
    && python -m pip check

COPY LICENSE THIRD_PARTY_LICENSES.md ./
COPY data/ data/
COPY inference/ inference/
COPY model/ model/
RUN test -f model/third_party/cosyvoice/flow/flow.py \
    && test -f model/third_party/cosyvoice/hifigan/generator.py \
    && test -f model/third_party/matcha/models/components/flow_matching.py
COPY scripts/checkpoint_sha256.txt scripts/checkpoint_sha256.txt
RUN useradd --create-home --uid 10001 livoice
USER livoice
EXPOSE 8000
CMD ["python", "-m", "inference.realtime_server", "--model-dir", "/models/livoice", "--host", "0.0.0.0"]
