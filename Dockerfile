FROM python:3.11-slim

ENV PYTHONUNBUFFERED=1 \
    WHISPER_MODEL=base \
    HF_HOME=/models \
    CACHE_DIR=/tmp/ttsprite-asr

WORKDIR /app

RUN apt-get update \
    && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/*

COPY requirements-cloud.txt .
RUN pip install --no-cache-dir -r requirements-cloud.txt

COPY cloud_server.py .

EXPOSE 8765
CMD ["python", "cloud_server.py"]
