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

# 构建阶段就把模型下载进镜像，避免每次冷启动重新下载。
RUN python -c "from faster_whisper import WhisperModel; WhisperModel('base', device='cpu', compute_type='int8', download_root='/models')"

EXPOSE 8765
CMD ["python", "cloud_server.py"]
