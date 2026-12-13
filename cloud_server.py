#!/usr/bin/env python3
"""
TT精灵 云端音轨识别服务（Docker / Render 部署版）

接口与本地组件保持一致：
  GET  /health                - 健康检查
  GET  /transcript/{videoId}  - 读取缓存的识别结果
  POST /transcribe-upload     - 上传音视频并识别

环境变量：
  PORT            监听端口（Render 会自动注入，默认 8765）
  HOST            监听地址（默认 0.0.0.0）
  WHISPER_MODEL   模型名称（默认 base）
  CACHE_DIR       缓存目录（默认 /tmp/ttsprite-asr）
"""

import json
import os
import sqlite3
import tempfile
import threading
import time
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import urlparse

PORT = int(os.environ.get("PORT", "8765"))
HOST = os.environ.get("HOST", "0.0.0.0")
MODEL_NAME = os.environ.get("WHISPER_MODEL", "base")
CACHE_DIR = os.environ.get("CACHE_DIR", os.path.join(tempfile.gettempdir(), "ttsprite-asr"))
CACHE_DB = os.path.join(CACHE_DIR, "transcripts.db")
MAX_UPLOAD_BYTES = 150 * 1024 * 1024

# Groq 免费额度识别（速度秒级），配置 GROQ_API_KEY 后优先走这里。
GROQ_API_KEY = (os.environ.get("GROQ_API_KEY") or "").strip()
GROQ_MODEL = os.environ.get("GROQ_MODEL", "whisper-large-v3-turbo")
GROQ_ENDPOINT = "https://api.groq.com/openai/v1/audio/transcriptions"
GROQ_MAX_BYTES = 24 * 1024 * 1024
# Groq 返回的是语言全名，统一转成插件使用的二位语言码。
LANGUAGE_ALIASES = {
    "english": "en",
    "spanish": "es",
    "portuguese": "pt",
    "french": "fr",
    "german": "de",
    "italian": "it",
    "indonesian": "id",
    "thai": "th",
    "vietnamese": "vi",
    "japanese": "ja",
    "korean": "ko",
    "chinese": "zh",
    "russian": "ru",
    "arabic": "ar",
    "hindi": "hi",
    "turkish": "tr",
    "malay": "ms",
    "tagalog": "tl",
}

_model = None
_model_lock = threading.Lock()
_db_conn = None
_db_lock = threading.Lock()


def get_model():
    global _model
    if _model is not None:
        return _model
    with _model_lock:
        if _model is None:
            from faster_whisper import WhisperModel

            print(f"正在加载 faster-whisper 模型: {MODEL_NAME} ...", flush=True)
            _model = WhisperModel(
                MODEL_NAME,
                device="cpu",
                compute_type="int8",
                download_root=os.environ.get("HF_HOME") or None,
            )
            print("模型加载完成", flush=True)
    return _model


def init_db():
    global _db_conn
    os.makedirs(CACHE_DIR, exist_ok=True)
    _db_conn = sqlite3.connect(CACHE_DB, check_same_thread=False)
    _db_conn.execute(
        """
        CREATE TABLE IF NOT EXISTS transcripts (
            video_id TEXT PRIMARY KEY,
            cues TEXT NOT NULL,
            language TEXT,
            model TEXT,
            created_at INTEGER DEFAULT (strftime('%s','now'))
        )
        """
    )
    _db_conn.commit()


def get_cached_transcript(video_id):
    if _db_conn is None or not video_id:
        return None
    with _db_lock:
        row = _db_conn.execute(
            "SELECT cues, language, model FROM transcripts WHERE video_id = ?",
            (video_id,),
        ).fetchone()
    if row is None:
        return None
    return {"ok": True, "cues": json.loads(row[0]), "language": row[1], "model": row[2], "cached": True}


def save_transcript(video_id, cues, language, model):
    if _db_conn is None or not video_id:
        return
    with _db_lock:
        _db_conn.execute(
            "INSERT OR REPLACE INTO transcripts (video_id, cues, language, model) VALUES (?, ?, ?, ?)",
            (video_id, json.dumps(cues, ensure_ascii=False), language, model),
        )
        _db_conn.commit()


def transcribe_with_groq(audio_data, video_id):
    """调用 Groq 的 whisper-large-v3-turbo，通常几秒内返回。"""
    import requests

    response = requests.post(
        GROQ_ENDPOINT,
        headers={"Authorization": f"Bearer {GROQ_API_KEY}"},
        files={"file": (f"{video_id or 'upload'}.mp4", audio_data, "application/octet-stream")},
        data={"model": GROQ_MODEL, "response_format": "verbose_json"},
        timeout=180,
    )
    if response.status_code != 200:
        raise RuntimeError(f"Groq 识别失败 (HTTP {response.status_code}): {response.text[:200]}")

    payload = response.json()
    cues = []
    for segment in payload.get("segments") or []:
        text = (segment.get("text") or "").strip()
        if not text:
            continue
        cues.append(
            {
                "start": round(float(segment.get("start") or 0), 2),
                "end": round(float(segment.get("end") or 0), 2),
                "text": text,
            }
        )
    if not cues and (payload.get("text") or "").strip():
        cues.append({"start": 0.0, "end": 0.0, "text": payload["text"].strip()})

    raw_language = str(payload.get("language") or "").strip()
    language = LANGUAGE_ALIASES.get(raw_language.lower(), raw_language) or "auto"

    return {
        "ok": True,
        "cues": cues,
        "language": language,
        "model": GROQ_MODEL,
        "videoId": video_id,
    }


def transcribe_audio(audio_data, video_id):
    if GROQ_API_KEY and len(audio_data) <= GROQ_MAX_BYTES:
        try:
            print(f"Groq 识别开始: videoId={video_id}, 大小={len(audio_data)} bytes", flush=True)
            result = transcribe_with_groq(audio_data, video_id)
            save_transcript(video_id, result["cues"], result["language"], result["model"])
            print(f"Groq 识别完成: {len(result['cues'])} 段", flush=True)
            return result
        except Exception as error:  # noqa: BLE001
            print(f"Groq 识别失败，改用本地模型: {error}", flush=True)

    model = get_model()

    suffix = ".bin"
    audio_path = os.path.join(CACHE_DIR, f"{video_id or 'upload'}{suffix}")
    with open(audio_path, "wb") as handle:
        handle.write(audio_data)

    print(f"开始识别: videoId={video_id}, 大小={len(audio_data)} bytes", flush=True)
    segments, info = model.transcribe(audio_path, beam_size=1, vad_filter=False)

    cues = []
    for segment in segments:
        text = (segment.text or "").strip()
        if not text:
            continue
        cues.append({"start": round(segment.start, 2), "end": round(segment.end, 2), "text": text})

    language = getattr(info, "language", None) or "auto"

    try:
        os.remove(audio_path)
    except OSError:
        pass

    save_transcript(video_id, cues, language, MODEL_NAME)
    print(f"识别完成: {len(cues)} 段, 语言={language}", flush=True)
    return {"ok": True, "cues": cues, "language": language, "model": MODEL_NAME, "videoId": video_id}


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def _send_json(self, code, data):
        body = json.dumps(data, ensure_ascii=False).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
        self.send_header("Access-Control-Allow-Headers", "Content-Type, X-Page-Url, X-Video-Id")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_OPTIONS(self):
        self.send_response(204)
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
        self.send_header("Access-Control-Allow-Headers", "Content-Type, X-Page-Url, X-Video-Id")
        self.send_header("Content-Length", "0")
        self.end_headers()

    def do_GET(self):
        parsed = urlparse(self.path)
        path = parsed.path.rstrip("/") or "/"

        if path in ("/", "/health"):
            self._send_json(
                200,
                {
                    "ok": True,
                    "model": MODEL_NAME,
                    "groq": bool(GROQ_API_KEY),
                    "service": "tt-sprite-asr",
                },
            )
            return

        if path.startswith("/transcript/"):
            video_id = path[len("/transcript/"):]
            cached = get_cached_transcript(video_id)
            if cached:
                self._send_json(200, cached)
            else:
                self._send_json(404, {"ok": False, "error": "未找到缓存"})
            return

        self._send_json(404, {"ok": False, "error": "未知路径"})

    def do_POST(self):
        parsed = urlparse(self.path)
        if parsed.path.rstrip("/") != "/transcribe-upload":
            self._send_json(404, {"ok": False, "error": "未知路径"})
            return

        content_length = int(self.headers.get("Content-Length", 0) or 0)
        if content_length <= 0:
            self._send_json(400, {"ok": False, "error": "请求体为空"})
            return
        if content_length > MAX_UPLOAD_BYTES:
            self._send_json(413, {"ok": False, "error": "文件超过 150MB"})
            return

        video_id = (self.headers.get("X-Video-Id") or "").strip() or "unknown"
        cached = get_cached_transcript(video_id)
        if cached:
            # 仍需把请求体读完，保持连接可复用。
            self.rfile.read(content_length)
            self._send_json(200, cached)
            return

        audio_data = self.rfile.read(content_length)
        try:
            result = transcribe_audio(audio_data, video_id)
            self._send_json(200, result)
        except Exception as error:  # noqa: BLE001
            print(f"识别失败: {error}", flush=True)
            self._send_json(500, {"ok": False, "error": str(error)})

    def log_message(self, fmt, *args):
        return


def start_self_ping():
    """定时请求自身的公开地址，避免 Render 免费实例休眠导致插件首次请求失败。"""
    base = (os.environ.get("RENDER_EXTERNAL_URL") or "").rstrip("/")
    if not base:
        return

    def loop():
        while True:
            time.sleep(600)
            try:
                urllib.request.urlopen(f"{base}/health", timeout=20).read()
            except Exception:  # noqa: BLE001
                pass

    threading.Thread(target=loop, daemon=True).start()


def start_model_warmup():
    """启动后立即在后台加载模型，减少首次识别的等待时间。"""
    if GROQ_API_KEY:
        # 已配置 Groq 时优先走云端识别，本地模型只在失败时按需加载，节省内存。
        return
    if os.environ.get("WARM_MODEL_ON_START", "1") != "1":
        return
    threading.Thread(target=get_model, daemon=True).start()


def main():
    init_db()
    print(f"TT精灵云端音轨识别服务启动: {HOST}:{PORT}, 模型={MODEL_NAME}", flush=True)
    start_self_ping()
    start_model_warmup()
    # /health 立即响应，模型在后台加载完成后即可识别。
    server = ThreadingHTTPServer((HOST, PORT), Handler)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        server.shutdown()


if __name__ == "__main__":
    main()
