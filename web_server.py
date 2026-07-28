"""
Web 服务器 — 浏览器实时语音转写 + LLM 摘要
===========================================
提供：
  1. 静态页面（浏览器前端）
  2. WebSocket 端点 /ws/audio — 接收浏览器音频 → ASR → LLM → 推回前端
"""

import asyncio
import base64
import json
import logging
import time
from pathlib import Path

import numpy as np
import uvicorn
import websockets
from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse

from asr_client import FunASRClient
from config import (
    ASR_CHUNK_SECONDS,
    ASR_SERVER_HOST,
    ASR_SERVER_PORT,
    LLM_SERVER_URL,
    SAMPLE_RATE,
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
)
logger = logging.getLogger("web-server")

STATIC_DIR = Path(__file__).parent / "static"

# ── 全局 ASR 客户端 ──
asr_client: FunASRClient | None = None


class AudioBuffer:
    """累积 PCM16 数据，到达阈值后取出送 ASR。"""

    def __init__(self, chunk_seconds: float = ASR_CHUNK_SECONDS):
        self.target_samples = int(SAMPLE_RATE * chunk_seconds)
        self.buffer = np.array([], dtype=np.float32)
        self.total_samples = 0

    def feed_pcm16(self, pcm16_bytes: bytes) -> list[np.ndarray]:
        """送入 PCM16 字节 → 返回满 chunk 的 numpy float32 数组列表。"""
        raw = np.frombuffer(pcm16_bytes, dtype=np.int16).astype(np.float32) / 32768.0
        self.buffer = np.concatenate([self.buffer, raw])
        self.total_samples += len(raw)

        ready = []
        while len(self.buffer) >= self.target_samples:
            ready.append(self.buffer[:self.target_samples])
            self.buffer = self.buffer[self.target_samples:]
        return ready

    def flush(self) -> np.ndarray | None:
        """返回剩余的所有音频（不足一个 chunk）。"""
        if len(self.buffer) == 0:
            return None
        data = self.buffer.copy()
        self.buffer = np.array([], dtype=np.float32)
        return data


# ── FastAPI 应用 ──

app = FastAPI(title="实时语音转写 + LLM 摘要")


@app.on_event("startup")
async def startup():
    global asr_client
    asr_client = FunASRClient()
    ok = await asyncio.get_event_loop().run_in_executor(None, asr_client.check_health)
    if ok:
        logger.info("✅ ASR 服务就绪")
    else:
        logger.warning(
            f"⚠️ ASR 服务未就绪 ({ASR_SERVER_HOST}:{ASR_SERVER_PORT})\n"
            "  请确保已启动: funasr-server --device cpu --model sensevoice"
        )


@app.websocket("/ws/audio")
async def websocket_audio(websocket: WebSocket):
    await websocket.accept()
    logger.info(f"🖥️ 浏览器已连接: {websocket.client}")

    buf = AudioBuffer()
    llm_ws = None
    transcript_history = []
    asr_healthy = asr_client and asr_client.check_health()

    if not asr_healthy:
        await websocket.send_json({
            "type": "error",
            "content": "ASR 服务未就绪，请先启动 funasr-server"
        })

    # 连接 LLM 服务
    try:
        llm_ws = await asyncio.wait_for(
            websockets.connect(LLM_SERVER_URL, ping_interval=None), timeout=5
        )
        logger.info("✅ 已连接 LLM 摘要服务")
    except Exception:
        logger.warning("⚠️ LLM 摘要服务未连接，仅显示转写")

    await websocket.send_json({"type": "status", "content": "已连接"})

    try:
        while True:
            # 接收消息（兼容文本和二进制）
            raw = await websocket.receive()

            # ── 文本消息：JSON 控制命令 或 base64 音频 ──
            if isinstance(raw, str):
                try:
                    msg = json.loads(raw)
                    action = msg.get("action", "")
                    if action == "stop":
                        logger.info("⏹️ 停止录音")
                        break
                    elif action == "audio":
                        # base64 编码的 PCM16 音频
                        b64 = msg.get("data", "")
                        if b64:
                            pcm_bytes = base64.b64decode(b64)
                            await _process_audio(pcm_bytes, buf, asr_healthy,
                                                 websocket, transcript_history)
                    continue
                except json.JSONDecodeError:
                    pass
                continue

            # ── 二进制消息：裸 PCM16 字节 ──
            if isinstance(raw, bytes):
                await _process_audio(raw, buf, asr_healthy,
                                     websocket, transcript_history)
                continue

            # ── 字典消息（Starlette 低层 API） ──
            if isinstance(raw, dict):
                if "bytes" in raw:
                    await _process_audio(raw["bytes"], buf, asr_healthy,
                                         websocket, transcript_history)
                elif "text" in raw:
                    try:
                        msg = json.loads(raw["text"])
                        if msg.get("action") == "stop":
                            break
                        elif msg.get("action") == "audio":
                            b64 = msg.get("data", "")
                            if b64:
                                pcm_bytes = base64.b64decode(b64)
                                await _process_audio(pcm_bytes, buf, asr_healthy,
                                                     websocket, transcript_history)
                    except json.JSONDecodeError:
                        pass
                continue

    except WebSocketDisconnect:
        logger.info("🖥️ 浏览器已断开")
    except Exception as e:
        logger.error(f"WebSocket 错误: {e}", exc_info=True)
    finally:
        # ── 停止后：全文发给 LLM 做摘要 ──
        if transcript_history and llm_ws:
            full_text = "".join(transcript_history)
            logger.info(f"📤 发送全文给 LLM ({len(full_text)} 字符)")
            try:
                await llm_ws.send(json.dumps({"text": full_text, "is_final": True}))
                while True:
                    try:
                        resp = await asyncio.wait_for(llm_ws.recv(), timeout=30)
                        data = json.loads(resp)
                        if data.get("type") == "llm_summary":
                            await websocket.send_json({
                                "type": "summary",
                                "content": data.get("content", ""),
                            })
                            break
                    except asyncio.TimeoutError:
                        break
            except Exception as e:
                logger.error(f"LLM 摘要失败: {e}")

        await websocket.send_json({"type": "summary_done"})

        if llm_ws:
            await llm_ws.close()
        if transcript_history:
            logger.info(f"本段共转写 {len(transcript_history)} 段")


async def _process_audio(pcm_bytes: bytes, buf: AudioBuffer, asr_healthy: bool,
                         ws: WebSocket, history: list):
    """处理一段 PCM16 音频：累积 → 到达阈值 → 调 ASR → 推结果。"""
    if not asr_healthy or not pcm_bytes:
        return

    chunks = buf.feed_pcm16(pcm_bytes)
    for audio_chunk in chunks:
        loop = asyncio.get_running_loop()
        result = await loop.run_in_executor(
            None, asr_client.transcribe, audio_chunk, SAMPLE_RATE
        )
        text = result.get("text", "").strip()
        if not text:
            continue

        history.append(text)
        await ws.send_json({"type": "transcription", "text": text})


# ── 页面路由 ──

@app.get("/")
async def index():
    return FileResponse(STATIC_DIR / "index.html")


app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


# ── 入口 ──

def main():
    logger.info("🌐 Web 服务器: http://localhost:8001")
    logger.info("   打开浏览器即可使用")
    uvicorn.run(app, host="0.0.0.0", port=8001, log_level="info")


if __name__ == "__main__":
    main()
