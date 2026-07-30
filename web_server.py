"""
Web 服务器 — 浏览器实时语音转写 + LLM 摘要
===========================================
Paraformer-zh + N-gram 语言模型 + VAD + 标点恢复
完整 pipeline，精度优先。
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

from config import ASR_DEVICE, LLM_SERVER_URL, SAMPLE_RATE

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
)
logger = logging.getLogger("web-server")

STATIC_DIR = Path(__file__).parent / "static"

# ── 全局 ASR 模型 ──
_asr_model = None
_punc_model = None

def get_asr_model():
    global _asr_model
    if _asr_model is None:
        from funasr import AutoModel
        logger.info("⏳ 加载 Paraformer-zh + N-gram LM + VAD...")
        t0 = time.time()
        _asr_model = AutoModel(
            model="paraformer-zh",
            vad_model="fsmn-vad",
            rescore_model="damo/speech_ngram_lm_zh-cn-ai-wesp-fst",
            device=ASR_DEVICE,
            disable_update=True,
        )
        logger.info(f"✅ ASR 模型加载完成 ({time.time()-t0:.1f}s)")
    return _asr_model


def get_punc_model():
    """ct-punc 标点恢复模型，只在停止时对全文做一次修正。"""
    global _punc_model
    if _punc_model is None:
        from funasr import AutoModel
        logger.info("⏳ 加载 ct-punc 标点模型...")
        t0 = time.time()
        _punc_model = AutoModel(
            model="ct-punc",
            device=ASR_DEVICE,
            disable_update=True,
        )
        logger.info(f"✅ 标点模型加载完成 ({time.time()-t0:.1f}s)")
    return _punc_model


def punctuate(text: str) -> str:
    """对全文添加标点。"""
    if not text.strip():
        return text
    punc = get_punc_model()
    try:
        r = punc.generate(input=text)
        return r[0].get("text", text)
    except Exception as e:
        logger.warning(f"标点恢复失败: {e}")
        return text


class AudioBuffer:
    """累积音频，攒够时长后送模型转写。"""

    def __init__(self, chunk_seconds: float = 3.0):
        self.target_samples = int(SAMPLE_RATE * chunk_seconds)
        self.buffer = np.array([], dtype=np.float32)

    def feed(self, pcm_bytes: bytes) -> list[np.ndarray]:
        chunk = np.frombuffer(pcm_bytes, dtype=np.int16).astype(np.float32) / 32768.0
        self.buffer = np.concatenate([self.buffer, chunk])
        if len(self.buffer) >= self.target_samples:
            send = self.buffer[:self.target_samples]
            self.buffer = self.buffer[self.target_samples:]
            return [send]
        return []

    def flush(self) -> np.ndarray | None:
        if len(self.buffer) == 0:
            return None
        data = self.buffer.copy()
        self.buffer = np.array([], dtype=np.float32)
        return data


# ── FastAPI 应用 ──

app = FastAPI(title="实时语音转写 + LLM 摘要")


@app.on_event("startup")
async def startup():
    loop = asyncio.get_event_loop()
    await loop.run_in_executor(None, get_asr_model)
    await loop.run_in_executor(None, get_punc_model)
    logger.info("✅ 所有模型就绪")


@app.websocket("/ws/audio")
async def websocket_audio(websocket: WebSocket):
    await websocket.accept()
    logger.info(f"🖥️ 浏览器已连接: {websocket.client}")

    model = get_asr_model()
    buf = AudioBuffer()
    llm_ws = None
    _full_raw = ""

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
            raw = await websocket.receive()
            pcm_data = None
            is_stop = False

            if isinstance(raw, str):
                try:
                    msg = json.loads(raw)
                    if msg.get("action") in ("stop", "end"):
                        is_stop = True
                    elif msg.get("action") == "audio":
                        b64 = msg.get("data", "")
                        if b64:
                            pcm_data = base64.b64decode(b64)
                except json.JSONDecodeError:
                    pass
            elif isinstance(raw, bytes):
                pcm_data = raw
            elif isinstance(raw, dict):
                if "bytes" in raw:
                    pcm_data = raw["bytes"]
                elif "text" in raw:
                    try:
                        msg = json.loads(raw["text"])
                        if msg.get("action") in ("stop", "end"):
                            is_stop = True
                        elif msg.get("action") == "audio":
                            b64 = msg.get("data", "")
                            if b64:
                                pcm_data = base64.b64decode(b64)
                    except json.JSONDecodeError:
                        pass

            if is_stop:
                logger.info("⏹️ 停止录音")
                # 处理剩余音频
                remaining = buf.flush()
                blocks = [remaining] if remaining is not None else []
                for block in blocks:
                    loop = asyncio.get_running_loop()
                    result = await loop.run_in_executor(
                        None, lambda: model.generate(input=block)
                    )
                    text = result[0].get("text", "").strip()
                    if text:
                        _full_raw += text

                # 对全文做一次标点修正（ct-punc 看到完整上下文，不会错误断句）
                if _full_raw:
                    punctuated = punctuate(_full_raw)
                    if punctuated and punctuated != _full_raw:
                        await websocket.send_json({
                            "type": "transcription_full",
                            "text": punctuated,
                        })
                    else:
                        await websocket.send_json({
                            "type": "transcription_full",
                            "text": _full_raw,
                        })
                break

            if pcm_data and len(pcm_data) > 0:
                blocks = buf.feed(pcm_data)
                for block in blocks:
                    loop = asyncio.get_running_loop()
                    result = await loop.run_in_executor(
                        None, lambda: model.generate(input=block)
                    )
                    text = result[0].get("text", "").strip()
                    if text:
                        _full_raw += text
                        # 实时推送原文（无标点），停止后用 transcription_full 替换
                        await websocket.send_json({
                            "type": "transcription",
                            "text": text,
                        })

    except WebSocketDisconnect:
        logger.info("🖥️ 浏览器已断开")
    except Exception as e:
        logger.error(f"WebSocket 错误: {e}", exc_info=True)
    finally:
        if _full_raw and llm_ws:
            logger.info(f"📤 发送全文给 LLM ({len(_full_raw)} 字符)")
            try:
                await llm_ws.send(json.dumps({"text": _full_raw, "is_final": True}))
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


# ── 页面路由 ──

@app.get("/")
async def index():
    return FileResponse(STATIC_DIR / "index.html")

app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


def main():
    logger.info("🌐 Web 服务器: http://localhost:8001")
    logger.info("   模型: Paraformer-zh + N-gram LM + VAD + Punc")
    uvicorn.run(app, host="0.0.0.0", port=8001, log_level="info",
                timeout_keep_alive=120)


if __name__ == "__main__":
    main()
