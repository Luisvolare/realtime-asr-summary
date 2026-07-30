"""
Web 服务器 — 浏览器实时语音转写 + LLM 摘要
===========================================
直接加载 paraformer-zh-streaming 模型实现真正流式转写，
浏览器音频逐块送入模型，实时输出中间结果。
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

from config import (
    ASR_CHUNK_SECONDS,
    ASR_DEVICE,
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

# ── 全局：直接加载流式 ASR 模型（不依赖 funasr-server REST API） ──
_asr_model = None
_punc_model = None

def get_asr_model():
    global _asr_model
    if _asr_model is None:
        from funasr import AutoModel
        logger.info("⏳ 加载 paraformer-zh-streaming 模型...")
        t0 = time.time()
        _asr_model = AutoModel(
            model="paraformer-zh-streaming",
            device=ASR_DEVICE,
            disable_update=True,
        )
        logger.info(f"✅ ASR 模型加载完成 ({time.time()-t0:.1f}s)")
    return _asr_model


def get_punc_model():
    """加载 ct-punc 标点恢复模型（轻量，～290M）。"""
    global _punc_model
    if _punc_model is None:
        from funasr import AutoModel
        logger.info("⏳ 加载 ct-punc 标点恢复模型...")
        t0 = time.time()
        _punc_model = AutoModel(
            model="ct-punc",
            device=ASR_DEVICE,
            disable_update=True,
        )
        logger.info(f"✅ 标点模型加载完成 ({time.time()-t0:.1f}s)")
    return _punc_model


def add_punctuation(text: str) -> str:
    """对文本添加标点符号。"""
    if not text.strip():
        return text
    punc = get_punc_model()
    try:
        result = punc.generate(input=text)
        return result[0].get("text", text)
    except Exception as e:
        logger.warning(f"标点恢复失败: {e}")
        return text


# ── 流式会话：管理每个 WebSocket 连接的音频缓存 + 模型状态 ──

class StreamSession:
    """管理单个客户端的流式 ASR 状态。"""

    # 流式参数：每帧 960 样本（60ms@16kHz）
    CHUNK_SIZE = [0, 10, 5]       # [右上文脉, 块帧数, 步长帧数]
    FRAME_MS = 60                  # 每帧毫秒数
    STRIDE_FRAMES = 5              # 每次前进帧数
    STRIDE_SAMPLES = STRIDE_FRAMES * 960  # 每次处理 4800 样本（300ms）

    def __init__(self):
        self.model = get_asr_model()
        self.cache = {}             # 流式状态缓存
        self.buffer = np.array([], dtype=np.float32)
        self.all_text = []          # 历史最终文本
        self.total_samples = 0

    def feed_audio(self, pcm_bytes: bytes, is_final: bool = False) -> list[str]:
        """
        送入 PCM16 音频 → 按流式步长切分 → 逐块推理 → 返回新产生的文本列表。
        """
        chunk = (
            np.frombuffer(pcm_bytes, dtype=np.int16).astype(np.float32) / 32768.0
        )
        self.buffer = np.concatenate([self.buffer, chunk])
        self.total_samples += len(chunk)

        results = []

        # 按步长取数据送推理
        while len(self.buffer) >= self.STRIDE_SAMPLES:
            seg = self.buffer[:self.STRIDE_SAMPLES]
            self.buffer = self.buffer[self.STRIDE_SAMPLES:]

            res = self.model.generate(
                input=seg,
                cache=self.cache,
                is_final=False,
                chunk_size=self.CHUNK_SIZE,
                encoder_chunk_look_back=4,
                decoder_chunk_look_back=1,
            )
            text = res[0].get("text", "").strip()
            if text and (not results or text != results[-1]):
                results.append(text)

        # 如果是最后一块，处理剩余数据
        if is_final and len(self.buffer) > 0:
            res = self.model.generate(
                input=self.buffer,
                cache=self.cache,
                is_final=True,
                chunk_size=self.CHUNK_SIZE,
                encoder_chunk_look_back=4,
                decoder_chunk_look_back=1,
            )
            text = res[0].get("text", "").strip()
            if text:
                results.append(text)
            self.buffer = np.array([], dtype=np.float32)

        return results

    def reset(self):
        self.cache = {}
        self.buffer = np.array([], dtype=np.float32)
        self.all_text = []
        self.total_samples = 0


# ── FastAPI 应用 ──

app = FastAPI(title="实时语音转写 + LLM 摘要（流式）")


@app.on_event("startup")
async def startup():
    # 在后台线程加载模型，不阻塞服务启动
    loop = asyncio.get_event_loop()
    await loop.run_in_executor(None, get_asr_model)
    await loop.run_in_executor(None, get_punc_model)
    logger.info("✅ ASR + 标点模型均就绪")


@app.websocket("/ws/audio")
async def websocket_audio(websocket: WebSocket):
    await websocket.accept()
    logger.info(f"🖥️ 浏览器已连接: {websocket.client}")

    session = StreamSession()
    llm_ws = None
    last_llm_time = 0

    # 连接 LLM 服务
    try:
        llm_ws = await asyncio.wait_for(
            websockets.connect(LLM_SERVER_URL, ping_interval=None), timeout=5
        )
        logger.info("✅ 已连接 LLM 摘要服务")
    except Exception:
        logger.warning("⚠️ LLM 摘要服务未连接，仅显示转写")

    await websocket.send_json({"type": "status", "content": "已连接，流式转写已就绪"})

    try:
        while True:
            raw = await websocket.receive()

            pcm_data = None
            is_stop = False

            # 解析消息（兼容多种格式）
            if isinstance(raw, str):
                try:
                    msg = json.loads(raw)
                    if msg.get("action") == "stop":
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
                        if msg.get("action") == "stop":
                            is_stop = True
                        elif msg.get("action") == "audio":
                            b64 = msg.get("data", "")
                            if b64:
                                pcm_data = base64.b64decode(b64)
                    except json.JSONDecodeError:
                        pass

            # 处理停止
            if is_stop:
                logger.info("⏹️ 停止录音")
                # 刷新最后一段音频
                final_results = session.feed_audio(b"", is_final=True)
                for text in final_results:
                    text_with_punc = add_punctuation(text)
                    session.all_text.append(text_with_punc)
                    await websocket.send_json({"type": "transcription", "text": text_with_punc})
                break

            # 处理音频
            if pcm_data and len(pcm_data) > 0:
                texts = session.feed_audio(pcm_data)

                # 稳定文本去重 + 加标点后推送
                for text in texts:
                    if text not in session.all_text[-3:]:
                        text_with_punc = add_punctuation(text)
                        session.all_text.append(text_with_punc)
                        await websocket.send_json({
                            "type": "transcription",
                            "text": text_with_punc,
                        })

                # 空闲时试探 LLM 回复
                if llm_ws:
                    await _check_llm_reply(llm_ws, websocket)

    except WebSocketDisconnect:
        logger.info("🖥️ 浏览器已断开")
    except Exception as e:
        logger.error(f"WebSocket 错误: {e}", exc_info=True)
    finally:
        # ── 停止后：全文发给 LLM 做摘要 ──
        if session.all_text and llm_ws:
            full_text = "，".join(session.all_text)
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


async def _check_llm_reply(llm_ws, browser_ws):
    """非阻塞检查 LLM 是否有推送（空闲时调用）。"""
    try:
        resp = await asyncio.wait_for(llm_ws.recv(), timeout=0.01)
        data = json.loads(resp)
        if data.get("type") == "llm_summary":
            await browser_ws.send_json({
                "type": "summary",
                "content": data.get("content", ""),
            })
    except asyncio.TimeoutError:
        pass
    except Exception:
        pass


# ── 页面路由 ──

@app.get("/")
async def index():
    return FileResponse(STATIC_DIR / "index.html")


app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


# ── 入口 ──

def main():
    logger.info("🌐 Web 服务器: http://localhost:8001")
    logger.info("   浏览器访问即可使用（流式转写）")
    uvicorn.run(app, host="0.0.0.0", port=8001, log_level="info",
                timeout_keep_alive=120)


if __name__ == "__main__":
    main()
