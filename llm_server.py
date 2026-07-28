"""
LLM 流式摘要服务
================
FastAPI WebSocket 服务：接收 ASR 转写文本 → 调用 LLM 生成实时摘要 → 流式推送结果。
"""

import json
import logging
from contextlib import asynccontextmanager

import uvicorn
from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from openai import AsyncOpenAI

from config import (
    LLM_SERVER_HOST,
    LLM_SERVER_PORT,
    LLM_API_BASE,
    LLM_API_KEY,
    LLM_MODEL_NAME,
    SUMMARY_SYSTEM_PROMPT,
    MAX_HISTORY_SENTENCES,
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
)
logger = logging.getLogger("llm-server")


# ── 会话管理 ──

class SessionStore:
    """管理所有 WebSocket 会话的上下文历史。"""

    def __init__(self):
        self._sessions: dict[int, dict] = {}

    def create(self, session_id: int) -> dict:
        self._sessions[session_id] = {
            "history": [],
            "full_summary": "",
        }
        return self._sessions[session_id]

    def get(self, session_id: int) -> dict | None:
        return self._sessions.get(session_id)

    def delete(self, session_id: int):
        self._sessions.pop(session_id, None)


sessions = SessionStore()
llm_client: AsyncOpenAI | None = None


# ── LLM 调用 ──

async def call_llm_summary(history: list[str]) -> str:
    """调用 LLM 生成摘要，返回完整摘要文本（非流式）。"""
    history_str = "\n".join(f"- {s}" for s in history[-MAX_HISTORY_SENTENCES:])
    prompt = SUMMARY_SYSTEM_PROMPT.format(history=history_str)

    response = await llm_client.chat.completions.create(
        model=LLM_MODEL_NAME,
        messages=[
            {"role": "system", "content": "你是一个专业的会议摘要助手，请根据会议记录生成简洁的要点。"},
            {"role": "user", "content": prompt},
        ],
        temperature=0.3,
        max_tokens=1024,
    )
    return response.choices[0].message.content or ""


async def call_llm_summary_stream(history: list[str]) -> str:
    """调用 LLM 流式生成摘要，逐块拼接后返回完整结果。"""
    history_str = "\n".join(f"- {s}" for s in history[-MAX_HISTORY_SENTENCES:])
    prompt = SUMMARY_SYSTEM_PROMPT.format(history=history_str)

    stream = await llm_client.chat.completions.create(
        model=LLM_MODEL_NAME,
        messages=[
            {"role": "system", "content": "你是一个专业的会议摘要助手，请根据会议记录生成简洁的要点。"},
            {"role": "user", "content": prompt},
        ],
        temperature=0.3,
        max_tokens=1024,
        stream=True,
    )

    full_response = []
    async for chunk in stream:
        content = chunk.choices[0].delta.content or ""
        full_response.append(content)

    return "".join(full_response)


async def call_llm_summary_stream_ws(websocket: WebSocket, history: list[str]):
    """调用 LLM 流式生成，并通过 WebSocket 逐块推送。"""
    history_str = "\n".join(f"- {s}" for s in history[-MAX_HISTORY_SENTENCES:])
    prompt = SUMMARY_SYSTEM_PROMPT.format(history=history_str)

    stream = await llm_client.chat.completions.create(
        model=LLM_MODEL_NAME,
        messages=[
            {"role": "system", "content": "你是一个专业的会议摘要助手，请根据会议记录生成简洁的要点。"},
            {"role": "user", "content": prompt},
        ],
        temperature=0.3,
        max_tokens=1024,
        stream=True,
    )

    full_text = []
    async for chunk in stream:
        content = chunk.choices[0].delta.content or ""
        full_text.append(content)
        await websocket.send_json({
            "type": "llm_chunk",
            "content": content,
        })

    result = "".join(full_text)
    await websocket.send_json({
        "type": "llm_summary",
        "content": result,
    })
    return result


# ── FastAPI 应用 ──

@asynccontextmanager
async def lifespan(app: FastAPI):
    global llm_client
    logger.info(f"LLM client: base_url={LLM_API_BASE}, model={LLM_MODEL_NAME}")
    llm_client = AsyncOpenAI(base_url=LLM_API_BASE, api_key=LLM_API_KEY)
    yield
    await llm_client.close()


app = FastAPI(title="LLM Summary Service", lifespan=lifespan)


@app.websocket("/llm")
async def llm_endpoint(websocket: WebSocket):
    """WebSocket 端点：接收 ASR 文本 → 返回 LLM 流式摘要。"""
    await websocket.accept()
    session = sessions.create(id(websocket))
    logger.info(f"LLM client connected: {websocket.client}")

    try:
        while True:
            data = await websocket.receive_text()

            try:
                msg = json.loads(data)
                text = msg.get("text", data)
                is_final = msg.get("is_final", True)
            except json.JSONDecodeError:
                text = data
                is_final = True

            if not text.strip():
                continue

            # 追加到历史
            session["history"].append(text.strip())

            if is_final:
                logger.info(f"ASR final: {text[:60]}...")
                await call_llm_summary_stream_ws(websocket, session["history"])
            else:
                # 中间结果：只确认收到，不触发 LLM
                await websocket.send_json({
                    "type": "partial_ack",
                    "content": f"已收到中间结果 ({len(text)} 字符)",
                })

    except WebSocketDisconnect:
        logger.info("LLM client disconnected")
    except Exception as e:
        logger.error(f"LLM error: {e}", exc_info=True)
    finally:
        sessions.delete(id(websocket))


@app.get("/health")
async def health():
    return {"status": "ok", "model": LLM_MODEL_NAME}


# ── 启动入口 ──

def main():
    logger.info(f"Starting LLM Summary Server on ws://{LLM_SERVER_HOST}:{LLM_SERVER_PORT}")
    uvicorn.run(
        app,
        host=LLM_SERVER_HOST,
        port=LLM_SERVER_PORT,
        log_level="info",
    )


if __name__ == "__main__":
    main()
