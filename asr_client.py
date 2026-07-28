"""
FunASR OpenAI 兼容 API 客户端
==============================
封装 FunASR Server 的 REST API，实现音频分块转写 + 热词设置。
"""

import io
import json
import logging
import time
from pathlib import Path
from urllib.request import urlopen, Request
from urllib.error import URLError

import numpy as np
from openai import OpenAI

from config import ASR_SERVER_HOST, ASR_SERVER_PORT, ASR_SERVER_URL, ASR_MODEL

logger = logging.getLogger("asr-client")


class FunASRClient:
    """FunASR OpenAI 兼容 API 的同步客户端。"""

    def __init__(self, base_url: str = ASR_SERVER_URL, model: str = ASR_MODEL):
        self.base_url = base_url.rstrip("/")
        self.client = OpenAI(base_url=base_url, api_key="not-needed")
        self.model = model
        self._available = False

    def check_health(self) -> bool:
        """用 HTTP 直连检查 ASR 服务是否可用（不依赖 OpenAI SDK 的 models 端点）。"""
        for attempt in range(3):
            try:
                url = f"http://{ASR_SERVER_HOST}:{ASR_SERVER_PORT}/docs"
                req = Request(url, method="HEAD")
                with urlopen(req, timeout=3):
                    self._available = True
                    return True
            except Exception:
                try:
                    # Fallback: 直接访问 /v1 路径
                    url = f"http://{ASR_SERVER_HOST}:{ASR_SERVER_PORT}/v1"
                    req = Request(url, method="HEAD")
                    with urlopen(req, timeout=2):
                        self._available = True
                        return True
                except Exception:
                    if attempt < 2:
                        time.sleep(2)
                    continue
        logger.warning(f"ASR server not available at {ASR_SERVER_HOST}:{ASR_SERVER_PORT}")
        self._available = False
        return False

    def transcribe(self, audio_data: np.ndarray, sample_rate: int = 16000) -> dict:
        """
        转写一段音频数据。

        参数
        ----
        audio_data : np.ndarray
            float32 类型的音频数据，取值范围 [-1, 1]
        sample_rate : int
            采样率，默认为 16000

        返回
        ----
        dict: {"text": str, "segments": list[dict], ...}
        """
        import soundfile as sf
        from io import BytesIO

        # 将 float32 numpy 数组写入内存 WAV
        buf = BytesIO()
        sf.write(buf, audio_data, sample_rate, format="WAV", subtype="PCM_16")
        buf.seek(0)

        try:
            response = self.client.audio.transcriptions.create(
                model=self.model,
                file=("audio.wav", buf, "audio/wav"),
                response_format="verbose_json",
                language="auto",
            )

            result = {
                "text": response.text or "",
                "segments": [],
            }

            if hasattr(response, "segments") and response.segments:
                for seg in response.segments:
                    result["segments"].append({
                        "start": getattr(seg, "start", 0),
                        "end": getattr(seg, "end", 0),
                        "text": getattr(seg, "text", ""),
                    })

            return result

        except Exception as e:
            logger.error(f"Transcription error: {e}")
            return {"text": "", "segments": []}

    def transcribe_file(self, file_path: str | Path) -> dict:
        """转写一个音频文件。"""
        with open(file_path, "rb") as f:
            try:
                response = self.client.audio.transcriptions.create(
                    model=self.model,
                    file=("audio.wav", f, "audio/wav"),
                    response_format="verbose_json",
                    language="auto",
                )
                return {
                    "text": response.text or "",
                    "segments": [
                        {
                            "start": getattr(s, "start", 0),
                            "end": getattr(s, "end", 0),
                            "text": getattr(s, "text", ""),
                        }
                        for s in (response.segments or [])
                    ],
                }
            except Exception as e:
                logger.error(f"File transcription error: {e}")
                return {"text": "", "segments": []}


# ── 便捷函数 ──

def create_asr_client() -> FunASRClient:
    """创建并返回一个已检查健康的 ASR 客户端。"""
    client = FunASRClient()
    if not client.check_health():
        logger.warning(
            "ASR server 未就绪。请先启动 FunASR Server：\n"
            "  funasr-server --device cpu --model sensevoice"
        )
    return client
