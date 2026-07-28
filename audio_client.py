"""
实时语音转写 + LLM 摘要主客户端
==============================
从麦克风采集音频 → 分块发送给 FunASR API → 转写文本 → 发送给 LLM 摘要服务
"""

import asyncio
import json
import logging
import sys
import time
from queue import Queue, Empty
from threading import Thread

import numpy as np
import websockets

from asr_client import create_asr_client
from config import (
    ASR_CHUNK_SECONDS,
    ASR_DEVICE,
    LLM_SERVER_URL,
    SAMPLE_RATE,
    CHANNELS,
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
)
logger = logging.getLogger("audio-client")


# ── 音频采集 ──

class AudioCapture:
    """从麦克风采集音频数据，通过队列输出。"""

    def __init__(self, sample_rate=SAMPLE_RATE, chunk_seconds=ASR_CHUNK_SECONDS):
        self.sample_rate = sample_rate
        self.chunk_size = int(sample_rate * chunk_seconds)
        self.queue: Queue = Queue()
        self._running = False
        self._stream = None
        self._audio = None
        self._thread = None

    def start(self):
        """在后台线程中打开麦克风并持续采集。"""
        import pyaudio

        self._audio = pyaudio.PyAudio()

        # 查找可用输入设备
        input_device = None
        info = self._audio.get_host_api_info_by_index(0)
        for i in range(info.get("deviceCount", 0)):
            dev = self._audio.get_device_info_by_host_api_device_index(0, i)
            if dev.get("maxInputChannels", 0) > 0:
                input_device = i
                logger.info(
                    f"  🎤 输入设备 [{i}]: {dev.get('name')} "
                    f"({dev.get('maxInputChannels')}ch, "
                    f"{dev.get('defaultSampleRate'):.0f}Hz)"
                )

        if input_device is None:
            raise RuntimeError("未找到麦克风输入设备！请连接麦克风后重试。")

        self._running = True

        def _record():
            """后台线程：持续读取麦克风数据放入队列。"""
            stream = self._audio.open(
                format=pyaudio.paInt16,
                channels=CHANNELS,
                rate=self.sample_rate,
                input=True,
                input_device_index=input_device,
                frames_per_buffer=self.chunk_size,
            )
            logger.info(f"✅ 麦克风已打开 (设备 {input_device})")

            while self._running:
                try:
                    raw = stream.read(self.chunk_size, exception_on_overflow=False)
                    audio_array = (
                        np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
                    )
                    self.queue.put(audio_array)
                except Exception as e:
                    logger.error(f"录音错误: {e}")
                    break

            stream.stop_stream()
            stream.close()

        self._thread = Thread(target=_record, daemon=True)
        self._thread.start()

    def stop(self):
        """停止采集。"""
        self._running = False
        if self._thread:
            self._thread.join(timeout=2)
        if self._audio:
            self._audio.terminate()

    def get_chunk(self, timeout: float | None = None) -> np.ndarray | None:
        """从队列获取一个音频块。"""
        try:
            return self.queue.get(timeout=timeout)
        except Empty:
            return None


# ── 主客户端 ──

class RealtimeASRSummaryClient:
    """实时转写 + 摘要主控器。"""

    def __init__(self):
        self.asr_client = create_asr_client()
        self.audio_capture = None
        self._running = False
        self._audio_buffer = np.array([], dtype=np.float32)
        self._full_transcript = []
        self._last_llm_update = 0
        self._llm_ws = None

    async def _connect_llm(self) -> bool:
        """连接到 LLM 摘要服务。"""
        try:
            self._llm_ws = await asyncio.wait_for(
                websockets.connect(LLM_SERVER_URL, ping_interval=None),
                timeout=5,
            )
            logger.info(f"✅ 已连接 LLM 摘要服务 ({LLM_SERVER_URL})")
            return True
        except asyncio.TimeoutError:
            return False
        except Exception as e:
            logger.debug(f"连接 LLM 服务失败: {e}")
            return False

    async def _send_to_llm(self, text: str, is_final: bool = True):
        """发送转写文本给 LLM 摘要服务。"""
        if not self._llm_ws or not text.strip():
            return
        try:
            msg = json.dumps({"text": text, "is_final": is_final})
            await self._llm_ws.send(msg)
        except Exception as e:
            logger.warning(f"发送到 LLM 失败: {e}")

    async def _recv_from_llm(self):
        """从 LLM 服务接收摘要结果。"""
        if not self._llm_ws:
            return
        try:
            msg = await asyncio.wait_for(self._llm_ws.recv(), timeout=0.05)
            data = json.loads(msg)
            msg_type = data.get("type", "")

            if msg_type == "llm_summary":
                print(f"\n{'='*60}")
                print(f"📝 实时摘要:")
                print(f"{'='*60}")
                print(data.get("content", ""))
                print(f"{'='*60}\n")

        except asyncio.TimeoutError:
            pass
        except websockets.exceptions.ConnectionClosed:
            logger.warning("LLM 连接已关闭")
            self._llm_ws = None
        except Exception as e:
            logger.debug(f"接收 LLM 响应异常: {e}")

    async def _process_audio_chunk(self, chunk: np.ndarray):
        """处理一个音频块：累积 → 达到分块大小 → 调用 ASR API。"""
        self._audio_buffer = np.concatenate([self._audio_buffer, chunk])

        min_samples = int(SAMPLE_RATE * ASR_CHUNK_SECONDS)
        if len(self._audio_buffer) < min_samples:
            return

        # 取出 chunk 大小的数据去转写
        send_data = self._audio_buffer[:min_samples]
        self._audio_buffer = self._audio_buffer[min_samples:]

        try:
            loop = asyncio.get_running_loop()
            result = await loop.run_in_executor(
                None, self.asr_client.transcribe, send_data, SAMPLE_RATE
            )

            text = result.get("text", "").strip()
            if not text:
                return

            # 显示转写结果
            timestamp = time.strftime("%H:%M:%S")
            print(f"\n[{timestamp}] 🎤 {text}")

            # 保存历史
            self._full_transcript.append(text)

            # 每积累 3 句或间隔 >15 秒触发一次 LLM 摘要
            now = time.time()
            should_summarize = (
                len(self._full_transcript) >= 3
                and (
                    len(self._full_transcript) % 3 == 0
                    or now - self._last_llm_update > 15
                )
            )

            if should_summarize and self._llm_ws:
                self._last_llm_update = now
                context = "，".join(self._full_transcript[-5:])
                await self._send_to_llm(context, is_final=True)
                await self._recv_from_llm()

        except Exception as e:
            logger.error(f"ASR 转写失败: {e}")

    async def _wait_for_asr(self) -> bool:
        """等待 ASR 服务就绪（最多重试 60 秒）。"""
        logger.info("⏳ 正在等待 ASR 服务就绪...")
        for i in range(30):
            if self.asr_client.check_health():
                logger.info("✅ ASR 服务就绪")
                return True
            if i == 0:
                logger.info(
                    "  请在另一个终端启动 ASR 服务：\n"
                    f"    funasr-server --device {ASR_DEVICE} --model sensevoice"
                )
            if i < 5 or i % 5 == 4:
                logger.info(f"  等待 ASR 服务... ({i + 1}/30)")
            await asyncio.sleep(2)

        logger.error(
            "❌ ASR 服务未就绪（已等待 60 秒）！\n"
            f"  请确保已启动: funasr-server --device {ASR_DEVICE} --model sensevoice"
        )
        return False

    async def _wait_for_llm(self) -> bool:
        """等待 LLM 服务就绪（最多重试 30 秒）。"""
        logger.info("⏳ 正在等待 LLM 摘要服务...")
        for i in range(15):
            if await self._connect_llm():
                logger.info("✅ LLM 摘要服务就绪")
                return True
            if i == 0:
                logger.info(
                    "  请在另一个终端启动 LLM 服务：\n"
                    "    python llm_server.py"
                )
            if i < 3 or i % 3 == 2:
                logger.info(f"  等待 LLM 服务... ({i + 1}/15)")
            await asyncio.sleep(2)

        logger.warning(
            "⚠️ LLM 摘要服务未连接（已等待 30 秒）。\n"
            "  转写功能仍可工作，摘要将在 LLM 服务就绪后自动恢复。"
        )
        # 不阻塞，客户端继续运行，LLM 连接重试留到主循环
        return False

    async def _try_reconnect_llm(self):
        """在主循环中定期尝试重连 LLM。"""
        if self._llm_ws is None:
            ok = await self._connect_llm()
            if ok:
                # 把之前累积的文本发过去做一次摘要
                if self._full_transcript:
                    context = "，".join(self._full_transcript[-10:])
                    await self._send_to_llm(context, is_final=True)
                    await self._recv_from_llm()

    async def run(self):
        """运行主循环。"""
        # ── 等待 ASR 服务 ──
        if not await self._wait_for_asr():
            return

        # ── 等待 LLM 服务（可选，不阻塞） ──
        await self._wait_for_llm()

        # ── 启动麦克风 ──
        try:
            self.audio_capture = AudioCapture()
            self.audio_capture.start()
        except ImportError:
            logger.error(
                "❌ 需要安装 pyaudio:\n"
                "    pip install pyaudio\n\n"
                "  如果安装失败，Windows 用户可尝试:\n"
                "    pip install pipwin\n"
                "    pipwin install pyaudio"
            )
            return
        except RuntimeError as e:
            logger.error(f"❌ {e}")
            return
        except Exception as e:
            logger.error(f"❌ 启动麦克风失败: {e}")
            return

        self._running = True
        print("\n" + "=" * 60)
        print("  🎙️  实时转写 + LLM 摘要已启动")
        print("  按 Ctrl+C 停止")
        print("=" * 60)

        # ── 主循环 ──
        reconnect_interval = 10  # 每 10 秒尝试重连 LLM
        last_reconnect = 0

        try:
            while self._running:
                chunk = self.audio_capture.get_chunk(timeout=0.2)
                if chunk is not None:
                    await self._process_audio_chunk(chunk)
                else:
                    # 空闲时：收 LLM 消息 + 定期尝试重连
                    await self._recv_from_llm()
                    now = time.time()
                    if now - last_reconnect > reconnect_interval:
                        last_reconnect = now
                        await self._try_reconnect_llm()

        except KeyboardInterrupt:
            print("\n⏹️ 正在停止...")
        finally:
            self.cleanup()

    def cleanup(self):
        """清理资源。"""
        self._running = False

        if self.audio_capture:
            self.audio_capture.stop()

        if self._llm_ws:
            try:
                loop = asyncio.new_event_loop()
                loop.run_until_complete(self._llm_ws.close())
                loop.close()
            except Exception:
                pass

        if self._full_transcript:
            print(f"\n📄 完整转写记录 ({len(self._full_transcript)} 段):")
            for i, t in enumerate(self._full_transcript, 1):
                print(f"  {i:3d}. {t}")

        print("✅ 已停止")


# ── 启动入口 ──

async def main():
    client = RealtimeASRSummaryClient()
    await client.run()


if __name__ == "__main__":
    try:
        asyncio.run(main())
    except KeyboardInterrupt:
        pass
