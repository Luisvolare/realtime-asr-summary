#!/usr/bin/env python3
"""
实时语音转写 + LLM 摘要应用 — 一键启动入口
=========================================

支持两种模式：
  终端模式：麦克风 → FunASR Server → LLM → 终端输出
  浏览器模式（Web）：浏览器麦克风 → WebSocket → FunASR → LLM → 浏览器展示

使用方法：
  # 浏览器模式（推荐）—— 三个终端：
  python run.py asr          # 终端1：ASR 服务
  python run.py llm          # 终端2：LLM 摘要服务（可选，无 LLM 也能转写）
  python run.py web          # 终端3：Web 服务器 → 浏览器访问 http://localhost:8001

  # 或一键启动全部服务
  python run.py all

  # 终端模式（命令行）：
  python run.py client       # 终端录音 + 实时显示

  # 测试音频文件：
  python run.py test audio.wav

配置参数在 config.py 中修改。
"""

import subprocess
import sys
import os
import time
import logging

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(name)s] %(message)s",
)
logger = logging.getLogger("run")


def _popen(cmd, name="service"):
    """启动子进程，Windows 在新窗口中打开。"""
    logger.info(f"🚀 启动 {name}: {' '.join(cmd)}")
    if sys.platform == "win32":
        return subprocess.Popen(cmd, creationflags=subprocess.CREATE_NEW_CONSOLE)
    else:
        return subprocess.Popen(cmd)


def start_asr_server():
    """启动 FunASR Server（OpenAI 兼容 API）。"""
    from config import ASR_SERVER_HOST, ASR_SERVER_PORT, ASR_DEVICE, ASR_MODEL, ASR_MODEL_PATH

    effective_model = ASR_MODEL_PATH if ASR_MODEL_PATH else ASR_MODEL
    logger.info(f"   模型: {effective_model} (API名: {ASR_MODEL}), 设备: {ASR_DEVICE}, 端口: {ASR_SERVER_PORT}")
    logger.info(f"   首次启动会下载模型，请耐心等待...")

    cmd = [
        sys.executable, "-m", "funasr.bin.server",
        "--host", ASR_SERVER_HOST,
        "--port", str(ASR_SERVER_PORT),
        "--device", ASR_DEVICE,
        "--model", ASR_MODEL,
    ]
    if ASR_MODEL_PATH:
        cmd += ["--model-path", ASR_MODEL_PATH]
    return _popen(cmd, "ASR Server")


def start_llm_server():
    """启动 LLM 摘要服务。"""
    from config import LLM_SERVER_HOST, LLM_SERVER_PORT

    cmd = [sys.executable, "llm_server.py"]
    return _popen(cmd, "LLM Server")


def start_web_server():
    """启动 Web 服务器（浏览器前端）。"""
    cmd = [sys.executable, "web_server.py"]
    return _popen(cmd, "Web Server")


def start_client():
    """启动终端音频客户端。"""
    cmd = [sys.executable, "audio_client.py"]
    return _popen(cmd, "Audio Client")


def test_with_file(audio_file: str):
    """用音频文件测试 ASR + LLM 流程。"""
    from asr_client import create_asr_client
    from config import LLM_API_BASE, LLM_MODEL_NAME
    from openai import OpenAI

    if not os.path.isfile(audio_file):
        logger.error(f"文件不存在: {audio_file}")
        return

    logger.info(f"📂 测试音频文件: {audio_file}")

    # ASR 转写
    client = create_asr_client()
    if not client.check_health():
        logger.error("❌ ASR 服务未启动，请先运行: python run.py asr")
        return

    result = client.transcribe_file(audio_file)
    text = result.get("text", "")

    if not text:
        logger.warning("转写结果为空")
        return

    print(f"\n{'='*60}")
    print(f"🎤 转写结果:")
    print(f"{'='*60}")
    print(text)

    # LLM 摘要
    print(f"\n{'='*60}")
    print(f"📝 正在生成摘要...")
    print(f"{'='*60}")

    llm = OpenAI(base_url=LLM_API_BASE, api_key="ollama")
    response = llm.chat.completions.create(
        model=LLM_MODEL_NAME,
        messages=[
            {"role": "system", "content": "你是一个专业的会议摘要助手。"},
            {"role": "user", "content": f"请对以下语音转写内容生成简洁的摘要：\n\n{text}"},
        ],
        temperature=0.3,
    )
    print(response.choices[0].message.content)
    print()


def wait_all(procs):
    """等待所有进程结束，处理 Ctrl+C。"""
    try:
        for p in procs:
            p.wait()
    except KeyboardInterrupt:
        logger.info("\n正在停止所有服务...")
        for p in procs:
            try:
                p.terminate()
            except Exception:
                pass
        logger.info("已停止")


def print_help():
    print(__doc__)


def main():
    if len(sys.argv) < 2:
        print_help()
        return

    command = sys.argv[1]

    if command == "all":
        logger.info("🚀 启动所有服务...")
        procs = []
        procs.append(start_asr_server())
        time.sleep(3)
        procs.append(start_llm_server())
        time.sleep(2)
        procs.append(start_web_server())
        time.sleep(1)
        logger.info("\n✅ 所有服务已启动！")
        logger.info("   打开浏览器访问: http://localhost:8001")
        logger.info("   按 Ctrl+C 停止所有服务\n")
        wait_all(procs)

    elif command == "asr":
        proc = start_asr_server()
        wait_all([proc])

    elif command == "llm":
        proc = start_llm_server()
        wait_all([proc])

    elif command == "web":
        proc = start_web_server()
        wait_all([proc])

    elif command == "client":
        proc = start_client()
        wait_all([proc])

    elif command == "test":
        if len(sys.argv) < 3:
            logger.error("请指定音频文件路径: python run.py test <audio.wav>")
            return
        test_with_file(sys.argv[2])

    else:
        print_help()


if __name__ == "__main__":
    main()
