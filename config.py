"""
应用配置
========
所有可调参数集中管理，方便修改。
"""

# ── ASR 服务（FunASR OpenAI 兼容 API） ──
ASR_SERVER_HOST = "127.0.0.1"
ASR_SERVER_PORT = 8000
ASR_SERVER_URL = f"http://{ASR_SERVER_HOST}:{ASR_SERVER_PORT}/v1"

# ASR 模型选择
#
# web_server.py 直接加载 paraformer-zh-streaming 模型做流式转写，
# 不依赖 funasr-server。以下配置仅用于终端模式（audio_client.py）
# 和文件测试（python run.py test）。
#
#   sensevoice  → SenseVoiceSmall（CPU 轻量，5 语种）
#   paraformer  → Paraformer（中英，带时间戳）
#   fun-asr-nano→ Fun-ASR-Nano（需 GPU）
# web_server.py 直接加载的 ASR 模型
# 精度优先级: paraformer-large > sensevoice > paraformer-zh-streaming > paraformer-zh
# CPU 推荐: sensevoice（自带标点，速度最快）
# 最高精度（需 GPU）: FunAudioLLM/Fun-ASR-Nano-2512
# ASR 模型
# web_server.py 直接加载模型做转写（不依赖 funasr-server）
#   sensevoice          → SenseVoiceSmall（推荐 CPU，精度高，内置标点）
#   paraformer-zh       → Paraformer（中英，需额外标点模型）
#   paraformer-zh-streaming → 流式版 Paraformer（精度略低）
ASR_MODEL = "sensevoice"

# 非内置模型路径（终端模式使用 funasr-server 时生效）
# 设为空字符串 "" 则使用 ASR_MODEL 的默认模型
ASR_MODEL_PATH = ""

# 推理设备：cuda / cpu
ASR_DEVICE = "cpu"

# 录音分块大小（秒），越小延迟越低但 API 调用更频繁
ASR_CHUNK_SECONDS = 3.0

# ── LLM 摘要服务 ──
LLM_SERVER_HOST = "127.0.0.1"
LLM_SERVER_PORT = 8765
LLM_SERVER_URL = f"ws://{LLM_SERVER_HOST}:{LLM_SERVER_PORT}/llm"

# ── LLM 模型配置（OpenAI 兼容接口） ──
# 支持：Ollama, vLLM, OpenAI API, DeepSeek, 通义千问 等
LLM_API_BASE = "https://api.deepseek.com"  # Ollama 默认地址
LLM_API_KEY = "sk-REDACTED"                      # Ollama 不需要真实 key
LLM_MODEL_NAME = "deepseek-v4-flash"              # 模型名称

# ── LLM 摘要 Prompt ──
SUMMARY_SYSTEM_PROMPT = """你是一个会议摘要助手。根据用户的语音输入，生成简洁的会议纪要。

要求：
1. 分条列出关键要点和决策
2. 每句话尽量简洁
3. 用简洁的 Markdown 格式

当前会议记录：
{history}

请生成摘要："""

# 上下文保留最近 N 句
MAX_HISTORY_SENTENCES = 30

# ── 音频参数 ──
SAMPLE_RATE = 16000     # FunASR 要求的采样率
CHANNELS = 1            # 单声道
SAMPLE_WIDTH = 2        # 16-bit PCM
