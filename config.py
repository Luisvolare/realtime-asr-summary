"""
应用配置
========
所有可调参数集中管理，方便修改。
"""

# ── ASR 服务（FunASR OpenAI 兼容 API） ──
ASR_SERVER_HOST = "127.0.0.1"
ASR_SERVER_PORT = 8000
ASR_SERVER_URL = f"http://{ASR_SERVER_HOST}:{ASR_SERVER_PORT}/v1"

# ASR 模型选择（传给 funasr-server）
#   auto        → GPU: fun-asr-nano, CPU: sensevoice
#   sensevoice  → SenseVoiceSmall（推荐 CPU，5 语种，轻量快速）
#   paraformer  → Paraformer（中英，带时间戳，高精度）
#   fun-asr-nano→ Fun-ASR-Nano（需 GPU，最高精度）
#
# 使用非内置模型（如 paraformer-zh-streaming）：
#   启动时加 --model-path <模型名>
#   例: funasr-server --device cpu --model-path paraformer-zh-streaming --model paraformer
ASR_MODEL = "paraformer"

# 实际加载的模型（为空则使用 ASR_MODEL 的默认值）
# 设为 "paraformer-zh-streaming" 可切换为流式模型
ASR_MODEL_PATH = "paraformer-zh-streaming"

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
SUMMARY_SYSTEM_PROMPT = """你是一个实时会议摘要助手。根据用户的语音输入，实时生成会议纪要。

要求：
1. 分条列出关键要点和决策
2. 每句话尽量简洁
3. 每次有新内容时，在"📌 最新要点"中输出新增内容
4. 在"📋 完整纪要"中输出累计的所有要点

当前会议记录：
{history}

请更新摘要："""

# 上下文保留最近 N 句
MAX_HISTORY_SENTENCES = 30

# ── 音频参数 ──
SAMPLE_RATE = 16000     # FunASR 要求的采样率
CHANNELS = 1            # 单声道
SAMPLE_WIDTH = 2        # 16-bit PCM
