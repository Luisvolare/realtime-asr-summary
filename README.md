# 实时语音转写 + LLM 摘要应用

基于 **FunASR** + **LLM** 的实时语音转写与摘要系统。

## 架构

```
麦克风 → 音频分块 → FunASR Server (ASR) → LLM Server (摘要) → 终端展示
                            ↑                      ↑
                    OpenAI 兼容 REST API      FastAPI WebSocket
```

## 环境要求

| 组件     | 要求                                         |
| -------- | -------------------------------------------- |
| Python   | ≥ 3.8                                        |
| 内存     | ≥ 8GB（CPU 推理需要）                        |
| GPU（可选） | NVIDIA GPU + CUDA 可获得更低延迟           |
| 麦克风   | 系统需要有可用的麦克风输入设备               |

## 安装

```bash
# 1. 进入项目目录
cd realtime-asr-summary

# 2. 安装依赖
pip install -r requirements.txt

# 3. 确保 LLM 服务可用（任选其一）
#    Ollama（推荐，本地运行）:
#      https://ollama.com/download
#      ollama pull qwen2.5:7b
#
#    OpenAI API（需 API Key）:
#      修改 config.py 中的 LLM_API_BASE 和 LLM_API_KEY
```

## 快速启动

### 方式一：一键启动所有服务

```bash
python run.py all
```

这会在三个新终端窗口中分别启动：
1. **FunASR Server** — ASR 转写服务（首次会下载模型）
2. **LLM 摘要服务** — WebSocket 摘要生成
3. **音频客户端** — 麦克风采集 + 转写 + 摘要

### 方式二：分别启动（推荐，便于调试）

**终端 1 — 启动 ASR 服务：**

```bash
python run.py asr
# 或手动启动：
funasr-server --device cpu --model sensevoice
```

> ⏱ 首次启动会下载 SenseVoiceSmall 模型（约 900MB），请耐心等待

**终端 2 — 启动 LLM 摘要服务：**

```bash
python run.py llm
# 或：
python llm_server.py
```

**终端 3 — 启动音频客户端：**

```bash
python run.py client
# 或：
python audio_client.py
```

### 方式三：音频文件测试

```bash
python run.py test speech.wav
```

## 配置

所有参数集中在 `config.py` 中修改：

| 参数 | 说明 | 默认值 |
|------|------|--------|
| `ASR_DEVICE` | ASR 推理设备 | `"cpu"` |
| `ASR_MODEL` | ASR 模型 | `"sensevoice"` |
| `ASR_CHUNK_SECONDS` | 每个音频块时长(秒) | `3.0` |
| `LLM_MODEL_NAME` | LLM 模型名 | `"qwen2.5:7b"` |
| `LLM_API_BASE` | LLM API 地址 | `"http://localhost:11434/v1"` |
| `SUMMARY_SYSTEM_PROMPT` | 摘要 Prompt | 见文件 |

## 使用效果

运行客户端后，终端会实时显示：

```
🎙️ 实时转写 + LLM 摘要已启动
按 Ctrl+C 停止并退出

[14:30:15] 🎤 大家好，今天我们来讨论一下项目进展
[14:30:21] 🎤 上个季度我们完成了核心功能的开发
[14:30:27] 🎤 接下来要重点解决性能优化的问题

============================================================
📝 实时摘要:
============================================================
📌 最新要点：
- 会议主题：项目进展讨论
- 已完成：核心功能开发
- 下一步：性能优化
============================================================
```

## 模型替换

### ASR 模型

在 `config.py` 中修改 `ASR_MODEL`：

- `sensevoice` — 轻量多语种（中/英/日/粤/韩），CPU 友好
- `paraformer` — 中英双语，带时间戳
- `fun-asr-nano` — 高精度，需 GPU

### LLM 模型

修改 `LLM_MODEL_NAME` 和 `LLM_API_BASE`：

```python
# Ollama
LLM_API_BASE = "http://localhost:11434/v1"
LLM_MODEL_NAME = "qwen2.5:7b"

# OpenAI
LLM_API_BASE = "https://api.openai.com/v1"
LLM_API_KEY = "sk-xxx"
LLM_MODEL_NAME = "gpt-4o-mini"

# DeepSeek
LLM_API_BASE = "https://api.deepseek.com/v1"
LLM_API_KEY = "sk-xxx"
LLM_MODEL_NAME = "deepseek-chat"
```

## 项目结构

```
realtime-asr-summary/
├── config.py          # 配置文件
├── llm_server.py      # LLM 摘要服务 (FastAPI WebSocket)
├── asr_client.py      # FunASR API 客户端
├── audio_client.py    # 音频采集 + 主控客户端
├── run.py             # 一键启动入口
├── requirements.txt   # Python 依赖
└── README.md          # 本文件
```

## 常见问题

**Q: ASR 服务启动失败？**
A: 确保已安装 `funasr`：`pip install funasr`。首次启动会下载模型，需联网。

**Q: LLM 服务连接失败？**
A: 确保 Ollama 已启动（`ollama serve`）且已拉取模型（`ollama pull qwen2.5:7b`）。

**Q: 没有麦克风？**
A: 使用文件测试模式：`python run.py test audio.wav`。

**Q: 延迟太高？**
A: 减少 `ASR_CHUNK_SECONDS`（如设为 1.5），或换用 GPU（`ASR_DEVICE = "cuda"`）。
