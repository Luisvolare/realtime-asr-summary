# 实时语音转写 + LLM 摘要应用

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

基于 **FunASR** + **LLM** 的实时语音转写与会议摘要系统：把会议语音实时转成文字，并自动生成简洁的会议纪要。

## ✨ 特性

- **实时转写**：浏览器模式（推荐）在 `web_server.py` 内直接加载 Paraformer-zh + N-gram 语言模型 + VAD 流水线；终端模式走独立的 FunASR Server（OpenAI 兼容 REST API）
- **标点恢复**：录音结束后对全文用 ct-punc 修正标点与断句，避免逐块加标点导致的错误断句
- **LLM 摘要**：兼容任意 OpenAI 接口（DeepSeek / Ollama / OpenAI / vLLM 等），流式生成会议纪要
- **浏览器界面**：实时显示转写与摘要，一键导出 Markdown 记录
- **终端模式**：命令行实时转写 + 摘要，适合无浏览器环境

## 🏗️ 架构

```
麦克风 → 音频分块 → ASR（FunASR） → LLM 摘要 → 展示
                       ↑                 ↑
        浏览器模式：web_server.py 内置模型   LLM 摘要服务 (WebSocket 8765)
        终端模式：  funasr-server 独立服务   （OpenAI 兼容 REST，8000）
```

## 环境要求

| 组件        | 要求                             |
| ----------- | -------------------------------- |
| Python      | ≥ 3.8                            |
| 内存        | ≥ 8GB（CPU 推理需要）            |
| GPU（可选） | NVIDIA GPU + CUDA 可获得更低延迟 |
| 麦克风      | 系统需要有可用的麦克风输入设备   |

## 安装

```bash
pip install -r requirements.txt
```

首次运行会自动下载 ASR / 标点模型（数百 MB ~ 1GB），需联网。

环境变量模板见 [`.env.example`](.env.example)：复制为 `.env` 并填写，或在 shell 中导出同名变量（`LLM_API_BASE` / `LLM_API_KEY` / `LLM_MODEL_NAME` 均可覆盖）。

### LLM 服务（任选其一）

| 服务               | 配置方式                                                                                      |
| ------------------ | --------------------------------------------------------------------------------------------- |
| DeepSeek（默认）   | 设置环境变量 `DEEPSEEK_API_KEY=你的Key`（或填 `config.py` 的 `LLM_API_KEY`；`LLM_API_BASE` 已默认指向 DeepSeek） |
| Ollama（本地免费） | `ollama pull qwen2.5:7b`；改 `LLM_API_BASE = "http://localhost:11434/v1"`，`LLM_API_KEY` 留空 |
| OpenAI / vLLM 等   | 参照 `config.py` 修改 `LLM_API_BASE` / `LLM_API_KEY` / `LLM_MODEL_NAME`                       |

## 快速启动

### 浏览器模式（推荐）

一键启动所有服务：

```bash
python run.py all
```

启动完成后打开浏览器访问 **http://localhost:8001**，点击 ▶ 开始录音。

也可以分开启动（便于调试）：

```bash
python run.py llm   # 终端1：LLM 摘要服务（可选，不启动则只有转写、没有摘要）
python run.py web   # 终端2：Web 服务器 → http://localhost:8001
```

### 终端模式

```bash
python run.py asr      # 终端1：FunASR Server（首次会下载模型）
python run.py client   # 终端2：麦克风采集 + 转写 + 摘要
```

### 音频文件测试

```bash
python run.py test speech.wav
```

## 配置

所有参数集中在 `config.py`：

| 参数                    | 说明                              | 默认值                       |
| ----------------------- | --------------------------------- | ---------------------------- |
| `ASR_MODEL`             | ASR 模型（终端模式）              | `"sensevoice"`               |
| `ASR_DEVICE`            | ASR 推理设备                      | `"cpu"`                      |
| `ASR_CHUNK_SECONDS`     | 录音分块（秒），越小延迟越低      | `3.0`                        |
| `LLM_API_BASE`          | LLM API 地址                      | `"https://api.deepseek.com"` |
| `LLM_API_KEY`           | LLM API Key，优先读环境变量 `DEEPSEEK_API_KEY`（**勿提交真实密钥**） | `""`                         |
| `LLM_MODEL_NAME`        | LLM 模型名                        | `"deepseek-v4-flash"`        |
| `SUMMARY_SYSTEM_PROMPT` | 摘要 Prompt                       | 见文件                       |
| `MAX_HISTORY_SENTENCES` | 摘要上下文保留句数                | `30`                         |

## 使用效果

### 浏览器模式

打开 http://localhost:8001 后，点击 ▶ 开始录音，左侧面板实时显示转写，点击 ⏹ 结束后右侧生成全文摘要，可下载 Markdown 记录。

### 终端模式

```text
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

浏览器模式在 `web_server.py` 的 `get_asr_model()` 中加载模型（`paraformer-zh` + N-gram LM + VAD，精度优先）；终端模式在 `config.py` 修改 `ASR_MODEL`：

- `sensevoice` — 轻量多语种（中/英/日/粤/韩），CPU 友好
- `paraformer` — 中英双语，带时间戳
- `fun-asr-nano` — 高精度，需 GPU

### LLM 模型

修改 `config.py` 中的 `LLM_MODEL_NAME`、`LLM_API_BASE`：

```python
# DeepSeek
LLM_API_BASE = "https://api.deepseek.com"
LLM_API_KEY = "sk-xxx"          # 填入你自己的 Key（或设环境变量 DEEPSEEK_API_KEY）
LLM_MODEL_NAME = "deepseek-chat"

# Ollama（本地）
LLM_API_BASE = "http://localhost:11434/v1"
LLM_API_KEY = ""                # Ollama 不需要 Key
LLM_MODEL_NAME = "qwen2.5:7b"
```

## 项目结构

```
realtime-asr-summary/
├── config.py          # 配置（模型、端口、LLM、Prompt）
├── run.py             # 一键启动入口
├── web_server.py      # 浏览器模式：内置 ASR 流水线 + WebSocket 服务 (8001)
├── llm_server.py      # LLM 摘要服务 (FastAPI WebSocket, 8765)
├── asr_client.py      # FunASR Server REST 客户端
├── audio_client.py    # 终端模式：麦克风采集 + 主控
├── static/index.html  # 浏览器前端（原生 JS，无构建步骤）
├── requirements.txt   # Python 依赖
├── AGENTS.md          # 开发约定（供 AI 助手阅读）
└── README.md          # 本文档
```


## License

[MIT](LICENSE) © 2026 luisfry
