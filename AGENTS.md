# AGENTS.md

实时语音转写 + LLM 摘要应用（Realtime ASR + LLM Summary）。
基于 FunASR + LLM 的会议语音转写与摘要系统。代码注释、UI、commit message 均为中文，保持该惯例。

## 架构

两种模式，共用 `config.py`：

- **浏览器模式（推荐）**：`web_server.py`（端口 8001）直接加载 FunASR `AutoModel`（`paraformer-zh` + `fsmn-vad` + N-gram LM + `ct-punc` 标点）做流式转写。浏览器麦克风 → WebSocket `/ws/audio` → ASR → LLM → 前端展示。`static/index.html` 是纯原生 JS 单文件前端，无构建步骤。
- **终端模式**：`audio_client.py` 用 pyaudio 采麦克风 → `asr_client.py` 调 FunASR Server（OpenAI 兼容 REST，端口 8000）→ LLM 摘要 → 终端输出。
- `llm_server.py`（端口 8765）：FastAPI WebSocket `/llm`，收转写文本，调 OpenAI 兼容接口（`config.py` 的 `LLM_API_BASE` / `LLM_API_KEY` / `LLM_MODEL_NAME`）流式生成摘要；`/health` 健康检查。

## 启动命令

```bash
python run.py web        # Web 服务器 → http://localhost:8001
python run.py llm        # LLM 摘要服务（可选，无 LLM 也能转写）
python run.py asr        # FunASR Server（仅终端模式需要，端口 8000）
python run.py client     # 终端麦克风模式
python run.py test <audio.wav>  # 音频文件测试
python run.py all        # 一键启动 asr + llm + web（win32 下各开新控制台）
```

无测试、无 lint、无构建脚本。改动后可用 `python -m py_compile <file>.py` 做语法检查。

## 关键约定与坑

- **音频格式**：16kHz、单声道、16-bit PCM（`SAMPLE_RATE = 16000` 是 FunASR 要求）。int16→float32 统一 `np.int16 → float32 / 32768.0`。
- **标点恢复**：实时推送的 `transcription` 无标点；停止录音后对**全文**用 ct-punc 修正并推送 `transcription_full` 替换（ct-punc 看到完整上下文才不会错误断句——不要在实时音频块上单独加标点，见 git commit `1e4a29e`）。
- **浏览器模式不用 funasr-server**。`config.py` 中 ASR 模型注释已过时（写着 `paraformer-zh-streaming`，实际 `web_server.py` 加载 `paraformer-zh`），改动注释时同步。
- ASR / 标点调用是 CPU 密集操作，`web_server.py` 中必须在 `run_in_executor` 中执行，避免阻塞事件循环。
- LLM 触发：`llm_server.py` 仅在收到 `is_final=true` 时调 LLM，`MAX_HISTORY_SENTENCES = 30` 截断历史。
- 首次启动会从 ModelScope 下载模型（数百 MB ~ 1GB），需联网；缓存在 `~/.cache`（已 gitignore）。
- 前后端 WebSocket 消息类型：`status` / `transcription` / `transcription_full` / `summary` / `summary_done`。改协议需同时改 `web_server.py` 与 `static/index.html`。
- 平台以 Windows 为主；`run.py` 已有 `sys.platform == "win32"` 分支（`CREATE_NEW_CONSOLE`），改启动逻辑时保持跨平台。

## 安全提示

- LLM 配置项（`LLM_API_BASE` / `LLM_API_KEY` / `LLM_MODEL_NAME`）支持同名环境变量覆盖，模板见 `.env.example`；仓库内只保留占位符/空值，**禁止提交任何真实密钥**。
- 发布公开仓库前：用 `git filter-repo --replace-text` 清理历史中已泄露的密钥，并到服务商控制台**轮换（revoke）**该 Key——凡进入过历史/远程的密钥一律视为已泄露。
