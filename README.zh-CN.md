# ErisPulse-LLM

[![PyPI version](https://img.shields.io/pypi/v/ErisPulse-LLM.svg)](https://pypi.org/project/ErisPulse-LLM/)
[![Python versions](https://img.shields.io/pypi/pyversions/ErisPulse-LLM.svg)](https://pypi.org/project/ErisPulse-LLM/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

[English](README.md) | **简体中文**

基于 [SlimX](https://github.com/slimx-ai/slimx) 1.x 构建的 [ErisPulse](https://github.com/ErisPulse/ErisPulse) 多厂商 LLM 基础设施模块，通过 `sdk.LLM` 为所有机器人插件提供统一的强类型异步接口。

## 核心特性

- **一套异步 API，多厂商通用**：统一支持 OpenAI、Anthropic、Google（Gemini）、Ollama 及任意 OpenAI 兼容端点（`oai`），按 `provider:model` 或配置别名随时切换。
- **永不阻塞事件循环**：原生异步 Provider 直接调用，同步 Provider 自动通过工作线程与 `asyncio.Queue` 桥接。
- **SlimX 一等能力**：开箱即用支持流式输出、Dataclass 结构化输出、多模态（图/文档/音频）、`@tool` 工具循环、多模型并行（`all` / `race` / `compare` / `judge`）与零网络开销的 `inspect()` 调试。
- **显式失败与协作取消**：不静默吞异常、不返回兜底文案；支持 `threading.Event` 主动取消与 `on_unload` 热重载清理。
- **ErisPulse 2.x 原生合规**：继承 `BaseModule` 与声明式 `BaseConfig`，懒加载（`lazy_load=True`，首次访问 `sdk.LLM` 时初始化），严格模式零告警。

## 安装

需要 Python >= 3.10 与 ErisPulse >= 2.10.0（自动安装 `slimx >= 1.0.0`）：

```bash
epsdk install ErisPulse-LLM
# 或
pip install ErisPulse-LLM
```

安装后，ErisPulse 会自动将其注册为 `sdk.LLM`，在任意模块中直接调用即可。

## 快速开始

1. 配置至少一个 Provider 凭据（环境变量或 `config/config.toml` 均可）：

```bash
export OPENAI_API_KEY="sk-..."
```

2. 在 ErisPulse 异步逻辑中调用：

```python
from ErisPulse import sdk


async def ask(question: str) -> str:
    result = await sdk.LLM.generate(question)
    return result.text
```

默认使用 `openai:gpt-4.1-mini`，单次调用可通过 `model=` 随时切换（如 `model="anthropic:claude-sonnet-4-5"`、别名 `model="fast"` 或 `model="ollama:llama3.2:3b"`）。

## 配置

首次加载时会在 `config/config.toml` 生成 `[LLM]` 配置模板，也可运行 `epsdk config LLM` 打开交互式向导。

```toml
[LLM]
default_model = "openai:gpt-4.1-mini"
timeout = 60
retries = 2
log_trace = false

[LLM.default_args]
temperature = 0.7
max_tokens = 1024

[LLM.providers.openai]
api_key = ""          # 留空自动回退到 OPENAI_API_KEY
base_url = ""

[LLM.providers.anthropic]
api_key = ""

[LLM.providers.google]
api_key = ""

[LLM.providers.ollama]
base_url = "http://localhost:11434"

[LLM.providers.oai]
api_key = "EMPTY"
base_url = "http://localhost:8000/v1"

[LLM.aliases.fast]
model = "google:gemini-3.5-flash"
temperature = 0.2

[LLM.aliases.local_qwen]
model = "oai:Qwen/Qwen2.5-7B-Instruct"
base_url = "http://localhost:8000/v1"
api_key = "EMPTY"
timeout = 120
```

**优先级规则**：
- **模型**：`[LLM.aliases]` 别名（支持链式展开）> 调用参数 `model` > `default_model`
- **凭据**：别名覆盖 > `[LLM.providers.<name>]` > SlimX 环境变量（`OPENAI_API_KEY`、`ANTHROPIC_API_KEY`、`GOOGLE_API_KEY`/`GEMINI_API_KEY`、`OLLAMA_BASE_URL`、`SLIMX_OAI_BASE_URL`/`SLIMX_OAI_API_KEY`）
- **参数**：单次 `**kwargs` > 别名预设 > `[LLM.default_args]`

> `oai` 适用于 vLLM、LM Studio、LiteLLM 等 OpenAI 兼容服务，必须配置 `base_url`；`ollama` 仅需 `base_url`。`config.toml` 修改后支持热重载（在途请求不受影响）。

## 常用示例

### 对话、多轮上下文与流式输出

```python
from ErisPulse import sdk
from ErisPulse_LLM import Message

# 多轮对话 + 别名
res = await sdk.LLM.generate(
    [Message.user("讲一个关于 Python 的一句话冷笑话。")],
    model="fast",
    system="你是一个简洁的助手。",
    temperature=0.3,
)
print(res.text, res.usage.total_tokens)

# 流式文本输出（完整事件流请使用 sdk.LLM.stream()）
async for chunk in sdk.LLM.stream_text("用三句话介绍 ErisPulse。"):
    print(chunk, end="", flush=True)
```

### 结构化输出（Dataclass）

```python
from dataclasses import dataclass
from ErisPulse import sdk


@dataclass
class WeatherReport:
    city: str
    temperature_c: float
    condition: str


res = await sdk.LLM.json(
    "上海今天晴，26度。",
    schema=WeatherReport,
    repair=1,
)
report: WeatherReport = res.data
```

### 工具调用与多模态

```python
from ErisPulse import sdk
from ErisPulse_LLM import image, tool


@tool
def get_weather(city: str) -> str:
    """查询指定城市天气。"""
    return f"{city}：晴，26°C"


# 自动工具循环（手动处理工具调用请传 tool_runtime="none"）
res = await sdk.LLM.generate("上海现在天气如何？", tools=[get_weather], tool_runtime="auto")

# 多模态输入（同时支持 documents / audio）
res = await sdk.LLM.generate("这张图里有什么？", images=[image("cat.png")])
```

### 关闭或调整思考模式（Reasoning）

请求级参数与其他参数按同一优先级合并（单次 `**kwargs` > 别名预设 >
`[LLM.default_args]`），对所有接受参数的方法生效（`generate`、`stream`、
`stream_text`、`json`、`parallel`、`inspect`、`model`）：

- `reasoning_effort="none"`：经 SlimX `completion_options` 透传（OpenAI / `oai`
  Provider，合法取值由 SlimX 校验）。
- `extra_body={...}`：原样并入请求体的扩展字段，适配 Provider 专属开关
  （如 `{"enable_thinking": False}`）。
- `completion_options={...}`：完整的 SlimX completion options 映射。

```python
from ErisPulse import sdk

# 在可推理模型 / Qwen 兼容端点上关闭思考
res = await sdk.LLM.generate(
    "总结这份更新日志。",
    reasoning_effort="none",
    extra_body={"enable_thinking": False},
)
```

也可以写入默认参数或别名预设：

```toml
[LLM.default_args]
temperature = 0.7
max_tokens = 1024
reasoning_effort = "none"
extra_body = { enable_thinking = false }
```

### 多模型并行与 Dry-Run 调试

```python
from ErisPulse import sdk

# 竞速模式（同时支持 all / compare / judge）
best = await sdk.LLM.parallel(
    "为咖啡店写一句标语。",
    models=["fast", "local_qwen"],
    mode="race",
)
print(best.text)

# 零网络开销检视实际请求（敏感 Header 自动脱敏）
req = sdk.LLM.inspect("hello", model="fast")
print(req.method, req.url, req.payload)
```

## API 速览

所有方法挂载于 `sdk.LLM`；常用 SlimX 类型（`Message`、`Result`、`StreamEvent`、`CallRecord`、`image`、`document`、`audio`、`tool`）可从 `ErisPulse_LLM` 直接导入。

| 方法 | 返回值 | 说明 |
| --- | --- | --- |
| `await generate(prompt, *, model, system, images, documents, audio, tools, tool_runtime, cancel_event, **kwargs)` | `slimx.Result` | 单次推理主入口，返回完整文本、用量、工具调用与追踪信息 |
| `async for ev in stream(prompt, ...)` | `AsyncIterator[StreamEvent]` | 完整事件流（`text_delta`、`tool_call`、`done`、`error`） |
| `async for chunk in stream_text(prompt, ...)` | `AsyncIterator[str]` | 仅产出非空文本增量的流式包装 |
| `await json(prompt, schema, ...)` | `slimx.Result` | 解析（并可选自动修复）为 dataclass，结果位于 `Result.data` |
| `await parallel(prompt, models, *, mode="all", judge=None, ...)` | `slimx.ParallelResult` | 多模型并发：`all` / `race` / `compare` / `judge` |
| `inspect(prompt, ...)` | `slimx.InspectedRequest` | Dry-run 检视脱敏后的 HTTP 请求，不发起网络调用 |
| `model(name=None, *, async_mode=True, **overrides)` | `Model` / `AsyncModel` | 获取已注入配置与日志 hooks 的 SlimX 模型实例 |
| `await list_models(provider)` | `list[str]` | 获取指定 Provider 可用模型列表 |
| `describe_provider(provider)` | `dict` | 零网络开销查询 Provider 能力矩阵（含原生异步与多模态支持） |

**错误处理与取消**：
- 模块未就绪或配置异常分别抛出 `LLMNotReadyError` 与 `LLMConfigError`（均继承自 `ErisPulse_LLM.errors.LLMError`）；Provider 阶段异常（超时、鉴权、限流、`RequestCancelled` 等）原样透传 SlimX 异常。
- 所有异步推理接口均支持传入 `cancel_event: threading.Event`；提前退出流式迭代或触发模块 `on_unload` 时会自动取消底层请求。
- 开启 `log_trace = true` 后，将在 `DEBUG` 级别向 `sdk.logger.get_child("LLM")` 输出脱敏调用追踪。

## 本地开发

```bash
uv sync
uv run pytest
uv run ruff check .
uv run ty check
```

## 相关链接

- [GitHub 仓库](https://github.com/adk23333/ErisPulse-LLM)
- [ErisPulse](https://github.com/ErisPulse/ErisPulse) · [ErisPulse 文档](https://www.erisdev.com/) · [ErisPulse Workbench](https://workbench.erisdev.com/)
- [SlimX](https://github.com/slimx-ai/slimx) · [CHANGELOG.md](CHANGELOG.md)

## 许可证

[MIT](LICENSE) © 2026 SanLiy
