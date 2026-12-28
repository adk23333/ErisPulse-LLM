# ErisPulse-LLM

[![PyPI version](https://img.shields.io/pypi/v/ErisPulse-LLM.svg)](https://pypi.org/project/ErisPulse-LLM/)
[![Python versions](https://img.shields.io/pypi/pyversions/ErisPulse-LLM.svg)](https://pypi.org/project/ErisPulse-LLM/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

**English** | [简体中文](README.zh-CN.md)

A unified, async multi-provider LLM infrastructure module for [ErisPulse](https://github.com/ErisPulse/ErisPulse), exposed as `sdk.LLM`. Built directly on [SlimX](https://github.com/slimx-ai/slimx) 1.x with strongly typed native objects and explicit error semantics.

## Highlights

- **One Async API, Five Providers**: Works across OpenAI, Anthropic, Google (Gemini), Ollama, and any OpenAI-compatible endpoint (`oai`) using `provider:model` specs or named aliases.
- **Non-Blocking by Design**: Uses native async providers directly and transparently bridges synchronous providers via worker threads and `asyncio.Queue`.
- **Full SlimX Capabilities**: Streaming, dataclass structured output, multimodal inputs (images, documents, audio), `@tool` loops, multi-model orchestration (`all` / `race` / `compare` / `judge`), and zero-network `inspect()` dry-runs.
- **Explicit Failures & Cancellation**: Never swallows exceptions or returns fallback strings; supports cooperative cancellation via `threading.Event` and clean cancellation on `on_unload`.
- **Native ErisPulse 2.x Module**: Subclasses `BaseModule` with declarative `BaseConfig`, lazy loading (`lazy_load=True`, initialized on first `sdk.LLM` access), and zero strict-mode warnings.

## Installation

Requires Python >= 3.10 and ErisPulse >= 2.10.0 (`slimx >= 1.0.0` is installed automatically):

```bash
epsdk install ErisPulse-LLM
# or
pip install ErisPulse-LLM
```

Once installed, ErisPulse automatically discovers and registers the module as `sdk.LLM`.

## Quickstart

1. Provide at least one provider credential via environment variables or `config/config.toml`:

```bash
export OPENAI_API_KEY="sk-..."
```

2. Call `sdk.LLM` from any async handler in ErisPulse:

```python
from ErisPulse import sdk


async def ask(question: str) -> str:
    result = await sdk.LLM.generate(question)
    return result.text
```

By default, `generate()` uses `openai:gpt-4.1-mini`. Override per call with `model=` — for example `model="anthropic:claude-sonnet-4-5"`, an alias like `model="fast"`, or a local endpoint via `ollama:` / `oai:`.

## Configuration

On first load, ErisPulse generates a `[LLM]` template in `config/config.toml`. You can also configure it interactively with `epsdk config LLM`.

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
api_key = ""          # Empty string falls back to OPENAI_API_KEY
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

**Resolution Precedence**:
- **Model**: `[LLM.aliases]` (supports chained aliases) > per-call `model` > `default_model`
- **Credentials**: alias overrides > `[LLM.providers.<name>]` > SlimX environment variables (`OPENAI_API_KEY`, `ANTHROPIC_API_KEY`, `GOOGLE_API_KEY`/`GEMINI_API_KEY`, `OLLAMA_BASE_URL`, `SLIMX_OAI_BASE_URL`/`SLIMX_OAI_API_KEY`)
- **Arguments**: per-call `**kwargs` > alias defaults > `[LLM.default_args]`

> Use `oai` for OpenAI-compatible servers (vLLM, LM Studio, LiteLLM, etc.; `base_url` is required). `ollama` only requires `base_url`. Changes to `config.toml` hot-reload cleanly without interrupting in-flight requests.

## Usage Examples

### Multi-Turn Chat & Streaming

```python
from ErisPulse import sdk
from ErisPulse_LLM import Message

# Multi-turn messages + alias
res = await sdk.LLM.generate(
    [Message.user("Tell me a one-line joke about Python.")],
    model="fast",
    system="Be concise.",
    temperature=0.3,
)
print(res.text, res.usage.total_tokens)

# Text streaming (use sdk.LLM.stream() for full StreamEvent objects)
async for chunk in sdk.LLM.stream_text("Introduce ErisPulse in three sentences."):
    print(chunk, end="", flush=True)
```

### Structured Output (Dataclass)

```python
from dataclasses import dataclass
from ErisPulse import sdk


@dataclass
class WeatherReport:
    city: str
    temperature_c: float
    condition: str


res = await sdk.LLM.json(
    "Shanghai is sunny and 26°C today.",
    schema=WeatherReport,
    repair=1,
)
report: WeatherReport = res.data
```

### Tool Calling & Multimodal Inputs

```python
from ErisPulse import sdk
from ErisPulse_LLM import image, tool


@tool
def get_weather(city: str) -> str:
    """Return the current weather for a city."""
    return f"{city}: sunny, 26°C"


# Automatic tool loop (use tool_runtime="none" to handle tool calls manually)
res = await sdk.LLM.generate("What's the weather in Shanghai?", tools=[get_weather], tool_runtime="auto")

# Multimodal input (also supports documents and audio)
res = await sdk.LLM.generate("What is in this image?", images=[image("cat.png")])
```

### Disabling or Tuning Reasoning / Thinking

Request-level options follow the same precedence as other arguments (per-call
`**kwargs` > alias presets > `[LLM.default_args]`) and work with every method
that accepts arguments (`generate`, `stream`, `stream_text`, `json`, `parallel`,
`inspect`, `model`):

- `reasoning_effort="none"` — forwarded through SlimX `completion_options`
  (OpenAI / `oai` providers; allowed values are validated by SlimX).
- `extra_body={...}` — raw fields merged into the outgoing request body, for
  provider-specific switches such as `{"enable_thinking": False}`.
- `completion_options={...}` — full SlimX completion-options mapping.

```python
from ErisPulse import sdk

# Disable thinking on reasoning-capable models / Qwen-compatible endpoints
res = await sdk.LLM.generate(
    "Summarize this changelog.",
    reasoning_effort="none",
    extra_body={"enable_thinking": False},
)
```

They can also be set as defaults or alias presets:

```toml
[LLM.default_args]
temperature = 0.7
max_tokens = 1024
reasoning_effort = "none"
extra_body = { enable_thinking = false }
```

### Multi-Model Orchestration & Dry-Run Inspection

```python
from ErisPulse import sdk

# Race mode (also supports all / compare / judge)
best = await sdk.LLM.parallel(
    "Write a tagline for a coffee shop.",
    models=["fast", "local_qwen"],
    mode="race",
)
print(best.text)

# Inspect the exact redacted HTTP request without making a network call
req = sdk.LLM.inspect("hello", model="fast")
print(req.method, req.url, req.payload)
```

## API Overview

All methods live on `sdk.LLM`. Common SlimX types (`Message`, `Result`, `StreamEvent`, `CallRecord`, `image`, `document`, `audio`, `tool`) are re-exported from `ErisPulse_LLM`.

| Method | Returns | Description |
| --- | --- | --- |
| `await generate(prompt, *, model, system, images, documents, audio, tools, tool_runtime, cancel_event, **kwargs)` | `slimx.Result` | Primary inference entry point returning text, usage, tool calls, and trace |
| `async for ev in stream(prompt, ...)` | `AsyncIterator[StreamEvent]` | Full async event stream (`text_delta`, `tool_call`, `done`, `error`) |
| `async for chunk in stream_text(prompt, ...)` | `AsyncIterator[str]` | Convenience wrapper yielding non-empty text deltas |
| `await json(prompt, schema, ...)` | `slimx.Result` | Parses (and optionally repairs) output into a dataclass at `Result.data` |
| `await parallel(prompt, models, *, mode="all", judge=None, ...)` | `slimx.ParallelResult` | Multi-model execution: `all`, `race`, `compare`, or `judge` |
| `inspect(prompt, ...)` | `slimx.InspectedRequest` | Dry-run inspection of the redacted HTTP request (no network I/O) |
| `model(name=None, *, async_mode=True, **overrides)` | `Model` / `AsyncModel` | Factory returning a configured SlimX model with credentials and hooks |
| `await list_models(provider)` | `list[str]` | Lists available models for a provider |
| `describe_provider(provider)` | `dict` | Zero-network capability lookup (native async, tools, vision, etc.) |

**Errors & Cancellation**:
- Raises `LLMNotReadyError` before `on_load` / after `on_unload` and `LLMConfigError` for invalid aliases, unknown providers, or missing credentials (both inherit from `ErisPulse_LLM.errors.LLMError`). Runtime provider failures pass SlimX exceptions through unchanged.
- All async inference methods accept `cancel_event: threading.Event`. Breaking out of a stream or triggering `on_unload` cancels active underlying requests.
- Setting `log_trace = true` logs redacted call traces at `DEBUG` level to `sdk.logger.get_child("LLM")`.

## Development

```bash
uv sync
uv run pytest
uv run ruff check .
uv run ty check
```

## Links

- [GitHub repository](https://github.com/adk23333/ErisPulse-LLM)
- [ErisPulse](https://github.com/ErisPulse/ErisPulse) · [ErisPulse Docs](https://www.erisdev.com/) · [ErisPulse Workbench](https://workbench.erisdev.com/)
- [SlimX](https://github.com/slimx-ai/slimx) · [CHANGELOG.md](CHANGELOG.md)

## License

[MIT](LICENSE) © 2026 SanLiy
