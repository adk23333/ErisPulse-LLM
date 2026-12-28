"""`sdk.LLM` 公开 API 测试：generate / stream / stream_text / json / parallel /
inspect / model / list_models / describe_provider 与未加载异常。

全部用例离线运行：通过 monkeypatch 替换 `ErisPulse_LLM.runtime` 中的
`Model` / `AsyncModel` / 能力探测 / 模型发现，不产生任何真实网络请求。
"""

from __future__ import annotations

import asyncio
import threading
import time
from dataclasses import dataclass

import pytest
from slimx import (
    InspectedRequest,
    Message,
    ParallelResult,
    Result,
    StreamEvent,
    tool,
)
from slimx.errors import RequestCancelled

import ErisPulse_LLM.runtime as runtime_module
from ErisPulse_LLM import Main
from ErisPulse_LLM.config import LLMConfig
from ErisPulse_LLM.errors import LLMConfigError, LLMNotReadyError


class _RecordingLogger:
    def __init__(self):
        self.records: list[tuple[str, str]] = []

    def debug(self, message, *args, **kwargs):
        self.records.append(("debug", str(message)))

    def info(self, message, *args, **kwargs):
        self.records.append(("info", str(message)))

    def warning(self, message, *args, **kwargs):
        self.records.append(("warning", str(message)))

    def error(self, message, *args, **kwargs):
        self.records.append(("error", str(message)))

    def get_child(self, *args, **kwargs):
        return self


class _FakeSDK:
    def __init__(self):
        self.logger = _RecordingLogger()


class _CoreBackend:
    """可编程的 slimx Model/AsyncModel 假后端。"""

    def __init__(self):
        self.sync_instances: list = []
        self.async_instances: list = []
        self.calls: list[dict] = []
        self.stream_events = [
            StreamEvent.text_delta("Hello"),
            StreamEvent.done(),
        ]
        self.call_handler = None
        self.stream_handler = None
        self.json_handler = None
        self.model_cls: type | None = None
        self.async_model_cls: type | None = None


def install_fake_slimx(
    monkeypatch, backend: _CoreBackend, capabilities: dict[str, dict]
) -> None:
    def fake_describe(name, *, async_mode=False):
        if name not in capabilities:
            raise KeyError(f"Unknown provider '{name}'")
        caps = dict(capabilities[name])
        caps.setdefault("name", name)
        # 对齐 slimx 实际行为：async_mode=False 时内置同步变体不暴露原生异步能力
        if not async_mode:
            caps["async_chat"] = False
            caps["async_streaming"] = False
        return caps

    class FakeModel:
        def __init__(self, model, **kwargs):
            self.model = model
            self.kwargs = kwargs
            backend.sync_instances.append(self)

        def __call__(self, prompt, **overrides):
            backend.calls.append(
                {
                    "kind": "sync_call",
                    "model": self.model,
                    "prompt": prompt,
                    "overrides": overrides,
                    "thread_id": threading.get_ident(),
                }
            )
            if backend.call_handler is not None:
                return backend.call_handler(self, prompt, overrides)
            return Result(text=f"sync:{self.model}")

        def stream(self, prompt, **overrides):
            backend.calls.append(
                {
                    "kind": "sync_stream",
                    "model": self.model,
                    "prompt": prompt,
                    "overrides": overrides,
                    "thread_id": threading.get_ident(),
                }
            )
            if backend.stream_handler is not None:
                yield from backend.stream_handler(self, prompt, overrides)
                return
            yield from backend.stream_events

        def inspect(self, prompt, *, stream=False, **overrides):
            backend.calls.append(
                {
                    "kind": "inspect",
                    "model": self.model,
                    "prompt": prompt,
                    "overrides": {**overrides, "stream": stream},
                    "thread_id": threading.get_ident(),
                }
            )
            provider = self.model.split(":", 1)[0]
            return InspectedRequest(
                provider=provider,
                method="POST",
                url=f"https://fake.invalid/{self.model}/chat",
                headers={"Authorization": "Bearer ***"},
                payload={"model": self.model, "stream": stream},
            )

        def json(self, prompt, *, schema, repair=0, **overrides):
            backend.calls.append(
                {
                    "kind": "sync_json",
                    "model": self.model,
                    "prompt": prompt,
                    "schema": schema,
                    "repair": repair,
                    "overrides": overrides,
                    "thread_id": threading.get_ident(),
                }
            )
            if backend.json_handler is not None:
                return backend.json_handler(self, prompt, schema, repair, overrides)
            return Result(text="{}", data=schema())

    class FakeAsyncModel:
        def __init__(self, model, **kwargs):
            self.model = model
            self.kwargs = kwargs
            backend.async_instances.append(self)

        async def __call__(self, prompt, **overrides):
            backend.calls.append(
                {
                    "kind": "async_call",
                    "model": self.model,
                    "prompt": prompt,
                    "overrides": overrides,
                    "thread_id": threading.get_ident(),
                }
            )
            if backend.call_handler is not None:
                outcome = backend.call_handler(self, prompt, overrides)
                if asyncio.iscoroutine(outcome):
                    return await outcome
                return outcome
            return Result(text=f"async:{self.model}")

        async def astream(self, prompt, **overrides):
            backend.calls.append(
                {
                    "kind": "async_stream",
                    "model": self.model,
                    "prompt": prompt,
                    "overrides": overrides,
                    "thread_id": threading.get_ident(),
                }
            )
            if backend.stream_handler is not None:
                for event in backend.stream_handler(self, prompt, overrides):
                    yield event
                return
            for event in backend.stream_events:
                yield event

        async def json(self, prompt, *, schema, repair=0, **overrides):
            backend.calls.append(
                {
                    "kind": "async_json",
                    "model": self.model,
                    "prompt": prompt,
                    "schema": schema,
                    "repair": repair,
                    "overrides": overrides,
                    "thread_id": threading.get_ident(),
                }
            )
            if backend.json_handler is not None:
                outcome = backend.json_handler(self, prompt, schema, repair, overrides)
                if asyncio.iscoroutine(outcome):
                    return await outcome
                return outcome
            return Result(text="{}", data=schema())

    backend.model_cls = FakeModel
    backend.async_model_cls = FakeAsyncModel
    monkeypatch.setattr(runtime_module, "Model", FakeModel)
    monkeypatch.setattr(runtime_module, "AsyncModel", FakeAsyncModel)
    monkeypatch.setattr(runtime_module, "slimx_describe_provider", fake_describe)


_NATIVE_CAPS = {
    "openai": {"async_chat": True, "async_streaming": True},
    "google": {"async_chat": True, "async_streaming": True},
}
_SYNC_CAPS = {
    "openai": {"async_chat": False, "async_streaming": False},
    "google": {"async_chat": False, "async_streaming": False},
}


def _core_config(**overrides) -> LLMConfig:
    params = {
        "default_model": "openai:gpt-default",
        "timeout": 30,
        "retries": 2,
        "log_trace": False,
        "default_args": {"temperature": 0.7, "max_tokens": 1024},
        "providers": {
            "openai": {"api_key": "sk-openai"},
            "google": {"api_key": "g-key"},
        },
        "aliases": {
            "fast": {
                "model": "google:gemini-flash",
                "temperature": 0.2,
                "max_tokens": 512,
            },
            "alt": {"model": "openai:gpt-alt", "temperature": 0.4},
        },
    }
    params.update(overrides)
    return LLMConfig(**params)


async def _ready_main(
    monkeypatch,
    *,
    backend: _CoreBackend | None = None,
    caps: dict[str, dict] = _NATIVE_CAPS,
    config: LLMConfig | None = None,
):
    backend = backend or _CoreBackend()
    install_fake_slimx(monkeypatch, backend, caps)
    main = Main(_FakeSDK())
    monkeypatch.setattr(
        Main, "_load_config", lambda self: config or _core_config()
    )
    await main.on_load({"module_name": "LLM"})
    return main, backend


# ------------------------- 未加载 / 生命周期 -------------------------


@pytest.mark.asyncio
async def test_apis_raise_not_ready_before_load():
    main = Main(_FakeSDK())

    with pytest.raises(LLMNotReadyError):
        await main.generate("hi")
    with pytest.raises(LLMNotReadyError):
        await main.stream("hi").__anext__()
    with pytest.raises(LLMNotReadyError):
        await main.stream_text("hi").__anext__()
    with pytest.raises(LLMNotReadyError):
        await main.json("hi", Answer)
    with pytest.raises(LLMNotReadyError):
        await main.parallel("hi", ["fast"])
    with pytest.raises(LLMNotReadyError):
        main.inspect("hi")
    with pytest.raises(LLMNotReadyError):
        main.model("fast")
    with pytest.raises(LLMNotReadyError):
        await main.list_models("openai")
    with pytest.raises(LLMNotReadyError):
        main.describe_provider("openai")

    # 未加载时卸载同样安全
    await main.on_unload({"module_name": "LLM"})
    with pytest.raises(LLMNotReadyError):
        main.inspect("hi")


@pytest.mark.asyncio
async def test_on_unload_shuts_down_runtime_and_blocks_calls(monkeypatch):
    main, backend = await _ready_main(monkeypatch)
    await main.generate("hi")

    runtime = main._runtime
    assert runtime is not None
    assert runtime._models

    await main.on_unload({"module_name": "LLM"})

    assert main._runtime is None
    assert runtime._models == {}
    assert runtime._capabilities == {}
    with pytest.raises(LLMNotReadyError):
        await main.generate("hi")
    with pytest.raises(LLMNotReadyError):
        main.inspect("hi")


@pytest.mark.asyncio
async def test_on_unload_cancels_active_requests(monkeypatch):
    backend = _CoreBackend()
    started = threading.Event()
    observed: dict = {}

    def handler(model, prompt, overrides):
        event = overrides["cancel_event"]
        observed["event"] = event
        started.set()
        deadline = time.monotonic() + 5
        while not event.is_set() and time.monotonic() < deadline:
            time.sleep(0.01)
        if event.is_set():
            raise RequestCancelled(dispatched=False)
        return Result(text="late")

    backend.call_handler = handler
    main, backend = await _ready_main(
        monkeypatch, backend=backend, caps=_SYNC_CAPS
    )

    external = threading.Event()
    task = asyncio.create_task(main.generate("hi", cancel_event=external))
    await asyncio.to_thread(started.wait, 2)

    runtime = main._runtime
    assert runtime is not None
    assert external in runtime._active_cancels
    assert runtime._models

    await main.on_unload({"module_name": "LLM"})

    assert external.is_set()
    assert runtime._active_cancels == set()
    assert runtime._models == {}
    assert runtime._capabilities == {}
    assert main._runtime is None
    with pytest.raises(RequestCancelled):
        await task


@pytest.mark.asyncio
async def test_on_config_update_applies_new_config(monkeypatch):
    main, backend = await _ready_main(monkeypatch)
    await main.generate("hi")
    assert backend.async_instances[-1].model == "openai:gpt-default"

    new_config = _core_config(
        default_model="openai:gpt-new",
        log_trace=True,
        aliases={},
    )
    main.on_config_update(None, new_config)

    await main.generate("hi again")
    assert backend.async_instances[-1].model == "openai:gpt-new"
    assert backend.async_instances[-1].kwargs["hooks"] is not None

    # new_config 为 None 时不产生副作用
    main.on_config_update(None, None)
    await main.generate("hi third")
    assert backend.async_instances[-1].model == "openai:gpt-new"


# ------------------------- generate -------------------------


@pytest.mark.asyncio
async def test_generate_resolves_alias_and_merges_params(monkeypatch):
    main, backend = await _ready_main(monkeypatch)

    result = await main.generate("hello")
    assert isinstance(result, Result)
    assert result.text == "async:openai:gpt-default"
    assert backend.async_instances[-1].model == "openai:gpt-default"
    call = backend.calls[-1]
    assert call["kind"] == "async_call"
    assert call["overrides"]["temperature"] == 0.7
    assert call["overrides"]["max_tokens"] == 1024
    assert isinstance(call["overrides"]["cancel_event"], threading.Event)

    result = await main.generate(
        "hello", model="fast", system="SYS", temperature=0.9, max_tokens=100
    )
    assert result.text == "async:google:gemini-flash"
    assert backend.async_instances[-1].model == "google:gemini-flash"
    call = backend.calls[-1]
    assert call["overrides"]["temperature"] == 0.9
    assert call["overrides"]["max_tokens"] == 100
    assert [(m.role, m.content) for m in call["prompt"]] == [
        ("system", "SYS"),
        ("user", "hello"),
    ]

    with pytest.raises(LLMConfigError):
        await main.generate("hello", model="missing-alias")


@pytest.mark.asyncio
async def test_generate_accepts_message_sequence(monkeypatch):
    main, backend = await _ready_main(monkeypatch)

    messages = [Message.system("S"), Message.user("u1")]
    await main.generate(messages, system="IGNORED")
    prompt = backend.calls[-1]["prompt"]
    assert [(m.role, m.content) for m in prompt] == [
        ("system", "S"),
        ("user", "u1"),
    ]


@pytest.mark.asyncio
async def test_generate_passes_tools(monkeypatch):
    @tool
    def add(a: int, b: int) -> int:
        """Add two numbers."""
        return a + b

    main, backend = await _ready_main(monkeypatch)
    result = await main.generate("sum 1 and 2", tools=[add])

    assert result.text == "async:openai:gpt-default"
    instance = backend.async_instances[-1]
    assert instance.kwargs["tool_runtime"] == "auto"
    assert len(instance.kwargs["tools"]) == 1
    assert instance.kwargs["tools"][0].name == "add"


@pytest.mark.asyncio
async def test_generate_wraps_multimodal_sources(monkeypatch):
    main, backend = await _ready_main(monkeypatch)

    png = b"\x89PNG\r\n\x1a\n" + b"\x00" * 8
    await main.generate(
        "describe",
        images=[png],
        documents=[b"%PDF-1.4"],
        audio=[b"OggS"],
    )

    prompt = backend.calls[-1]["prompt"]
    parts = prompt[0].parts
    part_types = {type(part).__name__ for part in parts}
    assert {"ImagePart", "DocumentPart", "AudioPart"} <= part_types


@pytest.mark.asyncio
async def test_generate_sync_provider_bridge(monkeypatch):
    backend = _CoreBackend()
    main, backend = await _ready_main(
        monkeypatch, backend=backend, caps=_SYNC_CAPS
    )
    main_thread = threading.get_ident()

    result = await main.generate("hi")

    assert result.text == "sync:openai:gpt-default"
    assert backend.async_instances == []
    assert len(backend.sync_instances) == 1
    assert backend.calls[-1]["thread_id"] != main_thread


# ------------------------- stream / stream_text -------------------------


@pytest.mark.asyncio
async def test_stream_yields_stream_events(monkeypatch):
    backend = _CoreBackend()
    backend.stream_events = [
        StreamEvent.text_delta("Hello"),
        StreamEvent.text_delta(""),
        StreamEvent.text_delta("world"),
        StreamEvent.done(),
    ]
    main, backend = await _ready_main(monkeypatch, backend=backend)

    events = [
        event async for event in main.stream("hi", model="fast", temperature=0.1)
    ]

    assert [event.type for event in events] == [
        "text_delta",
        "text_delta",
        "text_delta",
        "done",
    ]
    assert backend.calls[-1]["kind"] == "async_stream"
    assert backend.calls[-1]["overrides"]["temperature"] == 0.1


@pytest.mark.asyncio
async def test_stream_text_skips_empty_deltas(monkeypatch):
    backend = _CoreBackend()
    backend.stream_events = [
        StreamEvent.text_delta("Hello"),
        StreamEvent.text_delta(""),
        StreamEvent.text_delta("world"),
        StreamEvent.done(),
    ]
    main, backend = await _ready_main(monkeypatch, backend=backend)

    chunks = [chunk async for chunk in main.stream_text("hi", model="fast")]

    assert chunks == ["Hello", "world"]


# ------------------------- json -------------------------


@dataclass
class Answer:
    name: str
    score: int


@pytest.mark.asyncio
async def test_json_returns_parsed_dataclass(monkeypatch):
    backend = _CoreBackend()

    def json_handler(model, prompt, schema, repair, overrides):
        return Result(
            text='{"name": "abc", "score": 7}',
            data=schema(name="abc", score=7),
        )

    backend.json_handler = json_handler
    main, backend = await _ready_main(monkeypatch, backend=backend)

    result = await main.json("question", Answer, model="fast", repair=1)

    assert isinstance(result, Result)
    assert isinstance(result.data, Answer)
    assert result.data == Answer(name="abc", score=7)
    call = backend.calls[-1]
    assert call["kind"] == "async_json"
    assert call["schema"] is Answer
    assert call["repair"] == 1
    assert call["overrides"]["temperature"] == 0.2


@pytest.mark.asyncio
async def test_json_sync_provider_bridge(monkeypatch):
    backend = _CoreBackend()

    def json_handler(model, prompt, schema, repair, overrides):
        return Result(text="{}", data=schema(name="sync", score=1))

    backend.json_handler = json_handler
    main, backend = await _ready_main(
        monkeypatch, backend=backend, caps=_SYNC_CAPS
    )
    main_thread = threading.get_ident()

    result = await main.json("question", Answer)

    assert result.data == Answer(name="sync", score=1)
    call = backend.calls[-1]
    assert call["kind"] == "sync_json"
    assert call["thread_id"] != main_thread


# ------------------------- parallel -------------------------


@pytest.mark.asyncio
async def test_parallel_all_expands_aliases_and_collects_results(monkeypatch):
    main, backend = await _ready_main(monkeypatch)

    result = await main.parallel("hi", ["fast", "openai:gpt-b"])

    assert isinstance(result, ParallelResult)
    assert result.text is None
    assert result.winner is None
    assert [item.model for item in result.results] == ["fast", "openai:gpt-b"]
    assert all(item.ok for item in result.results)
    assert result.results[0].provider == "google"
    assert result.results[0].result.text == "async:google:gemini-flash"
    assert result.results[1].result.text == "async:openai:gpt-b"
    assert result.errors == []

    trace = result.trace
    assert trace["mode"] == "all"
    assert trace["models"] == ["fast", "openai:gpt-b"]
    assert trace["model_count"] == 2
    assert trace["ok_count"] == 2
    assert trace["error_count"] == 0

    instantiated = {instance.model for instance in backend.async_instances}
    assert instantiated == {"google:gemini-flash", "openai:gpt-b"}


@pytest.mark.asyncio
async def test_parallel_all_surfaces_candidate_errors(monkeypatch):
    backend = _CoreBackend()

    def handler(model, prompt, overrides):
        if model.model == "openai:gpt-bad":
            raise RuntimeError("boom")
        return Result(text=f"answer:{model.model}")

    backend.call_handler = handler
    main, backend = await _ready_main(monkeypatch, backend=backend)

    result = await main.parallel("hi", ["fast", "openai:gpt-bad"])

    assert [item.ok for item in result.results] == [True, False]
    assert len(result.errors) == 1
    failed = result.errors[0]
    assert failed.model == "openai:gpt-bad"
    assert failed.error is not None
    assert "RuntimeError: boom" in failed.error
    assert result.trace["ok_count"] == 1
    assert result.trace["error_count"] == 1


@pytest.mark.asyncio
async def test_parallel_compare_builds_side_by_side(monkeypatch):
    main, backend = await _ready_main(monkeypatch)

    result = await main.parallel("hi", ["fast", "openai:gpt-b"], mode="compare")

    assert result.trace["mode"] == "compare"
    assert result.winner is None
    assert result.text is not None
    assert "### fast" in result.text
    assert "### openai:gpt-b" in result.text
    assert "async:google:gemini-flash" in result.text
    assert "async:openai:gpt-b" in result.text


@pytest.mark.asyncio
async def test_parallel_validates_arguments_and_aliases(monkeypatch):
    main, backend = await _ready_main(monkeypatch)

    with pytest.raises(ValueError):
        await main.parallel("hi", [])
    with pytest.raises(ValueError):
        await main.parallel("hi", ["fast"], mode="bogus")
    with pytest.raises(ValueError):
        await main.parallel("hi", ["fast"], mode="judge")
    with pytest.raises(LLMConfigError):
        await main.parallel("hi", ["fast", "missing-alias"])

    assert backend.async_instances == []
    assert backend.calls == []


@pytest.mark.asyncio
async def test_parallel_race_returns_first_success(monkeypatch):
    backend = _CoreBackend()
    observed: dict = {}

    def handler(model, prompt, overrides):
        event = overrides["cancel_event"]
        if model.model == "openai:slow":
            observed["slow_event"] = event
            deadline = time.monotonic() + 2
            while time.monotonic() < deadline and not event.is_set():
                time.sleep(0.01)
            return Result(text="slow")
        return Result(text=f"fast:{model.model}")

    backend.call_handler = handler
    main, backend = await _ready_main(
        monkeypatch, backend=backend, caps=_SYNC_CAPS
    )

    result = await main.parallel(
        "q", ["openai:slow", "openai:fast"], mode="race"
    )

    assert result.winner is not None
    assert result.winner.model == "openai:fast"
    assert result.text == "fast:openai:fast"
    assert result.trace["mode"] == "race"
    assert observed["slow_event"].is_set()
    assert main._runtime._active_cancels == set()


@pytest.mark.asyncio
async def test_parallel_judge_uses_judge_model(monkeypatch):
    backend = _CoreBackend()

    def handler(model, prompt, overrides):
        if model.model == "openai:gpt-judge":
            return Result(text="judge-picked")
        return Result(text=f"cand:{model.model}")

    backend.call_handler = handler
    main, backend = await _ready_main(monkeypatch, backend=backend)

    result = await main.parallel(
        "q",
        ["fast", "openai:gpt-b"],
        mode="judge",
        judge="openai:gpt-judge",
    )

    assert result.text == "judge-picked"
    assert result.winner is not None
    assert result.winner.model == "openai:gpt-judge"
    assert result.winner.ok
    assert result.winner.result.text == "judge-picked"
    assert len(result.results) == 2
    assert all(item.ok for item in result.results)
    assert result.trace["mode"] == "judge"
    assert result.trace["judge"] == "openai:gpt-judge"
    assert "judge_cancelled" not in result.trace

    judge_prompt = backend.calls[-1]["prompt"]
    judge_text = "\n".join(message.content for message in judge_prompt)
    assert "q" in judge_text
    assert "cand:google:gemini-flash" in judge_text
    assert "cand:openai:gpt-b" in judge_text


@pytest.mark.asyncio
async def test_parallel_judge_alias_expands(monkeypatch):
    backend = _CoreBackend()

    def handler(model, prompt, overrides):
        if model.model == "openai:gpt-alt":
            return Result(text="judge:alias")
        return Result(text=f"cand:{model.model}")

    backend.call_handler = handler
    main, backend = await _ready_main(monkeypatch, backend=backend)

    result = await main.parallel("q", ["fast"], mode="judge", judge="alt")

    assert result.winner is not None
    assert result.winner.model == "alt"
    assert result.winner.provider == "openai"
    assert result.text == "judge:alias"
    assert result.trace["judge"] == "alt"
    assert "openai:gpt-alt" in {
        instance.model for instance in backend.async_instances
    }


# ------------------------- inspect / model / 发现 -------------------------


@pytest.mark.asyncio
async def test_inspect_delegates_without_registering_cancel(monkeypatch):
    main, backend = await _ready_main(monkeypatch)

    inspected = main.inspect(
        "hello", model="fast", system="SYS", temperature=0.9
    )

    assert isinstance(inspected, InspectedRequest)
    assert inspected.url.endswith("/google:gemini-flash/chat")
    assert inspected.method == "POST"
    assert backend.async_instances == []
    assert len(backend.sync_instances) == 1
    call = backend.calls[-1]
    assert call["kind"] == "inspect"
    assert call["overrides"]["temperature"] == 0.9
    assert call["overrides"]["max_tokens"] == 512
    assert call["overrides"]["stream"] is False
    assert [(m.role, m.content) for m in call["prompt"]] == [
        ("system", "SYS"),
        ("user", "hello"),
    ]
    assert main._runtime._active_cancels == set()


@pytest.mark.asyncio
async def test_model_list_models_and_describe_provider(monkeypatch):
    list_calls: list[dict] = []

    def fake_list_models(provider, **kwargs):
        list_calls.append(
            {
                "provider": provider,
                "kwargs": kwargs,
                "thread_id": threading.get_ident(),
            }
        )
        return ["m1", "m2"]

    monkeypatch.setattr(runtime_module, "slimx_list_models", fake_list_models)
    main, backend = await _ready_main(monkeypatch)

    async_model = main.model("fast")
    async_cls = backend.async_model_cls
    assert async_cls is not None
    assert isinstance(async_model, async_cls)
    assert async_model.model == "google:gemini-flash"
    assert async_model.kwargs["temperature"] == 0.2
    assert async_model.kwargs["max_tokens"] == 512

    sync_model = main.model("fast", async_mode=False, temperature=0.5)
    sync_cls = backend.model_cls
    assert sync_cls is not None
    assert isinstance(sync_model, sync_cls)
    assert sync_model.model == "google:gemini-flash"
    assert sync_model.kwargs["temperature"] == 0.5

    main_thread = threading.get_ident()
    models = await main.list_models("openai")
    assert models == ["m1", "m2"]
    assert list_calls[-1]["provider"] == "openai"
    assert list_calls[-1]["kwargs"].get("api_key") == "sk-openai"
    assert list_calls[-1]["thread_id"] != main_thread

    described = main.describe_provider("google")
    assert described["name"] == "google"
    assert described["async_chat"] is True

    with pytest.raises(LLMConfigError):
        main.describe_provider("definitely-unknown")
