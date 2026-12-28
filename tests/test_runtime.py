"""运行时桥接测试：原生异步 / 线程桥接、流式取消、on_unload 清理与缓存。"""

from __future__ import annotations

import asyncio
import threading
import time
from collections.abc import AsyncGenerator
from typing import cast

import pytest
from slimx import InspectedRequest, Message, Result, StreamEvent, Usage
from slimx.errors import RequestCancelled

import ErisPulse_LLM.runtime as runtime_module
from ErisPulse_LLM.config import LLMConfig
from ErisPulse_LLM.errors import LLMConfigError
from ErisPulse_LLM.runtime import LLMRuntime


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


class _FakeBackend:
    """可编程的 slimx Model/AsyncModel 假后端。"""

    def __init__(self):
        self.sync_instances: list = []
        self.async_instances: list = []
        self.calls: list[dict] = []
        self.capabilities: dict[str, dict] = {}
        self.stream_events = [
            StreamEvent.text_delta("Hello, "),
            StreamEvent.text_delta("world!"),
            StreamEvent.done(),
        ]
        self.call_handler = None
        self.stream_handler = None
        self.json_handler = None
        self.model_cls: type | None = None
        self.async_model_cls: type | None = None


def install_fake_slimx(
    monkeypatch, backend: _FakeBackend, capabilities: dict[str, dict]
) -> None:
    """把 ErisPulse_LLM.runtime 依赖的 slimx 符号替换为假实现。"""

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
            thread_id = threading.get_ident()
            backend.calls.append(
                {
                    "kind": "sync_call",
                    "model": self.model,
                    "prompt": prompt,
                    "overrides": overrides,
                    "thread_id": thread_id,
                }
            )
            if backend.call_handler is not None:
                return backend.call_handler(self, prompt, overrides, thread_id)
            return Result(text=f"sync:{self.model}")

        def stream(self, prompt, **overrides):
            thread_id = threading.get_ident()
            backend.calls.append(
                {
                    "kind": "sync_stream",
                    "model": self.model,
                    "prompt": prompt,
                    "overrides": overrides,
                    "thread_id": thread_id,
                }
            )
            if backend.stream_handler is not None:
                yield from backend.stream_handler(self, prompt, overrides, thread_id)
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
            return Result(text='{"name": "x"}', data=schema())

    class FakeAsyncModel:
        def __init__(self, model, **kwargs):
            self.model = model
            self.kwargs = kwargs
            backend.async_instances.append(self)

        async def __call__(self, prompt, **overrides):
            thread_id = threading.get_ident()
            backend.calls.append(
                {
                    "kind": "async_call",
                    "model": self.model,
                    "prompt": prompt,
                    "overrides": overrides,
                    "thread_id": thread_id,
                }
            )
            if backend.call_handler is not None:
                outcome = backend.call_handler(self, prompt, overrides, thread_id)
                if asyncio.iscoroutine(outcome):
                    return await outcome
                return outcome
            return Result(text=f"async:{self.model}")

        async def astream(self, prompt, **overrides):
            thread_id = threading.get_ident()
            backend.calls.append(
                {
                    "kind": "async_stream",
                    "model": self.model,
                    "prompt": prompt,
                    "overrides": overrides,
                    "thread_id": thread_id,
                }
            )
            if backend.stream_handler is not None:
                for event in backend.stream_handler(self, prompt, overrides, thread_id):
                    yield event
                return
            for event in backend.stream_events:
                yield event

        async def json(self, prompt, *, schema, repair=0, **overrides):
            thread_id = threading.get_ident()
            backend.calls.append(
                {
                    "kind": "async_json",
                    "model": self.model,
                    "prompt": prompt,
                    "schema": schema,
                    "repair": repair,
                    "overrides": overrides,
                    "thread_id": thread_id,
                }
            )
            if backend.json_handler is not None:
                outcome = backend.json_handler(self, prompt, schema, repair, overrides)
                if asyncio.iscoroutine(outcome):
                    return await outcome
                return outcome
            return Result(text='{"name": "x"}', data=schema())

    backend.model_cls = FakeModel
    backend.async_model_cls = FakeAsyncModel
    monkeypatch.setattr(runtime_module, "Model", FakeModel)
    monkeypatch.setattr(runtime_module, "AsyncModel", FakeAsyncModel)
    monkeypatch.setattr(runtime_module, "slimx_describe_provider", fake_describe)


def _config(**overrides) -> LLMConfig:
    params = {
        "default_model": "openai:gpt-test",
        "timeout": 42,
        "retries": 3,
        "log_trace": False,
        "default_args": {"temperature": 0.7, "max_tokens": 1024},
        "providers": {"openai": {"api_key": "sk-test"}},
        "aliases": {
            "fast": {"model": "openai:gpt-fast", "temperature": 0.2, "timeout": 7},
            "alt": {
                "model": "openai:gpt-alt",
                "temperature": 0.3,
                "max_tokens": 256,
                "timeout": 9,
            },
        },
    }
    params.update(overrides)
    return LLMConfig(**params)


# ------------------------- 非流式：原生异步 / 线程桥接 -------------------------


@pytest.mark.asyncio
async def test_generate_uses_native_async_path(monkeypatch):
    backend = _FakeBackend()
    install_fake_slimx(
        monkeypatch,
        backend,
        {"openai": {"async_chat": True, "async_streaming": True}},
    )
    runtime = LLMRuntime(config=_config(), logger=_RecordingLogger())

    result = await runtime.generate("hi")

    assert isinstance(result, Result)
    assert result.text == "async:openai:gpt-test"
    assert backend.sync_instances == []
    assert len(backend.async_instances) == 1

    instance = backend.async_instances[0]
    assert instance.model == "openai:gpt-test"
    assert instance.kwargs["provider_kwargs"] == {"api_key": "sk-test"}
    assert instance.kwargs["timeout"] == 42
    assert instance.kwargs["retries"] == 3
    assert instance.kwargs["hooks"] is None
    assert instance.kwargs["tool_runtime"] == "auto"
    assert "tools" not in instance.kwargs

    call = backend.calls[-1]
    assert call["kind"] == "async_call"
    assert call["overrides"]["temperature"] == 0.7
    assert call["overrides"]["max_tokens"] == 1024
    assert isinstance(call["overrides"]["cancel_event"], threading.Event)
    prompt = call["prompt"]
    assert isinstance(prompt, list)
    assert all(isinstance(m, Message) for m in prompt)
    assert [(m.role, m.content) for m in prompt] == [("user", "hi")]
    assert runtime._active_cancels == set()


@pytest.mark.asyncio
async def test_generate_alias_system_and_external_cancel(monkeypatch):
    backend = _FakeBackend()
    install_fake_slimx(
        monkeypatch,
        backend,
        {"openai": {"async_chat": True, "async_streaming": True}},
    )
    runtime = LLMRuntime(config=_config(), logger=_RecordingLogger())

    external = threading.Event()
    await runtime.generate("hi", model="fast", system="SYS", cancel_event=external)

    instance = backend.async_instances[0]
    assert instance.model == "openai:gpt-fast"
    assert instance.kwargs["timeout"] == 7
    call = backend.calls[-1]
    assert call["overrides"]["temperature"] == 0.2
    assert call["overrides"]["cancel_event"] is external
    assert [(m.role, m.content) for m in call["prompt"]] == [
        ("system", "SYS"),
        ("user", "hi"),
    ]
    assert runtime._active_cancels == set()

    # 首条已是 system 消息时不再前置
    await runtime.generate(
        [Message.system("ORIG"), Message.user("u")], system="OVERRIDE"
    )
    prompt = backend.calls[-1]["prompt"]
    assert [(m.role, m.content) for m in prompt] == [
        ("system", "ORIG"),
        ("user", "u"),
    ]


@pytest.mark.asyncio
async def test_generate_bridges_sync_provider_through_thread(monkeypatch):
    backend = _FakeBackend()
    main_thread = threading.get_ident()

    def handler(model, prompt, overrides, thread_id):
        time.sleep(0.08)
        return Result(text=f"sync:{model.model}")

    backend.call_handler = handler
    install_fake_slimx(
        monkeypatch,
        backend,
        {"openai": {"async_chat": False, "async_streaming": False}},
    )
    runtime = LLMRuntime(config=_config(), logger=_RecordingLogger())

    ticks = 0

    async def heartbeat():
        nonlocal ticks
        while True:
            ticks += 1
            await asyncio.sleep(0.01)

    beat = asyncio.create_task(heartbeat())
    try:
        result = await runtime.generate("hi")
    finally:
        beat.cancel()
        with pytest.raises(asyncio.CancelledError):
            await beat

    assert result.text == "sync:openai:gpt-test"
    assert backend.async_instances == []
    assert len(backend.sync_instances) == 1
    call = backend.calls[-1]
    assert call["kind"] == "sync_call"
    assert call["thread_id"] != main_thread
    assert ticks >= 2, "同步桥接阻塞了事件循环"
    assert runtime._active_cancels == set()


# ------------------------- 流式：原生异步 / 线程队列桥接 / 取消 -------------------------


@pytest.mark.asyncio
async def test_stream_native_async_path(monkeypatch):
    backend = _FakeBackend()
    install_fake_slimx(
        monkeypatch,
        backend,
        {"openai": {"async_chat": True, "async_streaming": True}},
    )
    runtime = LLMRuntime(config=_config(), logger=_RecordingLogger())

    events = [event async for event in runtime.stream("hi")]

    assert [event.type for event in events] == [
        "text_delta",
        "text_delta",
        "done",
    ]
    assert [event.text for event in events[:2]] == ["Hello, ", "world!"]
    assert backend.sync_instances == []
    assert backend.calls[-1]["kind"] == "async_stream"
    assert runtime._active_cancels == set()


@pytest.mark.asyncio
async def test_stream_bridges_sync_provider_and_propagates_errors(monkeypatch):
    backend = _FakeBackend()
    main_thread = threading.get_ident()

    def handler(model, prompt, overrides, thread_id):
        yield StreamEvent.text_delta("A")
        yield StreamEvent.text_delta("B")
        yield StreamEvent.done()

    backend.stream_handler = handler
    install_fake_slimx(
        monkeypatch,
        backend,
        {"openai": {"async_chat": False, "async_streaming": False}},
    )
    runtime = LLMRuntime(config=_config(), logger=_RecordingLogger())

    events = [event async for event in runtime.stream("hi")]
    assert [event.text for event in events if event.type == "text_delta"] == [
        "A",
        "B",
    ]
    assert events[-1].type == "done"
    call = backend.calls[-1]
    assert call["kind"] == "sync_stream"
    assert call["thread_id"] != main_thread
    assert runtime._active_cancels == set()

    def failing(model, prompt, overrides, thread_id):
        yield StreamEvent.text_delta("partial")
        raise RuntimeError("stream boom")

    backend.stream_handler = failing
    received = []
    with pytest.raises(RuntimeError, match="stream boom"):
        async for event in runtime.stream("hi"):
            received.append(event)
    assert [event.text for event in received] == ["partial"]
    assert runtime._active_cancels == set()


@pytest.mark.asyncio
async def test_stream_early_close_sets_cancel_event(monkeypatch):
    backend = _FakeBackend()
    captured: dict = {}

    def handler(model, prompt, overrides, thread_id):
        event = overrides["cancel_event"]
        captured["event"] = event
        yield StreamEvent.text_delta("first")
        deadline = time.monotonic() + 2
        while time.monotonic() < deadline:
            if event.is_set():
                captured["cancelled"] = True
                raise RequestCancelled(dispatched=True)
            time.sleep(0.01)
        yield StreamEvent.text_delta("late")

    backend.stream_handler = handler
    install_fake_slimx(
        monkeypatch,
        backend,
        {"openai": {"async_chat": False, "async_streaming": False}},
    )
    runtime = LLMRuntime(config=_config(), logger=_RecordingLogger())

    agen = cast(AsyncGenerator[StreamEvent, None], runtime.stream("hi"))
    first = await agen.__anext__()
    assert first.text == "first"
    await agen.aclose()

    internal_event = captured["event"]
    for _ in range(100):
        if internal_event.is_set():
            break
        await asyncio.sleep(0.01)
    assert internal_event.is_set(), "消费方提前关闭未触发 cancel_event"
    assert internal_event not in runtime._active_cancels
    for _ in range(100):
        if not runtime._active_cancels:
            break
        await asyncio.sleep(0.01)
    assert runtime._active_cancels == set()
    for _ in range(100):
        if captured.get("cancelled") is True:
            break
        await asyncio.sleep(0.01)
    assert captured.get("cancelled") is True


@pytest.mark.asyncio
async def test_stream_early_close_sets_external_cancel_event(monkeypatch):
    backend = _FakeBackend()
    captured: dict = {}

    def handler(model, prompt, overrides, thread_id):
        event = overrides["cancel_event"]
        captured["event"] = event
        yield StreamEvent.text_delta("only")
        deadline = time.monotonic() + 2
        while time.monotonic() < deadline and not event.is_set():
            time.sleep(0.01)

    backend.stream_handler = handler
    install_fake_slimx(
        monkeypatch,
        backend,
        {"openai": {"async_chat": False, "async_streaming": False}},
    )
    runtime = LLMRuntime(config=_config(), logger=_RecordingLogger())

    external = threading.Event()
    agen = cast(
        AsyncGenerator[StreamEvent, None], runtime.stream("hi", cancel_event=external)
    )
    first = await agen.__anext__()
    assert first.text == "only"
    await agen.aclose()

    for _ in range(100):
        if external.is_set() and not runtime._active_cancels:
            break
        await asyncio.sleep(0.01)
    assert external.is_set()
    assert external not in runtime._active_cancels


# ------------------------- shutdown / 缓存 / 取消登记 -------------------------


@pytest.mark.asyncio
async def test_shutdown_cancels_active_requests_and_clears_caches(monkeypatch):
    backend = _FakeBackend()
    started = threading.Event()
    observed: dict = {}

    def handler(model, prompt, overrides, thread_id):
        event = overrides["cancel_event"]
        observed["event"] = event
        started.set()
        deadline = time.monotonic() + 5
        while not event.is_set() and time.monotonic() < deadline:
            time.sleep(0.01)
        observed["cancelled"] = event.is_set()
        if event.is_set():
            raise RequestCancelled(dispatched=False)
        return Result(text="late")

    backend.call_handler = handler
    install_fake_slimx(
        monkeypatch,
        backend,
        {"openai": {"async_chat": False, "async_streaming": False}},
    )
    runtime = LLMRuntime(config=_config(), logger=_RecordingLogger())

    external = threading.Event()
    task = asyncio.create_task(runtime.generate("hi", cancel_event=external))
    for _ in range(200):
        if external in runtime._active_cancels:
            break
        await asyncio.sleep(0.01)
    await asyncio.to_thread(started.wait, 2)

    assert external in runtime._active_cancels
    assert runtime._models, "调用后应已缓存模型实例"
    assert runtime._capabilities, "调用后应已缓存能力探测结果"

    runtime.shutdown()

    assert external.is_set()
    assert runtime._active_cancels == set()
    assert runtime._models == {}
    assert runtime._capabilities == {}

    with pytest.raises(RequestCancelled):
        await task
    assert observed.get("cancelled") is True
    for _ in range(200):
        if not runtime._active_cancels:
            break
        await asyncio.sleep(0.01)
    assert runtime._active_cancels == set()


@pytest.mark.asyncio
async def test_model_cache_reused_and_cleared(monkeypatch):
    backend = _FakeBackend()
    install_fake_slimx(
        monkeypatch,
        backend,
        {"openai": {"async_chat": True, "async_streaming": True}},
    )
    runtime = LLMRuntime(config=_config(), logger=_RecordingLogger())

    await runtime.generate("one")
    await runtime.generate("two")
    assert len(backend.async_instances) == 1, "相同参数应复用缓存模型"
    assert len(runtime._models) == 1

    await runtime.generate("three", model="fast")
    assert len(backend.async_instances) == 2
    assert len(runtime._models) == 2

    runtime.shutdown()
    assert runtime._models == {}
    assert runtime._capabilities == {}


def test_model_factory_returns_fresh_injected_models(monkeypatch):
    backend = _FakeBackend()
    install_fake_slimx(
        monkeypatch,
        backend,
        {"openai": {"async_chat": True, "async_streaming": True}},
    )
    runtime = LLMRuntime(config=_config(), logger=_RecordingLogger())

    async_model = runtime.model("fast")
    async_cls = backend.async_model_cls
    assert async_cls is not None
    assert isinstance(async_model, async_cls)
    assert async_model.model == "openai:gpt-fast"
    assert async_model.kwargs["provider_kwargs"] == {"api_key": "sk-test"}
    assert async_model.kwargs["timeout"] == 7
    assert async_model.kwargs["retries"] == 3
    assert async_model.kwargs["temperature"] == 0.2
    assert async_model.kwargs["max_tokens"] == 1024

    again = runtime.model("fast")
    assert again is not async_model, "model() 工厂方法不缓存实例"

    sync_model = runtime.model("fast", async_mode=False)
    sync_cls = backend.model_cls
    assert sync_cls is not None
    assert isinstance(sync_model, sync_cls)
    assert sync_model.model == "openai:gpt-fast"
    assert runtime._models == {}


@pytest.mark.asyncio
async def test_inspect_uses_sync_model_without_registering_cancel(monkeypatch):
    backend = _FakeBackend()
    install_fake_slimx(
        monkeypatch,
        backend,
        {"openai": {"async_chat": True, "async_streaming": True}},
    )
    runtime = LLMRuntime(config=_config(), logger=_RecordingLogger())

    inspected = runtime.inspect("hello", model="fast", system="SYS", temperature=0.4)

    assert isinstance(inspected, InspectedRequest)
    assert backend.async_instances == []
    assert len(backend.sync_instances) == 1
    call = backend.calls[-1]
    assert call["kind"] == "inspect"
    assert call["overrides"]["temperature"] == 0.4
    assert call["overrides"]["stream"] is False
    assert [(m.role, m.content) for m in call["prompt"]] == [
        ("system", "SYS"),
        ("user", "hello"),
    ]
    assert runtime._active_cancels == set()


# ------------------------- 其它 runtime 能力 -------------------------


@pytest.mark.asyncio
async def test_describe_provider_and_list_models(monkeypatch):
    backend = _FakeBackend()
    install_fake_slimx(
        monkeypatch,
        backend,
        {"openai": {"async_chat": True, "async_streaming": True}},
    )
    list_calls: list[dict] = []

    def fake_list_models(provider, **kwargs):
        list_calls.append(
            {"provider": provider, "kwargs": kwargs, "thread_id": threading.get_ident()}
        )
        return ["gpt-test", "gpt-other"]

    monkeypatch.setattr(runtime_module, "slimx_list_models", fake_list_models)
    runtime = LLMRuntime(config=_config(), logger=_RecordingLogger())

    described = runtime.describe_provider("openai")
    assert described["name"] == "openai"
    assert described["async_chat"] is True

    with pytest.raises(LLMConfigError):
        runtime.describe_provider("definitely-unknown")

    main_thread = threading.get_ident()
    models = await runtime.list_models("openai")
    assert models == ["gpt-test", "gpt-other"]
    assert list_calls[-1]["provider"] == "openai"
    assert list_calls[-1]["thread_id"] != main_thread


@pytest.mark.asyncio
async def test_log_trace_hooks_after_call(monkeypatch):
    backend = _FakeBackend()
    install_fake_slimx(
        monkeypatch,
        backend,
        {"openai": {"async_chat": True, "async_streaming": True}},
    )
    logger = _RecordingLogger()
    runtime = LLMRuntime(config=_config(log_trace=True), logger=logger)

    await runtime.generate("hi")
    hooks = backend.async_instances[0].kwargs["hooks"]
    assert isinstance(hooks, dict)
    assert "after_call" in hooks

    hooks["after_call"](
        {
            "provider": "openai",
            "model": "gpt-test",
            "elapsed_ms": 12,
            "retries": 1,
            "ok": True,
            "usage": {"total_tokens": 5},
        }
    )
    debug_messages = [
        message for level, message in logger.records if level == "debug"
    ]
    assert any(
        "openai" in message and "gpt-test" in message and "12" in message
        for message in debug_messages
    )
    assert any("usage" in message for message in debug_messages)

    # 失败调用也应有日志
    hooks["after_call"](
        {
            "provider": "openai",
            "model": "gpt-test",
            "elapsed_ms": 30,
            "ok": False,
            "error": "ProviderTimeoutError: timeout",
        }
    )
    debug_messages = [
        message for level, message in logger.records if level == "debug"
    ]
    assert any("ProviderTimeoutError" in message for message in debug_messages)


@pytest.mark.asyncio
async def test_log_trace_logs_usage_from_result(monkeypatch):
    backend = _FakeBackend()
    install_fake_slimx(
        monkeypatch,
        backend,
        {"openai": {"async_chat": True, "async_streaming": True}},
    )
    backend.call_handler = lambda model, prompt, overrides, thread_id: Result(
        text="ok",
        usage=Usage(prompt_tokens=3, completion_tokens=4, total_tokens=7),
    )
    logger = _RecordingLogger()
    runtime = LLMRuntime(config=_config(log_trace=True), logger=logger)

    await runtime.generate("hi")

    debug_messages = [
        message for level, message in logger.records if level == "debug"
    ]
    assert any(
        "LLM usage:" in message and "total_tokens=7" in message
        for message in debug_messages
    )


@pytest.mark.asyncio
async def test_update_config_swaps_resolver_and_clears_caches(monkeypatch):
    backend = _FakeBackend()
    install_fake_slimx(
        monkeypatch,
        backend,
        {"openai": {"async_chat": True, "async_streaming": True}},
    )
    runtime = LLMRuntime(config=_config(), logger=_RecordingLogger())
    await runtime.generate("hi")
    assert runtime._models
    assert len(backend.async_instances) == 1
    assert runtime._hooks is None

    new_config = _config(
        default_model="openai:gpt-new",
        log_trace=True,
        aliases={},
    )
    runtime.update_config(new_config)

    assert runtime.config is new_config
    assert runtime._models == {}
    assert runtime._capabilities == {}
    assert runtime._hooks is not None

    await runtime.generate("hi again")
    assert len(backend.async_instances) == 2
    assert backend.async_instances[1].model == "openai:gpt-new"
    assert backend.async_instances[1].kwargs["hooks"] is not None


# ------------------------- 思考 / reasoning 参数透传 -------------------------


@pytest.mark.asyncio
async def test_reasoning_effort_and_extra_body_are_passed_to_model_options(monkeypatch):
    backend = _FakeBackend()
    install_fake_slimx(
        monkeypatch,
        backend,
        {"openai": {"async_chat": True, "async_streaming": True}},
    )
    runtime = LLMRuntime(config=_config(), logger=_RecordingLogger())

    await runtime.generate(
        "hi", reasoning_effort="none", extra_body={"enable_thinking": False}
    )

    instance = backend.async_instances[-1]
    assert instance.kwargs["completion_options"] == {"reasoning_effort": "none"}
    assert instance._completion_options == {
        "reasoning_effort": "none",
        "enable_thinking": False,
    }
    overrides = backend.calls[-1]["overrides"]
    assert "reasoning_effort" not in overrides
    assert "extra_body" not in overrides
    assert "completion_options" not in overrides

    # 相同请求级选项复用缓存的模型实例
    await runtime.generate(
        "hi", reasoning_effort="none", extra_body={"enable_thinking": False}
    )
    assert len(backend.async_instances) == 1

    # 请求级选项变化时必须重建模型
    await runtime.generate("hi", reasoning_effort="low")
    assert len(backend.async_instances) == 2
    assert backend.async_instances[-1].kwargs["completion_options"] == {
        "reasoning_effort": "low"
    }


@pytest.mark.asyncio
async def test_stream_and_json_forward_reasoning_options(monkeypatch):
    backend = _FakeBackend()
    install_fake_slimx(
        monkeypatch,
        backend,
        {"openai": {"async_chat": True, "async_streaming": True}},
    )
    runtime = LLMRuntime(config=_config(), logger=_RecordingLogger())

    async for _ in runtime.stream(
        "hi", reasoning_effort="none", extra_body={"enable_thinking": False}
    ):
        pass
    instance = backend.async_instances[-1]
    assert instance.kwargs["completion_options"] == {"reasoning_effort": "none"}
    assert instance._completion_options["enable_thinking"] is False
    overrides = backend.calls[-1]["overrides"]
    assert "reasoning_effort" not in overrides
    assert "extra_body" not in overrides

    class _Item:
        name: str

    await runtime.json(
        "hi",
        _Item,
        reasoning_effort="none",
        extra_body={"enable_thinking": False},
    )
    json_instance = backend.async_instances[-1]
    assert json_instance.kwargs["completion_options"] == {"reasoning_effort": "none"}
    assert json_instance._completion_options["enable_thinking"] is False
    json_call = backend.calls[-1]
    assert json_call["kind"] == "async_json"
    assert "reasoning_effort" not in json_call["overrides"]
    assert "extra_body" not in json_call["overrides"]


@pytest.mark.asyncio
async def test_alias_reasoning_options_are_merged_into_model_options(monkeypatch):
    backend = _FakeBackend()
    install_fake_slimx(
        monkeypatch,
        backend,
        {"openai": {"async_chat": True, "async_streaming": True}},
    )
    config = _config()
    config.aliases["no_think"] = {
        "model": "openai:gpt-fast",
        "reasoning_effort": "none",
        "extra_body": {"enable_thinking": False},
    }
    runtime = LLMRuntime(config=config, logger=_RecordingLogger())

    await runtime.generate("hi", model="no_think")

    instance = backend.async_instances[-1]
    assert instance.kwargs["completion_options"] == {"reasoning_effort": "none"}
    assert instance._completion_options["enable_thinking"] is False


@pytest.mark.asyncio
async def test_invalid_reasoning_options_raise_config_error(monkeypatch):
    backend = _FakeBackend()
    install_fake_slimx(
        monkeypatch,
        backend,
        {"openai": {"async_chat": True, "async_streaming": True}},
    )
    runtime = LLMRuntime(config=_config(), logger=_RecordingLogger())

    with pytest.raises(LLMConfigError):
        await runtime.generate("hi", extra_body=["not", "a", "dict"])
    with pytest.raises(LLMConfigError):
        runtime.inspect("hi", completion_options="not-a-dict")


def test_real_slimx_inspect_forwards_reasoning_effort_and_extra_body():
    config = LLMConfig(
        default_model="oai:Qwen/Qwen2.5-7B-Instruct",
        providers={
            "oai": {"base_url": "http://localhost:8000/v1", "api_key": "EMPTY"}
        },
        default_args={},
    )
    runtime = LLMRuntime(config=config, logger=_RecordingLogger())

    inspected = runtime.inspect(
        "hi", reasoning_effort="none", extra_body={"enable_thinking": False}
    )
    assert inspected.payload["reasoning_effort"] == "none"
    assert inspected.payload["enable_thinking"] is False

    model_instance = runtime.model(
        "oai:Qwen/Qwen2.5-7B-Instruct",
        async_mode=False,
        reasoning_effort="none",
        extra_body={"enable_thinking": False},
    )
    model_request = model_instance.inspect("hi")
    assert model_request.payload["reasoning_effort"] == "none"
    assert model_request.payload["enable_thinking"] is False
