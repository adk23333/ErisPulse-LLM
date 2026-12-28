"""ErisPulse-LLM 运行时。

职责：
- 能力自适应桥接：``describe_provider(..., async_mode=True)`` 判定 ``async_chat`` /
  ``async_streaming``，原生异步可用时走 ``AsyncModel``，否则经 ``asyncio.to_thread``
  或后台线程 + ``asyncio.Queue`` 桥接同步 ``Model``，确保不阻塞事件循环。
- 输入归一：``str`` / ``Sequence[Message]``、``system`` 注入、多模态附件封装。
- 取消与热重载：维护活跃 ``threading.Event`` 集合，``shutdown()`` 统一中断。
- 模型缓存、trace hooks 与并行编排（``parallel`` 独立实现以支持逐模型凭据）。
"""

from __future__ import annotations

import asyncio
import contextlib
import copy
import threading
import time
from collections.abc import AsyncIterator, Callable, Mapping, Sequence
from contextlib import contextmanager
from typing import Any, TypeVar

from slimx import (
    AsyncModel,
    AudioPart,
    DocumentPart,
    ImagePart,
    Message,
    Model,
    ParallelItem,
    ParallelResult,
)
from slimx import audio as make_audio
from slimx import describe_provider as slimx_describe_provider
from slimx import document as make_document
from slimx import image as make_image
from slimx import list_models as slimx_list_models
from slimx.errors import ProviderAuthError, RequestCancelled, SlimXError
from slimx.types import InspectedRequest, Result, StreamEvent

from .config import LLMConfig, LLMConfigResolver, ResolvedModel
from .errors import LLMConfigError

T = TypeVar("T")
PromptInput = str | Sequence[Message]
_PARALLEL_MODES = ("all", "race", "compare", "judge")


class _CombinedCancelEvent:
    """把外部 ``cancel_event`` 与本次调用的内部事件合并为一个事件视图。

    仅用于 ``parallel`` 的 ``race`` 模式：每个候选调用拥有独立的内部事件，
    竞速胜出后可单独 ``set()`` 落败者以中断其底层连接，同时外部事件仍然生效
    （且不会因落败者被中止而反向把外部事件 set 掉）。
    """

    __slots__ = ("_external", "_internal")

    def __init__(self, external: threading.Event | None, internal: threading.Event) -> None:
        self._external = external
        self._internal = internal

    def is_set(self) -> bool:
        return self._internal.is_set() or (
            self._external is not None and self._external.is_set()
        )

    def set(self) -> None:
        self._internal.set()

    def wait(self, timeout: float | None = None) -> bool:
        deadline = None if timeout is None else time.monotonic() + timeout
        while not self.is_set():
            if deadline is not None:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    return self.is_set()
                time.sleep(min(0.05, remaining))
            else:
                time.sleep(0.05)
        return True


def _as_sequence(items: Any) -> list[Any]:
    if items is None:
        return []
    if isinstance(items, Sequence) and not isinstance(items, (str, bytes, bytearray)):
        return list(items)
    return [items]


def _normalize_media(items: Any, part_type: type, builder: Callable[[Any], Any]) -> list[Any]:
    """已构造的 slimx Part 原样透传，其余源（路径/字节/URL 等）用构造器自动封装。"""
    parts: list[Any] = []
    for item in _as_sequence(items):
        if isinstance(item, part_type):
            parts.append(item)
        else:
            parts.append(builder(item))
    return parts


def _normalize_prompt(
    prompt: PromptInput,
    *,
    system: str | None = None,
    images: Any = None,
    documents: Any = None,
    audio: Any = None,
) -> list[Message]:
    """把输入归一为 ``list[Message]``，并按规则前置 system 与封装媒体附件。"""
    if isinstance(prompt, str):
        messages: list[Message] = []
        if system is not None:
            messages.append(Message.system(system))
        images_parts = _normalize_media(images, ImagePart, make_image)
        document_parts = _normalize_media(documents, DocumentPart, make_document)
        audio_parts = _normalize_media(audio, AudioPart, make_audio)
        messages.append(
            Message.user(
                prompt,
                images=images_parts or None,
                documents=document_parts or None,
                audio=audio_parts or None,
            )
        )
        return messages

    if isinstance(prompt, Sequence) and not isinstance(prompt, (str, bytes, bytearray)):
        message_list = list(prompt)
        for item in message_list:
            if not isinstance(item, Message):
                raise TypeError("prompt 序列只能包含 slimx.Message 实例")
        if system is not None and (not message_list or message_list[0].role != "system"):
            message_list.insert(0, Message.system(system))
        return message_list

    raise TypeError("prompt 必须是 str 或 Sequence[Message]")


def _freeze_options(value: Any) -> Any:
    """把请求级选项转为可哈希结构，用于模型缓存键。"""
    if isinstance(value, Mapping):
        return tuple(
            sorted((str(key), _freeze_options(item)) for key, item in value.items())
        )
    if isinstance(value, (list, tuple)):
        return tuple(_freeze_options(item) for item in value)
    if isinstance(value, (set, frozenset)):
        return frozenset(_freeze_options(item) for item in value)
    try:
        hash(value)
    except TypeError:
        return repr(value)
    return value


def _split_call_options(
    args: Mapping[str, Any],
) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    """拆分合并后的推理参数。

    返回 ``(completion_options, extra_body, call_overrides)``：

    - ``completion_options``：传给 slimx 模型构造器的请求级选项（``completion_options``
      键本体，以及便捷键 ``reasoning_effort``）。
    - ``extra_body``：原样并入请求 ``extra`` 的 Provider 扩展字段（如
      ``{"enable_thinking": False}``）；slimx 的 ``completion_options`` 白名单不含这些键，
      由运行时在模型构造后补入。
    - ``call_overrides``：其余单次调用参数（如 ``temperature`` / ``max_tokens``），
      作为 ``**overrides`` 传给模型调用。
    """
    call_args = dict(args)
    completion_options: dict[str, Any] = {}
    raw_options = call_args.pop("completion_options", None)
    if raw_options is not None:
        if not isinstance(raw_options, Mapping):
            raise LLMConfigError("completion_options 必须是键值表（dict）")
        completion_options.update(raw_options)
    if "reasoning_effort" in call_args:
        effort = call_args.pop("reasoning_effort")
        if effort is not None:
            completion_options["reasoning_effort"] = effort
    raw_extra_body = call_args.pop("extra_body", None)
    extra_body: dict[str, Any] = {}
    if raw_extra_body is not None:
        if not isinstance(raw_extra_body, Mapping):
            raise LLMConfigError("extra_body 必须是键值表（dict）")
        extra_body = copy.deepcopy(dict(raw_extra_body))
    return completion_options, extra_body, call_args


def _merge_extra_body(
    model_instance: Any,
    extra_body: Mapping[str, Any],
    completion_options: Mapping[str, Any] | None = None,
) -> None:
    """把原始 ``extra_body`` 字段并入模型实例的请求 extras。

    slimx 的 ``Model`` / ``AsyncModel`` 每次请求都从 ``_completion_options`` 构造
    ``ChatRequest.extra``，但公开的 ``completion_options`` 校验白名单不包含
    Provider 自定义字段（如 ``enable_thinking``）。因此在模型构造完成后合并额外字段，
    使它们进入实际 HTTP 请求体。
    """
    existing = getattr(model_instance, "_completion_options", None)
    if isinstance(existing, Mapping):
        merged = dict(existing)
    else:
        # 测试替身 / 未来 slimx 变更：缺少内部映射时用构造参数兜底
        merged = dict(completion_options or {})
    merged.update(extra_body)
    setattr(model_instance, "_completion_options", merged)


class LLMRuntime:
    """ErisPulse-LLM 运行时（与模块生命周期解耦，便于单独测试）。"""

    def __init__(self, config: LLMConfig, logger: Any) -> None:
        self.config = config
        self.logger = logger
        self._resolver = LLMConfigResolver(config)
        self._active_cancels: set[threading.Event] = set()
        self._models: dict[tuple[Any, ...], Any] = {}
        self._capabilities: dict[str, dict[str, Any]] = {}
        self._hooks: dict[str, Callable[[dict[str, Any]], None]] | None = None
        self._rebuild_hooks()

    # ------------------------------------------------------------------
    # 配置 / 缓存 / 生命周期
    # ------------------------------------------------------------------

    def _rebuild_hooks(self) -> None:
        self._hooks = {"after_call": self._log_after_call} if self.config.log_trace else None

    def _log_after_call(self, payload: dict[str, Any]) -> None:
        if self.logger is None:
            return
        parts = [
            f"provider={payload.get('provider')}",
            f"model={payload.get('model')}",
            f"elapsed_ms={payload.get('elapsed_ms')}",
            f"retries={payload.get('retries')}",
            f"ok={payload.get('ok')}",
        ]
        usage = payload.get("usage")
        if usage is not None:
            parts.append(f"usage={usage}")
        error = payload.get("error")
        if error is not None:
            parts.append(f"error={error}")
        self.logger.debug("LLM trace: " + " ".join(parts))

    def _log_usage(self, result: Any) -> None:
        """记录调用返回的真实 token 用量。

        slimx 的 ``after_call`` hook 载荷不含 usage，因此用量在拿到 ``Result``
        后由这里补记（仅 ``log_trace=True`` 时输出）。
        """
        if not self.config.log_trace or self.logger is None:
            return
        usage = getattr(result, "usage", None)
        if usage is None:
            return
        self.logger.debug(
            "LLM usage: "
            f"prompt_tokens={getattr(usage, 'prompt_tokens', None)} "
            f"completion_tokens={getattr(usage, 'completion_tokens', None)} "
            f"total_tokens={getattr(usage, 'total_tokens', None)}"
        )

    def update_config(self, config: LLMConfig) -> None:
        """应用新的配置快照：重建解析器与 hooks、清空模型/能力缓存。

        不取消进行中的请求（与 ``shutdown()`` 区分），后续新调用立即使用新配置。
        """
        self.config = config
        self._resolver = LLMConfigResolver(config)
        self._models.clear()
        self._capabilities.clear()
        self._rebuild_hooks()

    def shutdown(self) -> None:
        """中止全部活跃请求并清空模型缓存（模块卸载时调用）。"""
        for event in list(self._active_cancels):
            with contextlib.suppress(Exception):
                event.set()
        self._active_cancels.clear()
        self._models.clear()
        self._capabilities.clear()

    @contextmanager
    def _cancel_scope(self, cancel_event: threading.Event | None) -> Any:
        event = cancel_event if cancel_event is not None else threading.Event()
        self._active_cancels.add(event)
        try:
            yield event
        finally:
            self._active_cancels.discard(event)

    # ------------------------------------------------------------------
    # Provider 能力探测
    # ------------------------------------------------------------------

    def _capability(self, provider: str) -> dict[str, Any]:
        cached = self._capabilities.get(provider)
        if cached is not None:
            return cached
        try:
            described = slimx_describe_provider(provider, async_mode=True)
        except (KeyError, ProviderAuthError, SlimXError) as exc:
            raise LLMConfigError(f"无法探测 Provider {provider!r} 的能力：{exc}") from exc
        capabilities = dict(described or {})
        self._capabilities[provider] = capabilities
        return capabilities

    def _supports_async(self, provider: str, *, streaming: bool) -> bool:
        capabilities = self._capability(provider)
        key = "async_streaming" if streaming else "async_chat"
        return bool(capabilities.get(key))

    # ------------------------------------------------------------------
    # 模型构造 / 缓存
    # ------------------------------------------------------------------

    def _model_cache_key(
        self,
        resolved: ResolvedModel,
        *,
        async_mode: bool,
        request_options: Mapping[str, Any] | None = None,
    ) -> tuple[Any, ...]:
        credentials = tuple(sorted(resolved.provider_kwargs.items()))
        return (
            resolved.model,
            credentials,
            resolved.timeout,
            resolved.retries,
            async_mode,
            _freeze_options(dict(request_options or {})),
        )

    def _create_model(
        self,
        resolved: ResolvedModel,
        *,
        async_mode: bool,
        tools: Sequence[Any] | None = None,
        tool_runtime: str = "none",
        completion_options: Mapping[str, Any] | None = None,
        extra_body: Mapping[str, Any] | None = None,
        constructor_kwargs: Mapping[str, Any] | None = None,
    ) -> Any:
        model_cls = AsyncModel if async_mode else Model
        kwargs: dict[str, Any] = {
            "provider_kwargs": dict(resolved.provider_kwargs),
            "timeout": resolved.timeout,
            "retries": resolved.retries,
            "hooks": self._hooks,
            "tool_runtime": tool_runtime,
        }
        if tools:
            kwargs["tools"] = list(tools)
        if completion_options:
            kwargs["completion_options"] = dict(completion_options)
        if constructor_kwargs:
            kwargs.update(constructor_kwargs)
        try:
            instance = model_cls(resolved.model, **kwargs)
        except (KeyError, ProviderAuthError, ValueError) as exc:
            raise LLMConfigError(f"无法创建模型 {resolved.model!r}：{exc}") from exc
        if extra_body:
            _merge_extra_body(instance, extra_body, completion_options)
        return instance

    def _get_model(
        self,
        resolved: ResolvedModel,
        *,
        async_mode: bool,
        tools: Sequence[Any] | None = None,
        tool_runtime: str = "none",
    ) -> Any:
        completion_options, extra_body, _ = _split_call_options(resolved.args)
        # 带 tools 的模型不缓存：工具集随调用变化，避免缓存键不可控增长
        if tools:
            return self._create_model(
                resolved,
                async_mode=async_mode,
                tools=tools,
                tool_runtime=tool_runtime,
                completion_options=completion_options,
                extra_body=extra_body,
            )
        request_options = {**completion_options, **extra_body}
        key = self._model_cache_key(
            resolved, async_mode=async_mode, request_options=request_options
        )
        model = self._models.get(key)
        if model is None:
            model = self._create_model(
                resolved,
                async_mode=async_mode,
                tool_runtime=tool_runtime,
                completion_options=completion_options,
                extra_body=extra_body,
            )
            self._models[key] = model
        return model

    def model(
        self,
        name: str | None = None,
        *,
        async_mode: bool = True,
        **overrides: Any,
    ) -> Any:
        """工厂方法：返回注入了凭据、超时、重试与日志 hooks 的 slimx 模型实例。"""
        resolved = self._resolver.resolve_model(name, overrides=overrides)
        completion_options, extra_body, call_args = _split_call_options(resolved.args)
        constructor: dict[str, Any] = {}
        for key in ("temperature", "max_tokens", "tools", "tool_runtime"):
            if key in call_args:
                constructor[key] = call_args[key]
        if constructor.get("tools") is not None:
            constructor["tools"] = list(constructor["tools"])
        return self._create_model(
            resolved,
            async_mode=async_mode,
            completion_options=completion_options,
            extra_body=extra_body,
            constructor_kwargs=constructor,
        )

    # ------------------------------------------------------------------
    # 执行辅助
    # ------------------------------------------------------------------

    async def _execute_prepared(
        self,
        messages: list[Message],
        resolved: ResolvedModel,
        *,
        model_instance: Any,
        native: bool,
        event: Any,
    ) -> Result:
        _, _, call_args = _split_call_options(resolved.args)
        overrides = {**call_args, "cancel_event": event}
        if native:
            result = await model_instance(messages, **overrides)
        else:
            result = await asyncio.to_thread(model_instance, messages, **overrides)
        self._log_usage(result)
        return result

    async def _execute_chat(
        self,
        messages: list[Message],
        resolved: ResolvedModel,
        *,
        event: Any,
        tools: Sequence[Any] | None = None,
        tool_runtime: str = "auto",
    ) -> Result:
        native = self._supports_async(resolved.provider, streaming=False)
        model_instance = self._get_model(
            resolved, async_mode=native, tools=tools, tool_runtime=tool_runtime
        )
        return await self._execute_prepared(
            messages, resolved, model_instance=model_instance, native=native, event=event
        )

    # ------------------------------------------------------------------
    # 公开 API：generate / stream / stream_text / json
    # ------------------------------------------------------------------

    async def generate(
        self,
        prompt: PromptInput,
        *,
        model: str | None = None,
        system: str | None = None,
        images: Any = None,
        documents: Any = None,
        audio: Any = None,
        tools: Sequence[Any] | None = None,
        tool_runtime: str = "auto",
        cancel_event: threading.Event | None = None,
        **kwargs: Any,
    ) -> Result:
        resolved = self._resolver.resolve_model(model, overrides=kwargs)
        messages = _normalize_prompt(
            prompt,
            system=system,
            images=images,
            documents=documents,
            audio=audio,
        )
        with self._cancel_scope(cancel_event) as event:
            return await self._execute_chat(
                messages,
                resolved,
                event=event,
                tools=tools,
                tool_runtime=tool_runtime or "none",
            )

    async def json(
        self,
        prompt: PromptInput,
        schema: type[T],
        *,
        model: str | None = None,
        system: str | None = None,
        images: Any = None,
        documents: Any = None,
        cancel_event: threading.Event | None = None,
        **kwargs: Any,
    ) -> Result:
        repair = kwargs.pop("repair", 0)
        resolved = self._resolver.resolve_model(model, overrides=kwargs)
        messages = _normalize_prompt(
            prompt,
            system=system,
            images=images,
            documents=documents,
        )
        native = self._supports_async(resolved.provider, streaming=False)
        model_instance = self._get_model(resolved, async_mode=native)
        with self._cancel_scope(cancel_event) as event:
            _, _, call_args = _split_call_options(resolved.args)
            overrides = {**call_args, "cancel_event": event}
            if native:
                result = await model_instance.json(
                    messages, schema=schema, repair=repair, **overrides
                )
            else:
                result = await asyncio.to_thread(
                    model_instance.json,
                    messages,
                    schema=schema,
                    repair=repair,
                    **overrides,
                )
            self._log_usage(result)
            return result

    async def stream(
        self,
        prompt: PromptInput,
        *,
        model: str | None = None,
        system: str | None = None,
        images: Any = None,
        documents: Any = None,
        audio: Any = None,
        tools: Sequence[Any] | None = None,
        cancel_event: threading.Event | None = None,
        **kwargs: Any,
    ) -> AsyncIterator[StreamEvent]:
        resolved = self._resolver.resolve_model(model, overrides=kwargs)
        messages = _normalize_prompt(
            prompt,
            system=system,
            images=images,
            documents=documents,
            audio=audio,
        )
        native = self._supports_async(resolved.provider, streaming=True)
        model_instance = self._get_model(
            resolved, async_mode=native, tools=tools, tool_runtime="none"
        )
        with self._cancel_scope(cancel_event) as event:
            _, _, call_args = _split_call_options(resolved.args)
            overrides = {**call_args, "cancel_event": event}
            if native:
                inner = model_instance.astream(messages, **overrides)
                completed = False
                try:
                    async for stream_event in inner:
                        yield stream_event
                    completed = True
                finally:
                    if not completed:
                        event.set()
                    aclose = getattr(inner, "aclose", None)
                    if callable(aclose):
                        with contextlib.suppress(Exception):
                            await aclose()
            else:
                queue: asyncio.Queue[tuple[str, Any]] = asyncio.Queue()
                loop = asyncio.get_running_loop()
                finished = threading.Event()

                def put(item: tuple[str, Any]) -> None:
                    with contextlib.suppress(RuntimeError):
                        loop.call_soon_threadsafe(queue.put_nowait, item)

                def worker() -> None:
                    try:
                        for stream_event in model_instance.stream(messages, **overrides):
                            put(("event", stream_event))
                    except Exception as exc:  # 异常对象原样透传给消费方
                        put(("error", exc))
                    else:
                        put(("done", None))
                    finally:
                        finished.set()

                thread = threading.Thread(
                    target=worker, daemon=True, name="erispulse-llm-stream"
                )
                thread.start()
                completed = False
                try:
                    while True:
                        kind, payload = await queue.get()
                        if kind == "done":
                            break
                        if kind == "error":
                            raise payload
                        yield payload
                    completed = True
                finally:
                    if not completed:
                        event.set()

    async def stream_text(
        self,
        prompt: PromptInput,
        *,
        model: str | None = None,
        system: str | None = None,
        images: Any = None,
        documents: Any = None,
        audio: Any = None,
        cancel_event: threading.Event | None = None,
        **kwargs: Any,
    ) -> AsyncIterator[str]:
        async for stream_event in self.stream(
            prompt,
            model=model,
            system=system,
            images=images,
            documents=documents,
            audio=audio,
            cancel_event=cancel_event,
            **kwargs,
        ):
            if stream_event.type == "text_delta" and stream_event.text:
                yield stream_event.text

    # ------------------------------------------------------------------
    # 公开 API：inspect / model 探测
    # ------------------------------------------------------------------

    def inspect(
        self,
        prompt: PromptInput,
        *,
        model: str | None = None,
        system: str | None = None,
        **kwargs: Any,
    ) -> InspectedRequest:
        stream = bool(kwargs.pop("stream", False))
        tools = kwargs.pop("tools", None)
        tool_runtime = kwargs.pop("tool_runtime", "none") or "none"
        images = kwargs.pop("images", None)
        documents = kwargs.pop("documents", None)
        audio = kwargs.pop("audio", None)
        resolved = self._resolver.resolve_model(model, overrides=kwargs)
        messages = _normalize_prompt(
            prompt,
            system=system,
            images=images,
            documents=documents,
            audio=audio,
        )
        model_instance = self._get_model(
            resolved, async_mode=False, tools=tools, tool_runtime=tool_runtime
        )
        _, _, call_args = _split_call_options(resolved.args)
        overrides = dict(call_args)
        return model_instance.inspect(messages, stream=stream, **overrides)

    async def list_models(self, provider: str) -> list[str]:
        credentials = self._resolver.resolve_credentials(provider)
        try:
            models = await asyncio.to_thread(slimx_list_models, provider, **credentials)
        except (KeyError, ProviderAuthError) as exc:
            raise LLMConfigError(f"无法列出 Provider {provider!r} 的模型：{exc}") from exc
        return list(models)

    def describe_provider(self, provider: str) -> dict[str, Any]:
        """透传 slimx 的 Provider 能力矩阵（零网络开销）。

        显式使用 ``async_mode=True``：本模块的运行时优先走原生异步变体，
        这样返回的 ``async_chat`` / ``async_streaming`` 才如实反映原生异步能力
        （slimx 默认 ``async_mode=False`` 对内置 Provider 总返回 False）。
        """
        try:
            return slimx_describe_provider(provider, async_mode=True)
        except (KeyError, ProviderAuthError, SlimXError) as exc:
            raise LLMConfigError(f"未知或无法探测的 Provider {provider!r}：{exc}") from exc

    # ------------------------------------------------------------------
    # 公开 API：parallel
    # ------------------------------------------------------------------

    async def parallel(
        self,
        prompt: PromptInput,
        models: Sequence[str],
        *,
        mode: str = "all",
        judge: str | None = None,
        cancel_event: threading.Event | None = None,
        **kwargs: Any,
    ) -> ParallelResult:
        """并发调用多个模型。

        为什么不用 ``slimx.parallel``：它把同一份 ``model_kwargs`` 传给所有模型，
        无法为不同 Provider 分别注入别名/``LLM.providers`` 中的凭据。这里自建编排，
        复用单模型调用路径（含别名展开、逐模型凭据、原生异步/线程桥接），返回的
        仍是 ``slimx.ParallelResult`` / ``ParallelItem``，语义与 slimx 对齐：
        ``all`` / ``compare`` 收集全部结果，``race`` 返回首个成功并中止落败者，
        ``judge`` 在候选完成后追加裁判模型合成最终答案。
        """
        if mode not in _PARALLEL_MODES:
            raise ValueError(f"mode 必须是 {_PARALLEL_MODES} 之一，收到 {mode!r}")
        model_specs = list(models)
        if not model_specs:
            raise ValueError("parallel() 至少需要一个模型")
        if mode == "judge" and not judge:
            raise ValueError(
                "mode='judge' 需要提供 judge 模型，例如 judge='openai:gpt-4.1-mini'"
            )
        tools = kwargs.pop("tools", None)
        tool_runtime = kwargs.pop("tool_runtime", "auto") or "none"
        system = kwargs.pop("system", None)
        images = kwargs.pop("images", None)
        documents = kwargs.pop("documents", None)
        audio = kwargs.pop("audio", None)

        # 预先解析并构造全部模型：别名/凭据/能力错误立即以 LLMConfigError 抛出
        resolved_models = [
            self._resolver.resolve_model(spec, overrides=kwargs) for spec in model_specs
        ]
        prepared: list[tuple[str, ResolvedModel, bool, Any]] = []
        for spec, resolved in zip(model_specs, resolved_models):
            native = self._supports_async(resolved.provider, streaming=False)
            instance = self._get_model(
                resolved,
                async_mode=native,
                tools=tools,
                tool_runtime=tool_runtime,
            )
            prepared.append((spec, resolved, native, instance))

        resolved_judge: ResolvedModel | None = None
        judge_native = False
        judge_instance: Any = None
        if mode == "judge" and judge:
            resolved_judge = self._resolver.resolve_model(judge, overrides=kwargs)
            judge_native = self._supports_async(resolved_judge.provider, streaming=False)
            judge_instance = self._get_model(resolved_judge, async_mode=judge_native)

        messages = _normalize_prompt(
            prompt,
            system=system,
            images=images,
            documents=documents,
            audio=audio,
        )
        started = time.perf_counter()

        async def invoke(
            spec: str,
            resolved: ResolvedModel,
            native: bool,
            instance: Any,
            event: Any,
        ) -> ParallelItem:
            if event.is_set():
                return ParallelItem(
                    provider=resolved.provider,
                    model=spec,
                    error="Cancelled before this model call started (cancel_event set)",
                    cancelled=True,
                )
            item_started = time.perf_counter()
            try:
                result = await self._execute_prepared(
                    messages,
                    resolved,
                    model_instance=instance,
                    native=native,
                    event=event,
                )
            except Exception as exc:
                return ParallelItem(
                    provider=resolved.provider,
                    model=spec,
                    error=f"{type(exc).__name__}: {exc}",
                    cancelled=isinstance(exc, RequestCancelled)
                    and not exc.provider_execution_started,
                    elapsed_ms=int((time.perf_counter() - item_started) * 1000),
                )
            return ParallelItem(
                provider=resolved.provider,
                model=spec,
                result=result,
                elapsed_ms=int((time.perf_counter() - item_started) * 1000),
            )

        def make_trace(
            trace_mode: str,
            items: list[ParallelItem],
            *,
            judge_spec: str | None = None,
            judge_cancelled: bool = False,
        ) -> dict[str, Any]:
            trace: dict[str, Any] = {
                "mode": trace_mode,
                "models": list(model_specs),
                "model_count": len(model_specs),
                "elapsed_ms": int((time.perf_counter() - started) * 1000),
                "ok_count": sum(1 for item in items if item.ok),
                "error_count": sum(1 for item in items if not item.ok),
            }
            if judge_spec is not None:
                trace["judge"] = judge_spec
            if judge_cancelled:
                trace["judge_cancelled"] = True
            return trace

        if mode == "race":
            tasks: dict[asyncio.Task[ParallelItem], threading.Event] = {}
            registered_external = False
            if cancel_event is not None:
                self._active_cancels.add(cancel_event)
                registered_external = True
            try:
                for spec, resolved, native, instance in prepared:
                    internal = threading.Event()
                    self._active_cancels.add(internal)
                    combined = _CombinedCancelEvent(cancel_event, internal)
                    task = asyncio.create_task(
                        invoke(spec, resolved, native, instance, combined)
                    )
                    tasks[task] = internal
                pending: set[asyncio.Task[ParallelItem]] = set(tasks)
                items: list[ParallelItem] = []
                winner: ParallelItem | None = None
                while pending:
                    done, pending = await asyncio.wait(
                        pending, return_when=asyncio.FIRST_COMPLETED
                    )
                    for task in done:
                        item = task.result()
                        items.append(item)
                        if item.ok:
                            winner = item
                            break
                    if winner is not None:
                        break
                for task in pending:
                    task.cancel()
                    tasks[task].set()
                if pending:
                    await asyncio.gather(*pending, return_exceptions=True)
                errors = [item for item in items if not item.ok]
                text = (
                    winner.result.text
                    if winner is not None and winner.result is not None
                    else None
                )
                return ParallelResult(
                    text=text,
                    results=items,
                    errors=errors,
                    winner=winner,
                    trace=make_trace("race", items),
                )
            finally:
                for task in tasks:
                    with contextlib.suppress(BaseException):
                        if not task.done():
                            task.cancel()
                for internal_event in tasks.values():
                    self._active_cancels.discard(internal_event)
                if registered_external:
                    self._active_cancels.discard(cancel_event)

        with self._cancel_scope(cancel_event) as event:
            candidate_tasks = [
                asyncio.create_task(invoke(spec, resolved, native, instance, event))
                for spec, resolved, native, instance in prepared
            ]
            candidates = list(await asyncio.gather(*candidate_tasks))

            if mode == "judge":
                errors = [item for item in candidates if not item.ok]
                trace = make_trace("judge", candidates, judge_spec=judge)
                if event.is_set():
                    trace["judge_cancelled"] = True
                    return ParallelResult(
                        text=None,
                        results=candidates,
                        errors=errors,
                        winner=None,
                        trace=trace,
                    )
                ok_items = [
                    item
                    for item in candidates
                    if item.ok and item.result is not None
                ]
                if not ok_items or resolved_judge is None:
                    return ParallelResult(
                        text=None,
                        results=candidates,
                        errors=errors,
                        winner=None,
                        trace=trace,
                    )
                listing_lines: list[str] = []
                for index, item in enumerate(ok_items):
                    assert item.result is not None
                    listing_lines.append(
                        f"[{index + 1}] (from {item.model})\n{item.result.text}"
                    )
                listing = "\n\n".join(listing_lines)
                judge_prompt = (
                    "You are judging candidate answers to the request below.\n\n"
                    f"REQUEST:\n{prompt if isinstance(prompt, str) else messages[-1].content}\n\n"
                    f"CANDIDATES:\n{listing}\n\n"
                    "Choose the single best answer, or synthesize a better one by combining "
                    "their strengths. Reply with ONLY the final answer — no commentary, "
                    "no numbering."
                )
                judge_messages = _normalize_prompt(judge_prompt)
                judge_started = time.perf_counter()
                try:
                    judge_result = await self._execute_prepared(
                        judge_messages,
                        resolved_judge,
                        model_instance=judge_instance,
                        native=judge_native,
                        event=event,
                    )
                except Exception as exc:
                    winner = ParallelItem(
                        provider=resolved_judge.provider,
                        model=judge or "",
                        error=f"{type(exc).__name__}: {exc}",
                        cancelled=isinstance(exc, RequestCancelled)
                        and not exc.provider_execution_started,
                        elapsed_ms=int((time.perf_counter() - judge_started) * 1000),
                    )
                    text = None
                else:
                    winner = ParallelItem(
                        provider=resolved_judge.provider,
                        model=judge or "",
                        result=judge_result,
                        elapsed_ms=int((time.perf_counter() - judge_started) * 1000),
                    )
                    text = judge_result.text
                return ParallelResult(
                    text=text,
                    results=candidates,
                    errors=errors,
                    winner=winner,
                    trace=trace,
                )

            errors = [item for item in candidates if not item.ok]
            if mode == "compare":
                blocks = []
                for item in candidates:
                    body = (
                        item.result.text
                        if item.ok and item.result is not None
                        else f"[error] {item.error}"
                    )
                    blocks.append(f"### {item.model}\n{body}")
                text: str | None = "\n\n".join(blocks)
            else:
                text = None
            return ParallelResult(
                text=text,
                results=candidates,
                errors=errors,
                winner=None,
                trace=make_trace(mode, candidates),
            )


__all__ = ["LLMRuntime"]
