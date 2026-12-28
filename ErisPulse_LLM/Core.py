"""ErisPulse-LLM 模块入口：生命周期与 ``sdk.LLM`` 公开 API。"""

from __future__ import annotations

import threading
from collections.abc import AsyncIterator, Sequence
from typing import Any, TypeVar

from ErisPulse.Core.Bases import BaseModule, ModuleMeta
from ErisPulse.loaders import ModuleLoadStrategy
from slimx import (
    AsyncModel,
    InspectedRequest,
    Message,
    Model,
    ParallelResult,
    Result,
    StreamEvent,
)

from .config import LLMConfig
from .errors import LLMNotReadyError
from .runtime import LLMRuntime

__description__ = "基于 SlimX 的 ErisPulse 多模型 LLM 统一基础设施模块"
__author__ = "SanLiy"
__license__ = "MIT"

T = TypeVar("T")
PromptInput = str | Sequence[Message]
MIN_SDK_VERSION = "2.10.0"


class Main(BaseModule):
    """ErisPulse-LLM 模块。

    配置采用声明式 ``LLMConfig``（对应 ``[LLM]`` 配置段），加载策略为懒加载
    （``lazy_load=True``），首次访问 ``sdk.LLM`` 时初始化。
    """

    ConfigClass = LLMConfig
    min_sdk_version = MIN_SDK_VERSION

    @staticmethod
    def get_load_strategy() -> ModuleLoadStrategy:
        """懒加载：首次访问 ``sdk.LLM``（或显式 ``load_module``）时初始化。"""
        return ModuleLoadStrategy(lazy_load=True)

    @staticmethod
    def get_meta() -> ModuleMeta:
        from . import __version__

        return ModuleMeta(
            name="LLM",
            description="基于 SlimX 的 ErisPulse 多模型 LLM 统一基础设施模块",
            version=__version__,
            author="SanLiy",
            group="基础设施",
            tags=["LLM", "AI", "SlimX"],
            min_sdk_version=MIN_SDK_VERSION,
        )

    def __init__(self, sdk: Any) -> None:
        # ErisPulse 2.12.x 的 BaseModule 没有定义 __init__（MRO 到 object），
        # 不能调用 super().__init__(sdk)，否则 object.__init__ 会抛 TypeError。
        self.sdk = sdk
        logger = getattr(sdk, "logger", None)
        get_child = getattr(logger, "get_child", None)
        self.logger = get_child("LLM") if callable(get_child) else logger
        self._runtime: LLMRuntime | None = None
        self._ready = False
        # 直接实例化（非经 ModuleManager 注入）时也让配置键解析到 [LLM] 段
        self._module_name = "LLM"

    def _load_config(self) -> LLMConfig:
        """读取当前配置快照（声明式配置经 ``self.cfg`` 实时读取）。"""
        return self.cfg

    def _require_runtime(self) -> LLMRuntime:
        runtime = self._runtime
        if runtime is None:
            raise LLMNotReadyError("LLM 模块尚未加载或已卸载")
        return runtime

    def _log(self, level: str, message: str) -> None:
        if self.logger is None:
            return
        log_method = getattr(self.logger, level, None)
        if callable(log_method):
            log_method(message)

    # ------------------------------------------------------------------
    # 生命周期
    # ------------------------------------------------------------------

    async def on_load(self, event: dict[str, Any]) -> bool:
        config = self._load_config()
        self._runtime = LLMRuntime(config=config, logger=self.logger)
        self._ready = True
        self._log("info", "LLM 模块已加载")
        return True

    async def on_unload(self, event: dict[str, Any]) -> bool:
        if self._runtime is not None:
            self._runtime.shutdown()
            self._runtime = None
        self._ready = False
        self._log("info", "LLM 模块已卸载")
        return True

    def on_config_update(self, old_config: Any, new_config: Any) -> None:
        """配置热更新：替换运行时解析器与缓存，后续调用立即使用新配置。"""
        runtime = self._runtime
        if new_config is not None and runtime is not None:
            runtime.update_config(new_config)
            self._log("info", "LLM 配置已更新")

    # ------------------------------------------------------------------
    # 公开 API（sdk.LLM）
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
        return await self._require_runtime().generate(
            prompt,
            model=model,
            system=system,
            images=images,
            documents=documents,
            audio=audio,
            tools=tools,
            tool_runtime=tool_runtime,
            cancel_event=cancel_event,
            **kwargs,
        )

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
        runtime = self._require_runtime()
        async for stream_event in runtime.stream(
            prompt,
            model=model,
            system=system,
            images=images,
            documents=documents,
            audio=audio,
            tools=tools,
            cancel_event=cancel_event,
            **kwargs,
        ):
            yield stream_event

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
        runtime = self._require_runtime()
        async for text in runtime.stream_text(
            prompt,
            model=model,
            system=system,
            images=images,
            documents=documents,
            audio=audio,
            cancel_event=cancel_event,
            **kwargs,
        ):
            yield text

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
        return await self._require_runtime().json(
            prompt,
            schema,
            model=model,
            system=system,
            images=images,
            documents=documents,
            cancel_event=cancel_event,
            **kwargs,
        )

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
        return await self._require_runtime().parallel(
            prompt,
            models,
            mode=mode,
            judge=judge,
            cancel_event=cancel_event,
            **kwargs,
        )

    def inspect(
        self,
        prompt: PromptInput,
        *,
        model: str | None = None,
        system: str | None = None,
        **kwargs: Any,
    ) -> InspectedRequest:
        return self._require_runtime().inspect(
            prompt, model=model, system=system, **kwargs
        )

    def model(
        self,
        name: str | None = None,
        *,
        async_mode: bool = True,
        **overrides: Any,
    ) -> Model | AsyncModel:
        return self._require_runtime().model(name, async_mode=async_mode, **overrides)

    async def list_models(self, provider: str) -> list[str]:
        return await self._require_runtime().list_models(provider)

    def describe_provider(self, provider: str) -> dict[str, Any]:
        return self._require_runtime().describe_provider(provider)


__all__ = ["Main", "LLMConfig", "PromptInput"]
