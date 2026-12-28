"""ErisPulse-LLM 声明式配置与模型/凭据/参数解析。

解析优先级：

1. 模型标识：``LLM.aliases`` 别名 > 显式 ``provider:model`` > ``LLM.default_model``。
2. Provider 凭据：别名覆盖项 > ``LLM.providers.<provider>`` > slimx 环境变量。
   空字符串视为未配置；环境变量值不回填进 ``provider_kwargs``，由 slimx 自行读取。
3. 推理参数：单次调用 ``kwargs`` > 别名预设参数 > ``LLM.default_args``。
"""

from __future__ import annotations

import os
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any

from ErisPulse.Core.Bases import BaseConfig

from .errors import LLMConfigError

# 别名中属于「连接/构造配置」的键；其余键一律视为别名预设推理参数
ALIAS_CONFIG_KEYS = frozenset(
    {"model", "api_key", "base_url", "version", "timeout", "retries"}
)
# LLM.providers.<provider> 段中会透传给 slimx provider 工厂的键
PROVIDER_CONFIG_KEYS = frozenset({"api_key", "base_url", "version"})
# 连接级配置键（不进入推理参数）
CONNECTION_KEYS = frozenset({"timeout", "retries"})

# 各内置 Provider 的环境变量回退（对齐 slimx 1.7.x 的 from_env 实现），仅用于
# 「凭据是否有效」校验；真实取值留给 slimx，保证与 slimx 的 env 行为一致。
_ENV_FALLBACKS: dict[str, dict[str, tuple[str, ...]]] = {
    "openai": {"api_key": ("OPENAI_API_KEY",), "base_url": ("OPENAI_BASE_URL",)},
    "anthropic": {
        "api_key": ("ANTHROPIC_API_KEY",),
        "base_url": ("ANTHROPIC_BASE_URL",),
        "version": ("ANTHROPIC_VERSION",),
    },
    "google": {
        "api_key": ("GOOGLE_API_KEY", "GEMINI_API_KEY"),
        "base_url": ("GOOGLE_BASE_URL",),
    },
    "ollama": {"base_url": ("OLLAMA_BASE_URL",)},
    "oai": {
        "api_key": ("SLIMX_OAI_API_KEY", "OAI_API_KEY"),
        "base_url": ("SLIMX_OAI_BASE_URL", "OAI_BASE_URL"),
    },
}
# 各内置 Provider 必须提供的凭据键（None 表示没有必需凭据）
_REQUIRED_CREDENTIAL: dict[str, str | None] = {
    "openai": "api_key",
    "anthropic": "api_key",
    "google": "api_key",
    "ollama": None,
    "oai": "base_url",
}


@dataclass
class LLMConfig(BaseConfig):
    """LLM 模块配置，对应 config.toml 的 ``[LLM]`` 段。"""

    default_model: str = "openai:gpt-4.1-mini"
    timeout: int = 60
    retries: int = 2
    log_trace: bool = False
    default_args: dict[str, Any] = field(
        default_factory=lambda: {"temperature": 0.7, "max_tokens": 1024}
    )
    providers: dict[str, dict[str, Any]] = field(default_factory=dict)
    aliases: dict[str, dict[str, Any]] = field(default_factory=dict)


@dataclass
class ResolvedModel:
    """一次模型调用解析后的完整描述。"""

    model: str
    """规范化后的 ``provider:model``。"""
    provider: str
    model_name: str
    alias: str | None
    """命中的别名名；直接使用 ``provider:model`` 时为 ``None``。"""
    provider_kwargs: dict[str, Any]
    """显式配置的 Provider 凭据（仅非空项；不含环境变量回退值）。"""
    timeout: float
    retries: int
    args: dict[str, Any]
    """合并后的推理参数：``default_args`` < 别名预设 < 单次调用 kwargs。"""


def _nonempty(value: Any) -> Any:
    """空字符串/纯空白视为未配置；其余值原样返回。"""
    if value is None:
        return None
    if isinstance(value, str):
        stripped = value.strip()
        return stripped or None
    return value


def _env_has(names: tuple[str, ...]) -> bool:
    return any(_nonempty(os.environ.get(name)) for name in names)


def known_providers() -> set[str]:
    """返回 slimx 已注册的 Provider 名称集合（内置 + 插件）。"""
    try:
        from slimx.providers.registry import list_providers

        return set(list_providers())
    except Exception:
        # slimx 导入异常时退回内置表，至少不影响配置解析的诊断信息
        return set(_ENV_FALLBACKS)


def merge_args(
    config: LLMConfig,
    alias: Mapping[str, Any] | None = None,
    call_kwargs: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """合并推理参数：``default_args`` < 别名预设参数 < 单次调用 kwargs。

    ``timeout`` / ``retries`` 属于连接级配置，不进入返回的推理参数。
    """
    merged: dict[str, Any] = dict(config.default_args or {})
    if alias:
        merged.update(
            {key: value for key, value in alias.items() if key not in ALIAS_CONFIG_KEYS}
        )
    if call_kwargs:
        merged.update(
            {
                key: value
                for key, value in call_kwargs.items()
                if key not in CONNECTION_KEYS
            }
        )
    for connection_key in CONNECTION_KEYS:
        merged.pop(connection_key, None)
    return merged


def resolve_credentials(
    config: LLMConfig,
    provider: str,
    *,
    alias: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """合并并校验 Provider 凭据，返回可传给 slimx 工厂的 ``provider_kwargs``。

    只返回显式配置（别名或 ``LLM.providers.<provider>``）的非空 ``api_key`` /
    ``base_url`` / ``version``；环境变量仅在缺失必需凭据时报错时用于判定，不作为
    显式值回填，让 slimx 自己读取环境变量。
    """
    available = known_providers()
    if provider not in available:
        raise LLMConfigError(
            f"未知 Provider {provider!r}，可用 Provider：{', '.join(sorted(available))}"
        )

    raw_provider_cfg = (config.providers or {}).get(provider)
    provider_cfg: Mapping[str, Any] = (
        raw_provider_cfg if isinstance(raw_provider_cfg, Mapping) else {}
    )
    alias_cfg: Mapping[str, Any] = alias or {}

    explicit: dict[str, Any] = {}
    for key in ("api_key", "base_url", "version"):
        value = _nonempty(alias_cfg.get(key))
        if value is None:
            value = _nonempty(provider_cfg.get(key))
        if value is not None:
            explicit[key] = value

    fallback = _ENV_FALLBACKS.get(provider)
    if fallback is not None:
        required = _REQUIRED_CREDENTIAL.get(provider)
        if required is not None and required not in explicit:
            env_names = fallback.get(required, ())
            if not _env_has(env_names):
                env_hint = " / ".join(env_names)
                raise LLMConfigError(
                    f"Provider {provider!r} 未配置有效凭据：请在 "
                    f"LLM.providers.{provider}.{required} 或别名中提供，"
                    f"或设置环境变量 {env_hint}"
                )
    return explicit


class LLMConfigResolver:
    """基于一份 ``LLMConfig`` 快照的解析器（无状态，可重复调用）。"""

    def __init__(self, config: LLMConfig) -> None:
        self.config = config

    @property
    def aliases(self) -> Mapping[str, Any]:
        aliases = self.config.aliases
        return aliases if isinstance(aliases, Mapping) else {}

    @property
    def providers(self) -> Mapping[str, Any]:
        providers = self.config.providers
        return providers if isinstance(providers, Mapping) else {}

    def expand_alias(self, name: str) -> dict[str, Any]:
        """展开别名（支持别名链），返回合并后的别名字典；末尾 ``model`` 为目标标识。"""
        aliases = self.aliases
        if name not in aliases:
            raise LLMConfigError(f"别名 {name!r} 不存在")
        seen: list[str] = []
        chain: list[Mapping[str, Any]] = []
        current = name
        target = ""
        while True:
            if current in seen:
                raise LLMConfigError(f"别名循环引用：{' -> '.join([*seen, current])}")
            seen.append(current)
            entry = aliases.get(current)
            if not isinstance(entry, Mapping):
                raise LLMConfigError(f"别名 {current!r} 的配置必须是键值表")
            chain.append(entry)
            raw_target = entry.get("model")
            if not isinstance(raw_target, str) or not raw_target.strip():
                raise LLMConfigError(f"别名 {current!r} 缺少有效的 model 字段")
            target = raw_target.strip()
            if target not in aliases:
                break
            current = target

        merged: dict[str, Any] = {}
        for entry in reversed(chain):
            merged.update(entry)
        merged["model"] = target
        return merged

    def resolve_credentials(
        self,
        provider: str,
        *,
        alias: Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        return resolve_credentials(self.config, provider, alias=alias)

    def resolve_model(
        self,
        model: str | None = None,
        *,
        overrides: Mapping[str, Any] | None = None,
    ) -> ResolvedModel:
        """把模型标识（别名或 ``provider:model``，None 用 default_model）解析为调用描述。"""
        raw = model if model is not None else self.config.default_model
        if not isinstance(raw, str) or not raw.strip():
            raise LLMConfigError("模型标识不能为空：请提供别名或 'provider:model' 形式")
        raw = raw.strip()

        alias_name: str | None = None
        alias_cfg: dict[str, Any] = {}
        target = raw
        if raw in self.aliases:
            alias_name = raw
            alias_cfg = self.expand_alias(raw)
            target = alias_cfg["model"]

        if ":" not in target:
            if alias_name is not None:
                raise LLMConfigError(
                    f"别名 {alias_name!r} 的目标 {target!r} 必须是 'provider:model' 形式"
                )
            raise LLMConfigError(
                f"模型标识 {raw!r} 既不是已定义别名，也不是 'provider:model' 形式"
            )

        provider_part, model_part = target.split(":", 1)
        provider = provider_part.strip()
        model_name = model_part.strip()
        if not provider or not model_name:
            raise LLMConfigError(
                f"模型标识 {target!r} 无效：应为 'provider:model' 形式且两部分均非空"
            )

        available = known_providers()
        if provider not in available:
            raise LLMConfigError(
                f"未知 Provider {provider!r}，可用 Provider：{', '.join(sorted(available))}"
            )

        provider_kwargs = self.resolve_credentials(provider, alias=alias_cfg)

        call_kwargs = dict(overrides or {})
        call_timeout = call_kwargs.pop("timeout", None)
        call_retries = call_kwargs.pop("retries", None)
        args = merge_args(self.config, alias_cfg, call_kwargs)

        timeout = (
            call_timeout
            if call_timeout is not None
            else alias_cfg.get("timeout", self.config.timeout)
        )
        retries = (
            call_retries
            if call_retries is not None
            else alias_cfg.get("retries", self.config.retries)
        )

        return ResolvedModel(
            model=f"{provider}:{model_name}",
            provider=provider,
            model_name=model_name,
            alias=alias_name,
            provider_kwargs=provider_kwargs,
            timeout=timeout,
            retries=retries,
            args=args,
        )


def resolve_model(
    config: LLMConfig,
    model: str | None = None,
    *,
    overrides: Mapping[str, Any] | None = None,
) -> ResolvedModel:
    """模块级便捷函数：等价于 ``LLMConfigResolver(config).resolve_model(...)``。"""
    return LLMConfigResolver(config).resolve_model(model, overrides=overrides)


__all__ = [
    "ALIAS_CONFIG_KEYS",
    "PROVIDER_CONFIG_KEYS",
    "LLMConfig",
    "ResolvedModel",
    "LLMConfigResolver",
    "known_providers",
    "merge_args",
    "resolve_credentials",
    "resolve_model",
]
