"""配置解析测试：别名解析、凭据回退、推理参数合并与显式异常。"""

from __future__ import annotations

from typing import Any

import pytest

from ErisPulse_LLM import config as config_module
from ErisPulse_LLM.config import (
    LLMConfig,
    LLMConfigResolver,
    ResolvedModel,
    merge_args,
    resolve_credentials,
    resolve_model,
)
from ErisPulse_LLM.errors import LLMConfigError, LLMError, LLMNotReadyError

_ENV_VARS = (
    "OPENAI_API_KEY",
    "OPENAI_BASE_URL",
    "ANTHROPIC_API_KEY",
    "ANTHROPIC_BASE_URL",
    "GOOGLE_API_KEY",
    "GEMINI_API_KEY",
    "GOOGLE_BASE_URL",
    "OLLAMA_BASE_URL",
    "SLIMX_OAI_BASE_URL",
    "SLIMX_OAI_API_KEY",
    "OAI_BASE_URL",
    "OAI_API_KEY",
)


@pytest.fixture(autouse=True)
def _clean_llm_env(monkeypatch):
    """隔离宿主环境变量，保证离线可重复。"""
    for name in _ENV_VARS:
        monkeypatch.delenv(name, raising=False)


def _base_config(**overrides: Any) -> LLMConfig:
    params: dict[str, Any] = {
        "default_model": "openai:gpt-default",
        "timeout": 60,
        "retries": 2,
        "providers": {"openai": {"api_key": "provider-key"}},
        "aliases": {},
        "default_args": {"temperature": 0.7, "max_tokens": 1024},
    }
    params.update(overrides)
    return LLMConfig(**params)


# ------------------------- 异常层级 -------------------------


def test_error_hierarchy():
    assert issubclass(LLMError, Exception)
    assert issubclass(LLMConfigError, LLMError)
    assert issubclass(LLMNotReadyError, LLMError)


# ------------------------- 模型标识解析 -------------------------


def test_model_resolution_precedence():
    cfg = _base_config(
        providers={
            "openai": {"api_key": "provider-key"},
            "google": {"api_key": "google-key"},
        },
        aliases={"fast": {"model": "google:gemini-flash", "temperature": 0.2}},
    )

    # 未指定 model → default_model
    default = resolve_model(cfg)
    assert isinstance(default, ResolvedModel)
    assert default.model == "openai:gpt-default"
    assert default.provider == "openai"
    assert default.model_name == "gpt-default"
    assert default.alias is None

    # 显式 provider:model
    explicit = resolve_model(cfg, "openai:gpt-4o-mini")
    assert explicit.model == "openai:gpt-4o-mini"
    assert explicit.alias is None

    # 别名优先于 default_model，并展开为目标模型
    aliased = resolve_model(cfg, "fast")
    assert aliased.model == "google:gemini-flash"
    assert aliased.provider == "google"
    assert aliased.model_name == "gemini-flash"
    assert aliased.alias == "fast"
    assert aliased.provider_kwargs.get("api_key") == "google-key"


def test_alias_chain_and_cycle_detection():
    cfg = _base_config(
        providers={"openai": {"api_key": "provider-key"}},
        aliases={
            "outer": {"model": "inner"},
            "inner": {"model": "openai:gpt-4o-mini"},
            "a": {"model": "b"},
            "b": {"model": "a"},
            "missing_model": {"temperature": 0.3},
        },
    )

    resolved = resolve_model(cfg, "outer")
    assert resolved.provider == "openai"
    assert resolved.model_name == "gpt-4o-mini"
    assert resolved.model == "openai:gpt-4o-mini"

    with pytest.raises(LLMConfigError):
        resolve_model(cfg, "a")
    with pytest.raises(LLMConfigError):
        resolve_model(cfg, "missing_model")


def test_invalid_model_identifiers_raise_config_error():
    cfg = _base_config()

    # 裸模型名（无 provider: 前缀）不再兜底 openai
    with pytest.raises(LLMConfigError):
        resolve_model(cfg, "gpt-4o-mini")

    # 未知 provider
    with pytest.raises(LLMConfigError):
        resolve_model(cfg, "definitely-unknown:model")

    # 未知别名
    with pytest.raises(LLMConfigError):
        resolve_model(cfg, "no-such-alias")


def test_known_providers_injection(monkeypatch):
    monkeypatch.setattr(
        config_module, "known_providers", lambda: {"fake", "openai"}
    )
    cfg = _base_config(
        default_model="fake:local-model",
        providers={},
    )
    resolved = resolve_model(cfg)
    assert resolved.provider == "fake"
    assert resolved.model_name == "local-model"


# ------------------------- 凭据回退 -------------------------


def test_credentials_alias_overrides_provider():
    cfg = _base_config(
        providers={
            "openai": {
                "api_key": "provider-key",
                "base_url": "https://provider.example/v1",
            },
        },
        aliases={
            "alt": {
                "model": "openai:gpt-4o-mini",
                "api_key": "alias-key",
            }
        },
    )

    creds = resolve_credentials(cfg, "openai", alias=cfg.aliases["alt"])
    assert creds["api_key"] == "alias-key"
    assert creds["base_url"] == "https://provider.example/v1"

    resolved = resolve_model(cfg, "alt")
    assert resolved.provider_kwargs["api_key"] == "alias-key"
    assert resolved.provider_kwargs["base_url"] == "https://provider.example/v1"

    # 无别名覆盖时取 provider 配置
    provider_creds = resolve_credentials(cfg, "openai")
    assert provider_creds["api_key"] == "provider-key"


def test_alias_base_url_overrides_provider_base_url():
    cfg = _base_config(
        providers={
            "oai": {
                "api_key": "EMPTY",
                "base_url": "http://provider-host:8000/v1",
            }
        },
        aliases={
            "local_qwen": {
                "model": "oai:Qwen/Qwen2.5-7B-Instruct",
                "base_url": "http://alias-host:8000/v1",
                "api_key": "alias-key",
            }
        },
    )

    resolved = resolve_model(cfg, "local_qwen")
    assert resolved.provider_kwargs["base_url"] == "http://alias-host:8000/v1"
    assert resolved.provider_kwargs["api_key"] == "alias-key"


def test_empty_string_credentials_fall_back_to_env(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "env-key")
    cfg = _base_config(
        providers={"openai": {"api_key": "   "}},
        aliases={
            "alt": {"model": "openai:gpt-4o-mini", "api_key": ""},
        },
    )

    # 空字符串视为未配置：不抛认证错误
    resolved = resolve_model(cfg, "alt")
    # 环境变量值不回填到 provider_kwargs，交由 slimx 自己读取
    assert not resolved.provider_kwargs.get("api_key")


def test_env_read_at_resolution_time(monkeypatch):
    cfg = _base_config(
        providers={"openai": {"api_key": ""}},
    )

    with pytest.raises(LLMConfigError):
        resolve_model(cfg, "openai:gpt-4o-mini")

    monkeypatch.setenv("OPENAI_API_KEY", "late-env-key")
    resolved = resolve_model(cfg, "openai:gpt-4o-mini")
    assert resolved.provider == "openai"


@pytest.mark.parametrize("provider", ["openai", "anthropic", "google"])
def test_missing_required_api_key_raises(provider):
    cfg = _base_config(default_model=f"{provider}:some-model", providers={})
    with pytest.raises(LLMConfigError):
        resolve_model(cfg)


def test_anthropic_and_google_env_fallback(monkeypatch):
    cfg = _base_config(
        providers={"anthropic": {}, "google": {}},
    )

    monkeypatch.setenv("ANTHROPIC_API_KEY", "env-anthropic")
    resolved = resolve_model(cfg, "anthropic:claude-test")
    assert resolved.provider == "anthropic"

    monkeypatch.setenv("GOOGLE_API_KEY", "env-google")
    resolved = resolve_model(cfg, "google:gemini-test")
    assert resolved.provider == "google"

    monkeypatch.delenv("GOOGLE_API_KEY")
    monkeypatch.setenv("GEMINI_API_KEY", "env-gemini")
    resolved = resolve_model(cfg, "google:gemini-test")
    assert resolved.provider == "google"


def test_oai_requires_base_url_but_not_api_key(monkeypatch):
    cfg = _base_config(default_model="oai:local-model", providers={})

    with pytest.raises(LLMConfigError):
        resolve_model(cfg)

    monkeypatch.setenv("SLIMX_OAI_BASE_URL", "http://localhost:8000/v1")
    resolved = resolve_model(cfg)
    assert resolved.provider == "oai"
    assert resolved.provider_kwargs.get("base_url") in (None, "")

    # 显式 base_url 覆盖环境变量
    cfg2 = _base_config(
        default_model="oai:local-model",
        providers={"oai": {"base_url": "http://explicit:8000/v1", "api_key": "EMPTY"}},
    )
    resolved2 = resolve_model(cfg2)
    assert resolved2.provider_kwargs["base_url"] == "http://explicit:8000/v1"
    assert resolved2.provider_kwargs["api_key"] == "EMPTY"


def test_ollama_requires_no_credentials():
    cfg = _base_config(default_model="ollama:qwen2.5", providers={})
    resolved = resolve_model(cfg)
    assert resolved.provider == "ollama"
    assert resolved.model_name == "qwen2.5"


# ------------------------- 推理参数合并 -------------------------


def test_param_merge_precedence_and_config_key_filtering():
    cfg = _base_config(
        default_args={"temperature": 0.7, "max_tokens": 1024},
        aliases={
            "fast": {
                "model": "openai:gpt-4o-mini",
                "temperature": 0.2,
                "max_tokens": 512,
                "top_p": 0.9,
                "timeout": 120,
                "retries": 5,
            }
        },
    )

    # 调用 kwargs > 别名预设 > default_args；timeout/retries 不进入推理参数
    merged = merge_args(
        cfg, LLMConfigResolver(cfg).expand_alias("fast"), {"temperature": 0.9}
    )
    assert merged == {"temperature": 0.9, "max_tokens": 512, "top_p": 0.9}

    # 无别名时仅 default_args 与调用 kwargs
    merged_plain = merge_args(cfg, None, {"max_tokens": 64})
    assert merged_plain == {"temperature": 0.7, "max_tokens": 64}


def test_resolved_args_and_timeout_retries():
    cfg = _base_config(
        timeout=60,
        retries=2,
        default_args={"temperature": 0.7, "max_tokens": 1024},
        aliases={
            "fast": {
                "model": "openai:gpt-4o-mini",
                "temperature": 0.2,
                "timeout": 120,
                "retries": 5,
            }
        },
    )

    # 别名 timeouts/retries 覆盖 config 默认
    aliased = resolve_model(cfg, "fast")
    assert aliased.timeout == 120
    assert aliased.retries == 5
    assert aliased.args == {"temperature": 0.2, "max_tokens": 1024}
    assert "timeout" not in aliased.args
    assert "retries" not in aliased.args

    # 调用 kwargs 覆盖别名
    overridden = resolve_model(
        cfg,
        "fast",
        overrides={"timeout": 15, "retries": 0, "temperature": 0.9},
    )
    assert overridden.timeout == 15
    assert overridden.retries == 0
    assert overridden.args == {"temperature": 0.9, "max_tokens": 1024}

    # 无别名时回退 config 默认
    plain = resolve_model(cfg, "openai:gpt-4o-mini")
    assert plain.timeout == 60
    assert plain.retries == 2
    assert plain.args == {"temperature": 0.7, "max_tokens": 1024}


def test_resolver_class_matches_module_wrappers():
    cfg = _base_config(
        aliases={"fast": {"model": "openai:gpt-4o-mini", "temperature": 0.2}},
    )
    resolver = LLMConfigResolver(cfg)

    via_class = resolver.resolve_model("fast")
    via_func = resolve_model(cfg, "fast")
    assert via_class.model == via_func.model
    assert via_class.args == via_func.args
    assert via_class.timeout == via_func.timeout
    assert via_class.retries == via_func.retries
    assert via_class.provider_kwargs == via_func.provider_kwargs
    assert resolver.resolve_credentials(
        "openai", alias=resolver.expand_alias("fast")
    ) == resolve_credentials(cfg, "openai", alias=cfg.aliases["fast"])

    expanded = resolver.expand_alias("fast")
    assert isinstance(expanded, dict)
    assert expanded["temperature"] == 0.2
    assert expanded.get("model") in ("openai:gpt-4o-mini", "fast")


def test_expand_unknown_alias_raises():
    cfg = _base_config()
    resolver = LLMConfigResolver(cfg)
    with pytest.raises(LLMConfigError):
        resolver.expand_alias("missing")
