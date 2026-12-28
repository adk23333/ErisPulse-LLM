"""ErisPulse 严格模式加载合规性测试。

验证 `ErisPulse_LLM.Main` 在 ErisPulse 2.x 严格模式（level=2 致命）下加载
零 Violation，并覆盖 BaseModule/BaseConfig 声明、加载策略、版本声明与
on_load / on_unload 生命周期。
"""

from __future__ import annotations

import copy
from dataclasses import is_dataclass
from importlib.metadata import entry_points

import pytest
from ErisPulse.Core.Bases import BaseConfig, BaseModule, ModuleMeta
from ErisPulse.loaders import (
    ModuleLoader,
    ModuleLoadStrategy,
    StrictModeLevel,
    StrictModeManager,
)
from ErisPulse.loaders.bases.loader import resolve_min_sdk_version
from ErisPulse.loaders.module import ModuleFinder
from ErisPulse.runtime.version import check_min_sdk_version

from ErisPulse_LLM import Main
from ErisPulse_LLM.config import LLMConfig
from ErisPulse_LLM.errors import LLMNotReadyError


class _DummyLogger:
    """替换 ErisPulse 日志器，避免测试输出噪声。"""

    def debug(self, *args, **kwargs):
        pass

    def info(self, *args, **kwargs):
        pass

    def warning(self, *args, **kwargs):
        pass

    def error(self, *args, **kwargs):
        pass

    def critical(self, *args, **kwargs):
        pass

    def get_child(self, *args, **kwargs):
        return self


class _FakeSDK:
    """最小 SDK 桩：Main 构造只需要 logger。"""

    def __init__(self):
        self.logger = _DummyLogger()


class _FakeEntryPoint:
    """模拟 importlib.metadata.EntryPoint。"""

    def __init__(self, name: str, obj: type, dist=None):
        self.name = name
        self._obj = obj
        self.dist = dist

    def load(self):
        return self._obj


def _patch_llm_config(monkeypatch, config_dict: dict) -> None:
    """通过配置管理器内存读取注入 LLM 配置，避免落盘副作用。"""
    from ErisPulse.Core import config as config_mgr

    def fake_get(key, default=None):
        if key == "LLM":
            return copy.deepcopy(config_dict)
        return default

    monkeypatch.setattr(config_mgr, "getConfig", fake_get)


def _strict_build_info(module_cls: type, name: str = "LLM"):
    """用真实 ModuleLoader 的入口信息构建逻辑，以 FATAL 严格模式加载模块类。"""
    manager = StrictModeManager(level=StrictModeLevel.FATAL)
    loader = ModuleLoader()
    loader.set_strict_manager(manager)
    info = loader._build_module_info(
        _FakeEntryPoint(name, module_cls), module_cls, name
    )
    return manager, info


def _llm_entry_point():
    """从真实 entry-point 元数据中取 LLM 模块条目（忽略环境中其它模块）。"""
    matches = [
        ep for ep in entry_points(group="erispulse.module") if ep.name == "LLM"
    ]
    assert len(matches) == 1, (
        "未找到唯一的 LLM entry-point（需要以可编辑模式安装本包）"
    )
    return matches[0]


def test_main_inherits_base_module():
    assert isinstance(Main, type)
    assert issubclass(Main, BaseModule)


def test_config_class_is_declared_base_config():
    assert issubclass(LLMConfig, BaseConfig)
    assert is_dataclass(LLMConfig)
    assert Main.ConfigClass is LLMConfig

    cfg = LLMConfig()
    assert cfg.default_model == "openai:gpt-4.1-mini"
    assert cfg.timeout == 60
    assert cfg.retries == 2
    assert cfg.log_trace is False
    assert cfg.default_args == {"temperature": 0.7, "max_tokens": 1024}
    assert cfg.providers == {}
    assert cfg.aliases == {}


def test_load_strategy_is_lazy():
    strategy = Main.get_load_strategy()
    assert isinstance(strategy, ModuleLoadStrategy)
    # 懒加载：首次访问 sdk.LLM 时初始化（不能使用未经校准的 eager 参数名）。
    assert "lazy_load" in strategy
    assert strategy.lazy_load is True


def test_meta_and_min_sdk_version_declared():
    meta = Main.get_meta()
    assert isinstance(meta, (ModuleMeta, dict))
    if isinstance(meta, dict):
        assert meta.get("name")
        assert meta.get("description")
    else:
        assert meta.name
        assert meta.description

    declared = resolve_min_sdk_version(Main, "LLM")
    assert declared, "Main 必须声明 min_sdk_version（get_meta 或类属性）"
    ok, current, required, parsed = check_min_sdk_version(declared)
    assert parsed, f"min_sdk_version={declared!r} 无法解析"
    assert ok, f"声明的 min_sdk_version={required} 高于当前 SDK {current}"


def test_real_entry_point_is_discovered_by_module_finder():
    entries = [ep for ep in (ModuleFinder().find_all() or []) if ep.name == "LLM"]
    assert len(entries) == 1, "ModuleLoader 未发现 LLM entry-point"
    assert entries[0].value == "ErisPulse_LLM:Main"

    ep = _llm_entry_point()
    assert ep.value == "ErisPulse_LLM:Main"
    assert ep.load() is Main


def test_strict_mode_load_has_zero_violations():
    # 经真实 entry-point 发现与加载路径取得模块类
    ep = _llm_entry_point()
    loaded_main = ep.load()
    assert loaded_main is Main

    manager = StrictModeManager(level=StrictModeLevel.FATAL)
    loader = ModuleLoader()
    loader.set_strict_manager(manager)
    info = loader._build_module_info(ep, loaded_main, ep.name)

    assert info is not None, "严格模式下模块被跳过"
    assert manager.violations == [], f"严格模式 Violation: {manager.violations}"
    assert manager.rejections == []
    assert manager.tolerated == []
    # 致命检查点不应抛出 StrictModeError
    manager.raise_if_fatal()

    meta = info["meta"]
    assert meta["name"] == "LLM"
    assert meta["package"] == "ErisPulse-LLM"
    assert meta["is_base_module"] is True
    assert meta["lazy_load"] is True
    assert meta["min_sdk_version"] == resolve_min_sdk_version(Main, "LLM")
    assert info["module_class"] is Main


def test_strict_harness_catches_non_base_class():
    """确认严格模式测试夹具本身有效：未继承 BaseModule 会被 FATAL 记录。"""

    class _NotAModule:
        pass

    manager, info = _strict_build_info(_NotAModule, "BrokenModule")
    assert info is None
    assert any(v.reason == "not_base_class" for v in manager.violations)
    with pytest.raises(Exception):
        manager.raise_if_fatal()


@pytest.mark.asyncio
async def test_on_load_and_on_unload_lifecycle(monkeypatch):
    config = {
        "default_model": "oai:test-model",
        "timeout": 30,
        "retries": 1,
        "log_trace": False,
        "default_args": {"temperature": 0.1, "max_tokens": 64},
        "providers": {
            "oai": {"api_key": "EMPTY", "base_url": "http://127.0.0.1:8000/v1"},
        },
        "aliases": {},
    }
    _patch_llm_config(monkeypatch, config)

    sdk = _FakeSDK()
    main = Main(sdk)
    # 模拟 ModuleManager 在 on_load 前注入注册名
    main._module_name = "LLM"

    await main.on_load({"module_name": "LLM"})
    runtime = getattr(main, "_runtime", None)
    assert runtime is not None

    # 模块就绪后可离线执行 dry-run 检视
    inspected = main.inspect("hello", model="oai:test-model")
    assert inspected is not None
    assert inspected.url.endswith("/chat/completions")

    await main.on_unload({"module_name": "LLM"})
    assert getattr(main, "_runtime", None) is None

    with pytest.raises(LLMNotReadyError):
        main.inspect("hello", model="oai:test-model")
    with pytest.raises(LLMNotReadyError):
        await main.generate("hello", model="oai:test-model")


@pytest.mark.asyncio
async def test_unload_before_load_is_safe(monkeypatch):
    _patch_llm_config(monkeypatch, {})
    main = Main(_FakeSDK())
    main._module_name = "LLM"
    # 未加载即卸载不应抛异常
    await main.on_unload({"module_name": "LLM"})
    with pytest.raises(LLMNotReadyError):
        main.inspect("hello")
