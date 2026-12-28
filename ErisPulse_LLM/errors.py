"""ErisPulse-LLM 异常定义。"""

from __future__ import annotations


class LLMError(Exception):
    """ErisPulse-LLM 基础异常。"""


class LLMNotReadyError(LLMError):
    """LLM 模块尚未加载或已经卸载时调用公开 API 抛出。"""


class LLMConfigError(LLMError):
    """配置解析失败：别名不存在、未知 Provider、缺少有效凭据或模型标识非法。"""


__all__ = ["LLMError", "LLMNotReadyError", "LLMConfigError"]
