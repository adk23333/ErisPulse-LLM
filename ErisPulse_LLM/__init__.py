"""ErisPulse-LLM：基于 SlimX 的 ErisPulse 多模型 LLM 统一基础设施模块。"""

from slimx import CallRecord, Message, Result, StreamEvent, audio, document, image, tool

from .Core import Main

__version__ = "0.1.1"
__description__ = "基于 SlimX 的 ErisPulse 多模型 LLM 统一基础设施模块"
__author__ = "SanLiy"
__license__ = "MIT"

__all__ = [
    "Main",
    "Message",
    "Result",
    "StreamEvent",
    "CallRecord",
    "image",
    "document",
    "audio",
    "tool",
]
