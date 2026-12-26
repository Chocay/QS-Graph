"""
批量查询合成模块

分轮次为工具合成查询，每轮从不同视角生成，支持批量处理和断点续写。
"""

from tool_retrieval.synthesizer.config import SynthesizerConfig
from tool_retrieval.synthesizer.synthesize import run_synthesis

__all__ = ["SynthesizerConfig", "run_synthesis"]
