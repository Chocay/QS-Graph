"""日志管理模块

默认只放行项目自身模块的日志，第三方库全部抑制。

用法:
    from tool_retrieval.utils.m_logging import setup_logging
    setup_logging()
"""

import logging

from rich.console import Console
from rich.logging import RichHandler

SHARED_CONSOLE = Console()

# 放行自有模块日志
_PROJECT_LOGGERS = [
    "tool_retrieval",
    "dataset",
    "llm_client",
    "retriever",
    "synthesizer",
]


def setup_logging(
    level: int = logging.INFO,
    format: str | None = None,
    console: Console | None = None,
):
    """配置日志：根 logger 设 WARNING，项目模块放行 INFO

    Args:
        level: 项目模块的日志级别
        console: Rich Console 实例，None 则使用共享实例
    """
    _console = console or SHARED_CONSOLE

    # 根 logger 设 WARNING，第三方库全部抑制
    logging.basicConfig(
        level=logging.WARNING,
        format=format or "%(message)s",
        handlers=[RichHandler(console=_console)],
    )

    # 项目模块放行指定级别
    for name in _PROJECT_LOGGERS:
        logging.getLogger(name).setLevel(level)


def get_logger(name: str) -> logging.Logger:
    """获取 logger 实例

    Args:
        name: logger 名（通常用 __name__）

    Returns:
        logging.Logger 实例
    """
    return logging.getLogger(name)
