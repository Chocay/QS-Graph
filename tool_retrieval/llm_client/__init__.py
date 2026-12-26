"""llm_client — OpenAI 兼容的批量工作流 LLM 客户端

支持高并发、RPM 速率限制、失败重试、断点续跑。
适用于大规模 LLM 判别任务的批量处理。

快速开始：
    from tool_retrieval.llm_client import LLMConfig, Task, Processor

    config = LLMConfig(
        api_key="your-key",
        base_url="https://api.example.com/v1",
        model="your-model",
    )

    processor = Processor(config, output_file="results.jsonl")
    processor.add_tasks([
        Task(task_id="task_001", messages=[
            {"role": "system", "content": "判断是否相关，回答yes或no"},
            {"role": "user", "content": "问题内容"},
        ]),
    ])
    processor.run()
    print(processor.get_stats())
"""

from .client import AsyncLLMClient
from .config import LLMConfig
from .exceptions import APIError, LLMClientError, MaxRetriesExceeded, TaskNotFoundError
from .models import Task, TaskStatus
from .processor import Processor
from .rate_limiter import SlidingWindowRateLimiter

__all__ = [
    "LLMConfig",
    "Task",
    "TaskStatus",
    "Processor",
    "AsyncLLMClient",
    "SlidingWindowRateLimiter",
    "LLMClientError",
    "APIError",
    "MaxRetriesExceeded",
    "TaskNotFoundError",
]
