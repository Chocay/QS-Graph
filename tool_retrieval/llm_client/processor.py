"""批量工作流处理器"""

import asyncio
import json
import logging
import os
from datetime import datetime
from pathlib import Path
from typing import Callable
from rich.progress import Progress, SpinnerColumn, BarColumn, TextColumn, TimeElapsedColumn, TimeRemainingColumn
from tool_retrieval.utils.m_logging import SHARED_CONSOLE

from .client import AsyncLLMClient
from .config import LLMConfig
from .exceptions import MaxRetriesExceeded, ValidationError
from .models import Task, TaskStatus

logger = logging.getLogger(__name__)

# ``processor.py`` moved under ``tool_retrieval/``; keep the cache location at
# the repository root so existing runs reuse the same failure log.
_FAILED_LOG = Path(__file__).resolve().parents[2] / ".cache" / "llm_failed.jsonl"


def _dump_failed_response(task_id: str, error: str, text: str) -> None:
    """将校验失败的响应追加写入"""
    _FAILED_LOG.parent.mkdir(parents=True, exist_ok=True)

    time_str = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    jsl = {"task_id": task_id, "time": time_str, "error": error, "response": text}

    with _FAILED_LOG.open("a", encoding="utf-8") as f:
        f.write(json.dumps(jsl, ensure_ascii=False) + "\n")


class Processor:
    """批量工作流处理器

    核心入口，负责：
    - 加载/添加任务
    - 并发执行 LLM 调用
    - 失败重试
    - 结果持久化（JSONL，即时追加写入）
    - 断点续跑（自动跳过已完成任务）
    - 进度追踪

    Args:
        config: LLMConfig 配置实例
        output_file: JSONL 输出文件路径
        result_parser: 可选的结果解析函数，接收 raw_response 返回 result
    """

    def __init__(
        self,
        config: LLMConfig,
        output_file: str = "results.jsonl",
        result_parser: Callable[[str], str] = None,
        response_format: dict = None,
    ):
        self.config = config
        self.output_file = output_file
        self.result_parser = result_parser
        self.response_format = response_format
        self._tasks: dict[str, Task] = {}
        self._completed_ids: set = set()
        self._stats: dict[str, int] = {"success": 0, "failed": 0}

    def add_task(self, task: Task):
        """添加单条任务

        Args:
            task: Task 实例
        """
        self._tasks[task.task_id] = task

    def add_tasks(self, tasks: list[Task]):
        """批量添加任务

        Args:
            tasks: Task 实例列表
        """
        for task in tasks:
            self._tasks[task.task_id] = task

    def _load_completed(self):
        """从输出文件加载已完成的任务（断点续跑）"""
        if not os.path.exists(self.output_file):
            return

        with open(self.output_file, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    task = Task.from_jsonl(line)
                    if task.status in (TaskStatus.SUCCESS, TaskStatus.FAILED):
                        self._completed_ids.add(task.task_id)
                except Exception as e:
                    logger.warning(f"解析 JSONL 行失败: {e}")

    def _append_result(self, task: Task):
        """将单条任务结果追加写入 JSONL 文件"""
        with open(self.output_file, "a", encoding="utf-8") as f:
            f.write(task.to_jsonl() + "\n")

    async def _process_task(self, task: Task, client: AsyncLLMClient):
        """处理单条任务

        Args:
            task: 待处理任务
            client: AsyncLLMClient 实例
        """
        task.mark_running()

        try:
            # 校验重试循环：result_parser 抛出 ValidationError 时重新调用 LLM
            max_validation_retries = 3
            for validation_attempt in range(max_validation_retries + 1):
                reasoning, raw_response = await client.complete(task.messages, response_format=self.response_format)
                task.messages.append({"role": "assistant", "reasoning": reasoning, "content": raw_response})

                if self.result_parser is None:
                    task.mark_success(raw_response.strip())
                    break

                try:
                    result = self.result_parser(raw_response, task)
                    task.mark_success(result)
                    break

                except ValidationError as e:
                    _dump_failed_response(task.task_id, str(e), raw_response)

                    if validation_attempt < max_validation_retries:
                        logger.warning(
                            f"{task.task_id} 校验失败 (attempt {validation_attempt + 1}/"
                            f"{max_validation_retries}): {e}, 重试中..."
                        )
                        # 追加用户消息引导 LLM 修正
                        task.messages.append(
                            {
                                "role": "user",
                                "content": (
                                    "Your previous response did not match the required format. "
                                    "Please respond again with valid JSON matching the specified schema. "
                                ),
                            }
                        )
                    else:
                        logger.warning(f"{task.task_id} 校验重试 {max_validation_retries} 次后仍失败，标记为失败")
                        task.mark_failed(f"Validation failed after {max_validation_retries} retries: {e}")

        except MaxRetriesExceeded as e:
            task.mark_failed(str(e.last_error))

        except Exception as e:
            task.mark_failed(str(e))

        # 立即落盘
        self._append_result(task)

        # 更新统计并释放内存
        self._stats[task.status] += 1
        del self._tasks[task.task_id]

    async def _run_async(self):
        """异步执行批量任务"""
        # 过滤已完成任务，同时释放已完成任务的内存
        pending_tasks = []
        for task in list(self._tasks.values()):
            if task.task_id in self._completed_ids:
                del self._tasks[task.task_id]
            elif task.status == TaskStatus.PENDING:
                pending_tasks.append(task)

        if self._completed_ids:
            logger.info(f"跳过 {len(self._completed_ids)} 条已完成任务，剩余 {len(pending_tasks)} 条待处理")

        if not pending_tasks:
            return

        logger.info(f"开始处理, 模型={self.config.model}, RPM={self.config.rpm}, 并发={self.config.max_concurrency}")

        progress = Progress(
            SpinnerColumn(),
            TextColumn("[bold blue]{task.description}"),
            BarColumn(),
            TextColumn("[progress.percentage]{task.percentage:>3.0f}%"),
            TextColumn("[{task.completed}/{task.total}]"),
            TimeElapsedColumn(),
            TimeRemainingColumn(),
            console=SHARED_CONSOLE,
        )

        with progress:
            task_progress = progress.add_task("正在处理", total=len(pending_tasks))

            async with AsyncLLMClient(self.config) as client:

                async def process_with_progress(task: Task):
                    await self._process_task(task, client)
                    progress.advance(task_progress)

                await asyncio.gather(
                    *[process_with_progress(task) for task in pending_tasks],
                    return_exceptions=True,
                )

    def run(self):
        """执行批量任务（同步入口）

        自动加载已完成任务（断点续跑），然后并发处理剩余任务。
        """
        self._load_completed()
        asyncio.run(self._run_async())

    def get_task(self, task_id: str) -> Task:
        """获取单条任务

        Args:
            task_id: 任务唯一标识

        Returns:
            Task 实例，不存在则返回 None
        """
        return self._tasks.get(task_id)

    def get_stats(self) -> dict[str, int]:
        """获取统计信息"""
        stats = dict(self._stats)
        return stats

    def get_results(self, status: TaskStatus = None) -> list[Task]:
        """获取任务列表

        Args:
            status: 可选，按状态过滤

        Returns:
            Task 列表
        """
        if status is None:
            return list(self._tasks.values())
        return [t for t in self._tasks.values() if t.status == status]
