"""任务数据模型"""

import json
from datetime import datetime
from enum import Enum
from typing import Any

from pydantic import BaseModel, ConfigDict, Field


class TaskStatus(str, Enum):
    """任务状态枚举"""

    PENDING = "pending"
    RUNNING = "running"
    SUCCESS = "success"
    FAILED = "failed"


# 序列化时展平 metadata、反序列化时收集额外字段的系统字段名
_SYSTEM_FIELDS = {
    "task_id",
    "messages",
    "status",
    "result",
    "error",
    "retry_count",
    "created_at",
    "finished_at",
    "metadata",
}


class Task(BaseModel):
    """单条 LLM 判别任务

    Args:
        task_id: 任务唯一标识（内部用，用于断点续跑去重）
        messages: 完整对话记录（含 system/user/assistant），格式为 [{"role": "...", "content": "..."}]
        status: 任务状态
        result: 解析后的结果（如 yes/no/dependency/complement）
        error: 错误信息
        retry_count: 已重试次数
        created_at: 创建时间
        finished_at: 完成时间
        metadata: 自定义额外字段，序列化时展平到顶层
    """

    task_id: str
    metadata: dict[str, Any] = Field(default_factory=dict)
    messages: list[dict[str, Any]]
    result: Any = None

    status: TaskStatus = TaskStatus.PENDING
    error: str | None = None
    created_at: str = ""
    finished_at: str = ""
    retry_count: int = 0

    model_config = ConfigDict(
        use_enum_values=True,
    )

    def mark_running(self):
        """标记为运行中"""
        self.status = TaskStatus.RUNNING
        if not self.created_at:
            self.created_at = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    def mark_success(self, result):
        """标记为成功

        Args:
            result: 解析后的结果（str 或 dict）
        """
        self.status = TaskStatus.SUCCESS
        self.result = result
        self.finished_at = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    def mark_failed(self, error: str):
        """标记为失败

        Args:
            error: 错误信息
        """
        self.status = TaskStatus.FAILED
        self.error = error
        self.finished_at = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    def to_dict(self) -> dict[str, Any]:
        """序列化为字典，metadata 展平到顶层且紧跟 task_id 之后"""
        d = self.model_dump(exclude={"metadata"})
        # 把 metadata 字段插入到 task_id 之后
        ordered = {}
        for k, v in d.items():
            ordered[k] = v
            if k == "task_id":
                ordered.update(self.metadata)
        return ordered

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "Task":
        """从字典反序列化，非系统字段自动收入 metadata"""
        known = {}
        extra = {}
        for k, v in data.items():
            if k in _SYSTEM_FIELDS:
                known[k] = v
            else:
                extra[k] = v
        known["metadata"] = extra
        return cls(**known)

    def to_jsonl(self) -> str:
        """序列化为 JSONL 行"""
        return json.dumps(self.to_dict(), ensure_ascii=False)

    @classmethod
    def from_jsonl(cls, line: str) -> "Task":
        """从 JSONL 行反序列化"""
        return cls.from_dict(json.loads(line))
