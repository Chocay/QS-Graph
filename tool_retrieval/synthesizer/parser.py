"""响应解析模块 — JSON 解析 + 校验

校验失败抛出 ValidationError，触发 Processor 重试。
"""

import json
import re

from json_repair import repair_json

from tool_retrieval.llm_client.exceptions import ValidationError
from tool_retrieval.llm_client.models import Task


def parse_round_response(response: str, task: Task) -> dict[int, str]:
    """解析单轮批量响应

    Args:
        response: LLM 原始响应文本
        task: 当前任务（从 metadata["batch_size"] 取实际批次大小）

    Returns:
        {index: query_text} 映射（index 从 1 开始）

    Raises:
        ValidationError: 解析失败或响应不完整时
    """
    if not response or not response.strip():
        raise ValidationError("空响应")

    # 1. JSON 解析（repair_json 处理单引号、尾逗号、markdown 包裹等）
    try:
        data = json.loads(repair_json(response))
    except json.JSONDecodeError:
        raise ValidationError("JSON 解析失败")

    # 2. 解析查询对象
    if not isinstance(data, dict):
        raise ValidationError(f"响应应为 JSON 对象，实际类型: {type(data).__name__}")

    queries: dict[int, str] = {}
    for key, q in data.items():
        try:
            idx = int(key)
        except (ValueError, TypeError):
            continue
        if not isinstance(q, str):
            continue
        q = _clean_query(q)
        if q:
            queries[idx] = q

    if not queries:
        raise ValidationError("响应中无有效查询")

    # 3. 校验完整性（根据 task 中的实际批次大小）
    expected = task.metadata.get("batch_size", 0)
    if expected > 0 and len(queries) < expected:
        missing = [i for i in range(1, expected + 1) if i not in queries]
        raise ValidationError(f"批次响应不完整: {len(missing)}/{expected} 工具缺失查询")

    return queries


def _clean_query(q: str) -> str | None:
    """清理单条查询文本"""
    if not q or not isinstance(q, str):
        return None

    q = q.strip()

    if (q.startswith('"') and q.endswith('"')) or (q.startswith("'") and q.endswith("'")):
        q = q[1:-1].strip()

    q = re.sub(r"^\d+[\.\)]\s*", "", q)
    q = q.rstrip(".").strip()

    if len(q) < 10:
        return None

    return q
