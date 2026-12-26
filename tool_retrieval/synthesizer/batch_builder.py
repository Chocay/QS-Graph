"""任务构建模块 — 文档分批 + Task 生成"""

import hashlib
import logging

from tool_retrieval.llm_client.models import Task

from .prompts import build_batch_prompt

logger = logging.getLogger(__name__)


def _docid_hash(docids: list[str]) -> str:
    """对 docid 列表计算 hash，取后 8 位作为批次唯一标识

    排序后 hash，保证相同 docid 集合无论顺序如何都得到相同 hash。
    """
    key = ",".join(sorted(str(d) for d in docids))
    return hashlib.md5(key.encode()).hexdigest()[-8:]


def build_round_tasks(
    documents: list,
    dataset: str,
    round_id: int,
    batch_size: int,
) -> list[Task]:
    """为指定轮次构建批量任务

    Args:
        documents: Document 对象列表
        dataset: 数据集点路径 (如 toolrex.apigen)
        round_id: 轮次 ID（0-based）
        batch_size: 每批工具数量
    """
    tasks: list[Task] = []
    num_batches = (len(documents) + batch_size - 1) // batch_size

    for batch_idx in range(num_batches):
        start = batch_idx * batch_size
        end = min(start + batch_size, len(documents))
        batch_docs = documents[start:end]

        docids = [doc.docid for doc in batch_docs]
        h = _docid_hash(docids)
        messages = build_batch_prompt(batch_docs, dataset, round_id)

        task = Task(
            task_id=f"round{round_id}_{h}",
            messages=messages,
            metadata={
                "round_id": round_id,
                "batch_size": len(batch_docs),
                "docids": docids
            },
        )
        tasks.append(task)

    logger.info(
        f"构建 {len(tasks)} 个批量任务 (round={round_id}, "
        f"batch_size={batch_size}, 共 {len(documents)} 个工具)"
    )
    return tasks
