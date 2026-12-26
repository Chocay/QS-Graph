"""聚合模块 — checkpoint → 最终文件"""

import json
import logging
from pathlib import Path

logger = logging.getLogger(__name__)


def aggregate_checkpoints_to_final(
    checkpoint_files: list[Path],
    output_path: Path,
) -> dict[str, list[dict[str, str]]]:
    """从多个 checkpoint 直接聚合为最终 JSONL

    每个 checkpoint 是 Processor 输出的 JSONL，每个 Task 的 result 是
    {index_str: query_text}，metadata 中包含 docids 列表。

    最终格式: {"docid": "...", "queries": [{"query": "..."}, ...]}

    Args:
        checkpoint_files: 各轮 checkpoint 文件路径列表
        output_path: 最终输出文件路径

    Returns:
        {docid_str: [{"query": ...}, ...]} 映射
    """
    grouped: dict[str, list[dict[str, str]]] = {}

    for cp_file in checkpoint_files:
        if not cp_file.exists():
            continue
        with open(cp_file, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue

                task: dict = json.loads(line)
                if task.get("status", "").upper() != "SUCCESS":
                    continue

                docids = task.get("docids", [])
                result = task.get("result", {})
                if not isinstance(result, dict):
                    continue

                for idx_str, query_text in result.items():
                    try:
                        idx = int(idx_str) - 1  # 1-based → 0-based
                    except (ValueError, TypeError):
                        continue
                    if 0 <= idx < len(docids) and query_text:
                        docid = str(docids[idx])
                        grouped.setdefault(docid, []).append({"query": query_text})

    # 写入最终文件
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        for docid in sorted(grouped, key=_sort_key):

            entry = {"docid": docid, "queries": grouped[docid]}
            f.write(json.dumps(entry, ensure_ascii=False) + "\n")

    total_queries = sum(len(v) for v in grouped.values())
    logger.info(f"最终聚合: {total_queries} 条查询, 覆盖 {len(grouped)} 个工具")

    return grouped


def get_completed_docids(checkpoint_path: Path) -> set[str]:
    """从 checkpoint 中提取已成功处理的 docid 集合

    Args:
        checkpoint_path: checkpoint JSONL 文件路径

    Returns:
        已成功处理的 docid 集合
    """
    completed: set[str] = set()

    if not checkpoint_path.exists():
        return completed

    with open(checkpoint_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue

            task: dict = json.loads(line)
            if task.get("status", "").upper() != "SUCCESS":
                continue

            docids = task.get("docids", [])
            result = task.get("result", {})

            if isinstance(result, dict):
                for idx_str in result:
                    try:
                        idx = int(idx_str) - 1
                    except (ValueError, TypeError):
                        continue
                    if 0 <= idx < len(docids):
                        completed.add(str(docids[idx]))

    return completed


def clean_failed_entries(checkpoint_path: Path) -> int:
    """清除 checkpoint 中的失败条目，保留成功的条目

    Args:
        checkpoint_path: checkpoint JSONL 文件路径

    Returns:
        清除的失败条目数量
    """
    if not checkpoint_path.exists():
        return 0

    kept_lines = []
    removed = 0

    with open(checkpoint_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue

            task: dict = json.loads(line)

            if task.get("status", "").upper() == "SUCCESS":
                kept_lines.append(line)
            else:
                removed += 1

    if removed > 0:
        with open(checkpoint_path, "w", encoding="utf-8") as f:
            for line in kept_lines:
                f.write(line + "\n")
        logger.info(f"清除 {removed} 条失败记录，保留 {len(kept_lines)} 条成功记录: {checkpoint_path}")

    return removed


def _sort_key(docid_str: str):
    """排序 key：数字 docid 排前面，字符串排后面"""
    try:
        return (0, int(docid_str))
    except (ValueError, TypeError):
        return (1, docid_str)
