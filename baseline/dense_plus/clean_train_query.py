"""
清洗 train query-shot 查询，使用 LLM 提取核心意图

使用 Processor 统一管理并发、限速、重试和断点续跑。
处理全量 corpus 中所有有 train query-shot 的工具。

包含：
- Prompt 模板 (CLEAN_QUERY_SYSTEM_PROMPT)
- 响应解析 (parse_clean_response)
- 任务构建 (build_tasks)
- 命令行入口 (main)
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import re
from pathlib import Path
from typing import Any, Dict, List, Optional

from tool_retrieval.llm_client.models import Task

logger = logging.getLogger(__name__)

# Prompt 模板

CLEAN_QUERY_SYSTEM_PROMPT = """You are a query cleaner. Given a verbose user query, extract the core intent as a concise search query.

Rules:
1. Remove personal background, stories, and context
2. Keep only the actual request/question
3. Make it concise and searchable
4. Just output the cleaned query, nothing else"""


# 响应解析


def parse_clean_response(response: str) -> Optional[str]:
    """解析 LLM 清洗后的查询

    Returns:
        清洗后的查询文本，解析失败返回 None（回退到原始查询）
    """
    if not response or not response.strip():
        return None

    cleaned = response.strip().strip('"').strip("'")
    if len(cleaned) < 10:
        return None
    return cleaned


# 任务构建


def build_tasks(
    train_shots: Dict[str, List[Dict[str, str]]],
    target_docids: Optional[set[int]] = None,
) -> List[Task]:
    """从 train query-shot 数据构建清洗任务

    每个 (docid, query) 对应一个 Task。
    task_id 格式: {docid}_{query_hash}，用于去重和断点续跑。

    Args:
        train_shots: {docid_str: [{"query": "..."}, ...]} 映射
        target_docids: 目标 docid 集合，None 表示全量

    Returns:
        Task 列表
    """
    tasks: List[Task] = []
    seen_hashes: set[str] = set()  # 全局 query 去重

    for docid_str, examples in train_shots.items():
        docid = int(docid_str)

        # 如果指定了目标 docid，过滤
        if target_docids is not None and docid not in target_docids:
            continue

        # 提取不重复的查询
        unique_queries = list(set(ex.get("query", "") for ex in examples if ex.get("query")))

        for query_text in unique_queries:
            # 用 query 文本的 hash 做全局去重
            query_hash = hashlib.md5(query_text.encode()).hexdigest()[:8]
            if query_hash in seen_hashes:
                continue
            seen_hashes.add(query_hash)

            messages = [
                {"role": "system", "content": CLEAN_QUERY_SYSTEM_PROMPT},
                {"role": "user", "content": f"Clean this query:\n{query_text}"},
            ]

            task = Task(
                task_id=f"{docid}_{query_hash}",
                messages=messages,
                metadata={
                    "docid": docid,
                    "original_query": query_text,
                },
            )
            tasks.append(task)

    logger.info(f"构建 {len(tasks)} 条 query 清洗任务, 覆盖 {len(train_shots)} 个工具")
    return tasks


# 结果聚合


def aggregate_results(
    checkpoint_path: Path,
    output_path: Path,
    train_shots: Dict[str, List[Dict[str, str]]],
) -> Dict[str, List[Dict[str, str]]]:
    """读取 Processor 的 checkpoint JSONL，按 docid 聚合并写入最终 JSONL

    对于清洗失败的查询，回退到原始查询。

    Args:
        checkpoint_path: Processor 输出的 checkpoint 文件
        output_path: 聚合后的最终 JSONL
        train_shots: 原始 train query-shot 数据（用于回退）

    Returns:
        {docid_str: [{"query": "清洗后"}, ...]} 映射
    """
    # 读取清洗结果: {(docid, query_hash): cleaned_query}
    clean_map: Dict[str, str] = {}
    with open(checkpoint_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            task = json.loads(line)
            if task.get("status", "").upper() != "SUCCESS":
                continue
            original = task.get("metadata", {}).get("original_query", "") or task.get("original_query", "")
            cleaned = task.get("result")
            if original and cleaned:
                query_hash = hashlib.md5(original.encode()).hexdigest()[:8]
                clean_map[f"{task['query_id']}_{query_hash}"] = cleaned

    # 按 docid 聚合，回退失败的查询
    grouped: Dict[str, List[Dict[str, str]]] = {}
    for docid_str, examples in train_shots.items():
        docid = int(docid_str)
        cleaned_examples = []
        for ex in examples:
            original = ex.get("query", "")
            if not original:
                continue
            query_hash = hashlib.md5(original.encode()).hexdigest()[:8]
            key = f"{docid}_{query_hash}"
            cleaned = clean_map.get(key, original)  # 回退到原始查询
            cleaned_examples.append({"query": cleaned})
        if cleaned_examples:
            grouped[docid_str] = cleaned_examples

    # 写入最终 JSONL
    with open(output_path, "w", encoding="utf-8") as f:
        for docid_str in sorted(grouped, key=lambda x: int(x)):
            f.write(json.dumps({"docid": int(docid_str), "queries": grouped[docid_str]}, ensure_ascii=False) + "\n")

    total = sum(len(v) for v in grouped.values())
    logger.info(f"聚合完成: {total} 条查询, 覆盖 {len(grouped)} 个工具")
    return grouped




def main():
    parser = argparse.ArgumentParser(description="使用 LLM 清洗 train query-shot 查询")
    parser.add_argument("--input", type=str, default=None, help="输入 train query-shot JSON 文件路径")
    parser.add_argument("--output", type=str, default=None, help="输出 JSONL 文件路径")
    parser.add_argument("--limit", type=int, default=None, help="只处理前 N 条清洗任务（调试用）")
    args = parser.parse_args()

    from tool_retrieval.config import exconfig
    from tool_retrieval.llm_client.config import LLMConfig
    from tool_retrieval.llm_client.processor import Processor
    from tool_retrieval.utils.m_logging import setup_logging

    setup_logging()

    # 路径配置

    exconfig.data_dir.mkdir(parents=True, exist_ok=True)

    input_path = Path(args.input) if args.input else exconfig.data_dir / "toolbench" / "query_shot_from_sampled.jsonl"
    final_output_path = Path(args.output) if args.output else exconfig.data_dir / "toolbench" / "query_shot_from_sampled_cleaned.jsonl"
    exconfig.query_synth_runs_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_path = exconfig.query_synth_runs_dir / f".checkpoint_{final_output_path.name}"


    # 加载 train query-shot 数据 (JSONL 格式)
    logger.info(f"加载数据: {input_path}")
    train_shots = {}
    with open(input_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                item = json.loads(line)
                train_shots[str(item["docid"])] = item["queries"]
    logger.info(f"加载 {len(train_shots)} 个工具的 train query-shot")

    # 构建任务（全量 corpus，不做 test_docids 过滤）
    tasks = build_tasks(train_shots)

    if args.limit:
        tasks = tasks[: args.limit]
        logger.info(f"限制模式: 只处理前 {args.limit} 条任务")

    # 加载配置
    config = LLMConfig(max_concurrency=20, timeout=120)

    # Processor：自动断点续跑
    processor = Processor(
        config,
        output_file=str(checkpoint_path),
        result_parser=parse_clean_response,
    )
    processor.add_tasks(tasks)
    processor.run()

    stats = processor.get_stats()
    logger.info(f"Processor 完成: {stats}")

    # 聚合 checkpoint → 最终 JSONL
    results = aggregate_results(checkpoint_path, final_output_path, train_shots)

    # 清理 checkpoint 文件
    # checkpoint_path.unlink(missing_ok=True)

    total = sum(len(v) for v in results.values())
    logger.info(f"输出文件: {final_output_path}")


if __name__ == "__main__":
    main()
