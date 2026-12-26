"""
通过 LLM 为每个工具合成 query-shot 查询示例（冷启动方案）

使用 Processor 统一管理并发、限速、重试和断点续跑。
每个文档的 3 条 query 全部完成后，追加写入最终 JSONL。

包含：
- Prompt 构建 (_build_queryshot_generation_prompt)
- 响应解析 (parse_query_response)
- 任务构建 (build_tasks)
- 命令行入口 (main)
"""

from __future__ import annotations

import argparse
import json
import logging
import re
from pathlib import Path
from typing import Dict, List, Optional

from tool_retrieval.dataset import Document
from tool_retrieval.llm_client.models import Task

logger = logging.getLogger(__name__)

# Prompt 模板

_QUERYSHOT_SYSTEM_PROMPT = """You are a user query generator. Given an API's information, generate ONE realistic user query that would need this API.

Requirements:
1. The query should be a natural language question from a user
2. The query should be specific enough to retrieve this API
3. Just output the query text, nothing else"""

# 不同角度的提示，用于生成多样化的查询
QUERY_HINTS = [
    "",  # 无提示，自由生成
    "\nFocus on the main function of this API.",
    "\nThink about a specific use case or scenario.",
]


def _build_queryshot_generation_prompt(doc: Document, hint: str = "") -> List[Dict[str, str]]:
    """构建 LLM 生成单个 query-shot 的 prompt

    Args:
        doc: 文档对象
        hint: 可选提示，用于生成不同角度的查询
    """
    required_params = ", ".join([p.get("name", "") for p in doc.required_parameters if p.get("name")]) or "None"
    optional_params = ", ".join([p.get("name", "") for p in doc.optional_parameters if p.get("name")]) or "None"

    user_prompt = f"""API Information:
- Tool: {doc.tool_name}
- API: {doc.api_name}
- Category: {doc.category_name}
- Description: {doc.api_description or "No description available"}
- Required Parameters: {required_params}
- Optional Parameters: {optional_params}
- Method: {doc.method}
{hint}

Generate ONE user query that would need this API:"""

    return [
        {"role": "system", "content": _QUERYSHOT_SYSTEM_PROMPT},
        {"role": "user", "content": user_prompt},
    ]


# 响应解析


def parse_query_response(response: str) -> Optional[str]:
    """解析 LLM 生成的单个查询

    支持多种格式：
    - 纯文本查询
    - 带引号的查询: "query" 或 'query'
    - JSON 字符串: "query"

    Returns:
        解析后的查询文本，失败返回 None
    """
    if not response or not response.strip():
        return None

    response = response.strip()

    # 1. 尝试解析为 JSON 字符串
    try:
        query = json.loads(response)
        if isinstance(query, str) and len(query.strip()) > 5:
            return query.strip()
    except json.JSONDecodeError:
        pass

    # 2. 尝试提取引号内的内容
    quoted_match = re.search(r'^["\'](.+?)["\']\s*$', response, re.DOTALL)
    if quoted_match:
        query = quoted_match.group(1).strip()
        if len(query) > 5:
            return query

    # 3. 清理常见前缀和后缀
    cleaned = response
    cleaned = re.sub(r"^\d+[\.\)]\s*", "", cleaned)
    cleaned = cleaned.strip("\"'")
    cleaned = cleaned.rstrip(".")
    cleaned = cleaned.strip()

    if len(cleaned) > 10:
        return cleaned

    return None


# 任务构建


def build_tasks(
    documents: List[Document],
    num_queries: int = 3,
) -> List[Task]:
    """为每个文档构建 num_queries 个 Task

    每个 Task 对应一次 LLM 调用，生成一条查询。
    task_id 格式: {docid}_{query_idx}，用于断点续跑去重。

    Args:
        documents: 文档列表
        num_queries: 每个 API 生成的查询数量

    Returns:
        Task 列表
    """
    tasks: List[Task] = []

    for doc in documents:
        for i in range(num_queries):
            hint = QUERY_HINTS[i % len(QUERY_HINTS)]
            messages = _build_queryshot_generation_prompt(doc, hint=hint)

            task = Task(
                task_id=f"{doc.docid}_{i}",
                messages=messages,
                metadata={
                    "docid": doc.docid,
                    "query_idx": i,
                    "tool_name": doc.tool_name,
                    "api_name": doc.api_name
                }
            )
            tasks.append(task)

    logger.info(f"构建 {len(tasks)} 条 query 合成任务, 覆盖 {len(documents)} 个文档")
    return tasks


# 聚合写入：从 checkpoint JSONL 聚合到最终 JSONL


def _load_checkpoint_as_dict(path: Path) -> Dict[int, List[Dict[str, str]]]:
    """读取 Processor 的 checkpoint JSONL，按 docid 聚合

    Returns:
        {docid: [{"query": "..."}, ...]} 映射
    """
    grouped: Dict[int, List[Dict[str, str]]] = {}
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            task = json.loads(line)
            if task.get("status", "").upper() != "SUCCESS":
                continue
            docid = int(task["query_id"])
            query_text = task.get("result")
            if query_text:
                grouped.setdefault(docid, []).append({"query": query_text})
    return grouped


def aggregate_checkpoint_to_jsonl(checkpoint_path: Path, output_path: Path) -> Dict[int, List[Dict[str, str]]]:
    """将 Processor 的 checkpoint JSONL 聚合写入最终 JSONL

    Args:
        checkpoint_path: Processor 输出的 checkpoint 文件
        output_path: 聚合后的最终 JSONL

    Returns:
        {docid: [{"query": "..."}, ...]} 映射
    """
    grouped = _load_checkpoint_as_dict(checkpoint_path)

    with open(output_path, "w", encoding="utf-8") as f:
        for docid in sorted(grouped):
            f.write(json.dumps({"docid": docid, "queries": grouped[docid]}, ensure_ascii=False) + "\n")

    total = sum(len(v) for v in grouped.values())
    logger.info(f"聚合完成: {total} 条查询, 覆盖 {len(grouped)} 个文档")
    return grouped




def main():
    parser = argparse.ArgumentParser(description="使用 LLM 为每个工具合成 query-shot 查询示例")
    parser.add_argument("--data_dir", type=str, default=None,
                        help="ToolBench 数据目录（默认使用 data/toolbench/G1）")
    parser.add_argument("--output", type=str, default=None,
                        help="输出 JSONL 文件路径（默认 exconfig.data_dir/query_shot_from_synth.jsonl）")
    parser.add_argument("--num_queries", type=int, default=3,
                        help="每个 API 生成的查询数量（默认 3）")
    parser.add_argument("--test_only", action="store_true", default=False,
                        help="仅为测试集中的 API 生成查询（默认关闭，处理全量 corpus）")
    parser.add_argument("--limit", type=int, default=None,
                        help="只处理前 N 个文档（调试用）")
    args = parser.parse_args()


    from tool_retrieval.config import exconfig
    from tool_retrieval.llm_client.config import LLMConfig
    from tool_retrieval.llm_client.processor import Processor
    from tool_retrieval.utils.utils import load_and_prepare_data
    from tool_retrieval.utils.m_logging import setup_logging

    setup_logging()

    # 路径配置

    data_dir = args.data_dir or str(exconfig.toolbench_dir)
    exconfig.data_dir.mkdir(parents=True, exist_ok=True)

    # 最终输出（每行一个 docid + queries 列表）
    final_output_path = Path(args.output) if args.output else exconfig.data_dir / "query_shot_from_synth.jsonl"
    # Processor checkpoint 文件（隐藏前缀，临时使用）
    exconfig.query_synth_runs_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_path = exconfig.query_synth_runs_dir / f".checkpoint_{final_output_path.name}"


    logger.info(f"加载数据: {data_dir}")
    docids, doc_texts, query_ids, query_texts, qrels, corpus = load_and_prepare_data(data_dir)

    # 确定目标文档
    if args.test_only:
        test_docids = set()
        for doc_list in qrels.values():
            test_docids.update(doc_list)
        target_docids = sorted(did for did in test_docids if did in corpus)
    else:
        target_docids = sorted(did for did in docids if did in corpus)

    if args.limit:
        target_docids = target_docids[: args.limit]
        logger.info(f"限制模式: 只处理前 {args.limit} 个文档")

    # 构建文档列表
    documents = [corpus[did] for did in target_docids]
    logger.info(f"目标文档数: {len(documents)}")

    # 构建任务
    tasks = build_tasks(documents, num_queries=args.num_queries)

    # 加载配置
    config = LLMConfig(max_concurrency=20, timeout=120)

    # Processor：自动断点续跑（checkpoint 文件存在则跳过已完成的 task_id）
    processor = Processor(
        config,
        output_file=str(checkpoint_path),
        result_parser=parse_query_response,
    )
    processor.add_tasks(tasks)
    processor.run()

    stats = processor.get_stats()
    logger.info(f"Processor 完成: {stats}")

    # 聚合 checkpoint → 最终 JSONL
    results = aggregate_checkpoint_to_jsonl(checkpoint_path, final_output_path)

    # 清理 checkpoint 文件
    # checkpoint_path.unlink(missing_ok=True)

    total = sum(len(v) for v in results.values())
    success = len(results)
    logger.info(f"输出文件: {final_output_path}")


if __name__ == "__main__":
    main()
