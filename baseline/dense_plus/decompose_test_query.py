"""
测试集查询分解脚本

使用 LLM 将测试集中的复杂查询分解为多个独立子步骤。
每个子步骤对应一个工具需求，用于后续的分解检索。

使用 Processor 统一管理并发、限速、重试和断点续跑。
"""

from __future__ import annotations

import argparse
import json
import logging
import re
from pathlib import Path
from typing import Dict, List, Optional

from tool_retrieval.llm_client.models import Task

logger = logging.getLogger(__name__)

# Prompt 模板

_DECOMPOSE_SYSTEM_PROMPT = """You are a query decomposition assistant. Given a user query that may require multiple tools/APIs, break it down into independent sub-tasks.

Each sub-task should represent a single tool/API call needed to fulfill the user's request.

Output ONLY a JSON object in this exact format:
{"steps": ["step 1 description", "step 2 description", ...]}

Rules:
1. Each step should be a concise description of ONE specific action
2. Steps should be independent and self-contained
3. Include relevant details (parameters, values) from the original query
4. If the query only needs one tool, output a single step
5. Do NOT include any text outside the JSON object"""

# Few-shot 示例，引导 LLM 输出格式
_DECOMPOSE_FEW_SHOT = """Here are examples:

Query: "I want to explore Instagram profiles related to user ID 18527. Also, provide me with the media this user has been tagged in."
{"steps": ["get related profiles for user ID 18527", "get media tagged in by user ID 18527"]}

Query: "Check if the URL 'https://friendwebsite.com' is a known phishing attempt and give me the statistics about the Exerra Phishing API."
{"steps": ["Check if the URL 'https://friendwebsite.com' is a known phishing attempt", "Get statistics about the Exerra Phishing API"]}

Query: "Convert 500 AUD to all available currencies and get the names and symbols of the exchange rates. Additionally, provide me with the current bitcoin and altcoin prices."
{"steps": ["Convert 500 AUD to all available currencies", "Get the names and symbols of exchange rates", "Fetch current bitcoin and altcoin prices"]}"""


def _build_decompose_prompt(query_text: str) -> List[Dict[str, str]]:
    """构建查询分解的 prompt

    Args:
        query_text: 原始查询文本

    Returns:
        消息列表
    """
    user_prompt = f"""{_DECOMPOSE_FEW_SHOT}

Now decompose this query:
"{query_text}"

Output:"""

    return [
        {"role": "system", "content": _DECOMPOSE_SYSTEM_PROMPT},
        {"role": "user", "content": user_prompt},
    ]


# 响应解析


def parse_decompose_response(response: str) -> Optional[List[str]]:
    """解析 LLM 返回的分解结果

    Args:
        response: LLM 原始响应

    Returns:
        步骤列表，解析失败返回 None
    """
    if not response or not response.strip():
        return None

    response = response.strip()

    # 1. 尝试直接解析 JSON
    try:
        data = json.loads(response)
        if isinstance(data, dict) and "steps" in data:
            steps = data["steps"]
            if isinstance(steps, list) and all(isinstance(s, str) for s in steps):
                return [s.strip() for s in steps if s.strip()]
    except json.JSONDecodeError:
        pass

    # 2. 尝试提取 JSON 块（可能被 markdown 包裹）
    json_match = re.search(r'\{[^{}]*"steps"\s*:\s*\[.*?\]\s*\}', response, re.DOTALL)
    if json_match:
        try:
            data = json.loads(json_match.group())
            steps = data.get("steps", [])
            if isinstance(steps, list) and all(isinstance(s, str) for s in steps):
                return [s.strip() for s in steps if s.strip()]
        except json.JSONDecodeError:
            pass

    # 3. 尝试提取引号内的步骤列表
    steps_match = re.search(r"\[(.*?)\]", response, re.DOTALL)
    if steps_match:
        try:
            steps_str = f"[{steps_match.group(1)}]"
            steps = json.loads(steps_str)
            if isinstance(steps, list) and all(isinstance(s, str) for s in steps):
                return [s.strip() for s in steps if s.strip()]
        except json.JSONDecodeError:
            pass

    # 4. 最后兜底：按行拆分，每行作为一个步骤
    lines = [line.strip() for line in response.split("\n") if line.strip()]
    # 过滤掉明显不是步骤的行
    lines = [re.sub(r"^\d+[\.\)]\s*", "", line) for line in lines]
    lines = [line.strip('"').strip("'") for line in lines]
    lines = [line for line in lines if len(line) > 5]

    if lines:
        return lines

    return None


# 任务构建


def build_tasks(
    query_ids: List[int],
    query_texts: List[str],
) -> List[Task]:
    """为每个测试查询构建分解任务

    Args:
        query_ids: 查询 ID 列表
        query_texts: 查询文本列表

    Returns:
        Task 列表
    """
    tasks: List[Task] = []

    for qid, qtext in zip(query_ids, query_texts):
        messages = _build_decompose_prompt(qtext)

        task = Task(task_id=f"decompose_{qid}", messages=messages, metadata={"query_id": qid, "query_text": qtext})
        tasks.append(task)

    logger.info(f"构建 {len(tasks)} 条查询分解任务")
    return tasks


# 结果聚合


def aggregate_checkpoint_to_jsonl(
    checkpoint_path: Path,
    output_path: Path,
    query_texts: Dict[int, str],
) -> List[Dict]:
    """将 Processor 的 checkpoint 聚合为最终 JSONL

    Args:
        checkpoint_path: Processor 输出的 checkpoint 文件
        output_path: 聚合后的最终 JSONL
        query_texts: {query_id: query_text} 映射

    Returns:
        分解结果列表
    """
    results = []

    with open(checkpoint_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            task = json.loads(line)
            if task.get("status", "").upper() != "SUCCESS":
                continue
            qid = int(task["query_id"])
            steps = task.get("result")
            if steps and isinstance(steps, list):
                results.append(
                    {
                        "query_id": qid,
                        "query_text": query_texts.get(qid, ""),
                        "steps": steps,
                    }
                )

    # 按 query_id 排序
    results.sort(key=lambda x: x["query_id"])

    with open(output_path, "w", encoding="utf-8") as f:
        for item in results:
            f.write(json.dumps(item, ensure_ascii=False) + "\n")

    logger.info(f"聚合完成: {len(results)} 条查询分解结果")
    return results




def main():
    parser = argparse.ArgumentParser(description="使用 LLM 将测试集查询分解为子步骤")
    parser.add_argument("--data_dir", type=str, default=None, help="数据目录（默认使用 exconfig.data_dir）")
    parser.add_argument("--output", type=str, default=None, help="输出 JSONL 文件路径（默认 data/test_decomposed.jsonl）")
    parser.add_argument("--limit", type=int, default=None, help="只处理前 N 条查询（调试用）")
    args = parser.parse_args()

    from tool_retrieval.config import exconfig
    from tool_retrieval.llm_client.config import LLMConfig
    from tool_retrieval.llm_client.processor import Processor
    from tool_retrieval.utils.utils import load_and_prepare_data
    from tool_retrieval.utils.m_logging import setup_logging

    setup_logging()

    # 路径配置

    data_dir = Path(args.data_dir) if args.data_dir else exconfig.toolbench_dir
    exconfig.data_dir.mkdir(parents=True, exist_ok=True)

    output_path = Path(args.output) if args.output else exconfig.data_dir / "test_decomposed.jsonl"
    exconfig.query_synth_runs_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_path = exconfig.query_synth_runs_dir / f".checkpoint_{output_path.name}"


    # 加载测试集数据
    logger.info(f"加载测试集数据: {data_dir}")
    docids, doc_texts, query_ids, query_texts, qrels, corpus = load_and_prepare_data(str(data_dir))

    # 构建 query_id -> query_text 映射
    query_text_map = {qid: qtext for qid, qtext in zip(query_ids, query_texts)}

    if args.limit:
        query_ids = query_ids[: args.limit]
        query_texts = query_texts[: args.limit]
        logger.info(f"限制模式: 只处理前 {args.limit} 条查询")

    logger.info(f"测试集查询数: {len(query_ids)}")

    # 构建任务
    tasks = build_tasks(query_ids, query_texts)

    # 加载 LLM 配置
    config = LLMConfig(max_concurrency=20, timeout=120)

    # Processor：自动断点续跑
    processor = Processor(
        config,
        output_file=str(checkpoint_path),
        result_parser=parse_decompose_response,
    )
    processor.add_tasks(tasks)
    processor.run()

    stats = processor.get_stats()
    logger.info(f"Processor 完成: {stats}")

    # 聚合 checkpoint → 最终 JSONL
    results = aggregate_checkpoint_to_jsonl(checkpoint_path, output_path, query_text_map)

    success = len(results)
    total_steps = sum(len(r["steps"]) for r in results)
    logger.info(f"最终结果: {success}/{len(query_ids)} 条查询成功分解, 共 {total_steps} 个子步骤")
    logger.info(f"平均步骤数: {total_steps / max(success, 1):.1f}")
    logger.info(f"输出文件: {output_path}")


if __name__ == "__main__":
    main()
