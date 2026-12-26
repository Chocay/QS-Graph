"""运行模块 — 单轮执行 + 断点续写 + 数据加载"""

import logging
from pathlib import Path

from tool_retrieval.llm_client.config import LLMConfig
from tool_retrieval.llm_client.processor import Processor

from .aggregator import (
    aggregate_checkpoints_to_final,
    clean_failed_entries,
    get_completed_docids,
)
from .batch_builder import build_round_tasks
from .config import SynthesizerConfig
from .parser import parse_round_response
from .prompts import get_all_round_names

logger = logging.getLogger(__name__)


def load_documents(config: SynthesizerConfig) -> list:
    """根据配置加载工具文档列表

    Args:
        config: 合成器配置

    Returns:
        Document 对象列表
    """
    from tool_retrieval.dataset import get_dataset

    ds = get_dataset(config.dataset)
    all_docs = list(ds.corpus.values())
    docs = all_docs[:config.limit] if config.limit else all_docs

    return docs


def run_round(
    documents: list,
    round_id: int,
    config: SynthesizerConfig,
) -> Path:
    """执行单轮合成

    流程：
    1. 检查轮次是否已完成（子文件存在且行数足够）
    2. 构建批量任务
    3. Processor 执行（含批次级断点续写）
    4. checkpoint → 子文件

    Args:
        documents: Document 对象列表
        round_id: 轮次 ID
        config: 合成器配置

    Returns:
        checkpoint 文件路径
    """
    checkpoint_file = config.get_checkpoint_file(round_id)

    # 轮次级断点检查：checkpoint 中已成功的 docids 是否覆盖所有文档
    completed_docids = get_completed_docids(checkpoint_file)
    if len(completed_docids) >= len(documents):
        logger.info(f"已完成({len(completed_docids)}/{len(documents)}), 跳过任务")
        return checkpoint_file

    # 清除失败条目
    cleaned = clean_failed_entries(checkpoint_file)
    if cleaned > 0:
        logger.info(f"清除 {cleaned} 条失败记录，加入待处理")

    # 重新读取已完成 docids（清理后可能有变化）
    completed_docids = get_completed_docids(checkpoint_file)
    remaining_docs = [d for d in documents if str(d.docid) not in completed_docids]

    if completed_docids:
        logger.info(
            f"已完成 {len(completed_docids)} 个工具, 剩余 {len(remaining_docs)} 个待处理"
        )

    # 仅为剩余工具构建任务（task_id = round{N}_{docids_hash}）
    tasks = build_round_tasks(
        remaining_docs,
        dataset=config.dataset,
        round_id=round_id,
        batch_size=config.batch_size,
    )

    # LLM 配置
    llm_config = LLMConfig(
        max_concurrency=config.max_concurrency,
        timeout=config.timeout,
        max_tokens=config.max_tokens,
    )

    # Processor 执行
    logger.info(
        f"[开始第{round_id}轮: {len(tasks)} 个批次, "
        f"batch_size={config.batch_size}, "
        f"模型={llm_config.model}]"
    )

    processor = Processor(
        llm_config,
        output_file=str(checkpoint_file),
        result_parser=parse_round_response,
        response_format={"type": "json_object"},
    )
    processor.add_tasks(tasks)
    processor.run()

    stats = processor.get_stats()
    logger.info(f"[第{round_id}轮 Processor 完成: {stats}]")

    return checkpoint_file


def _expand_subset(dataset: str) -> list[str]:
    """如果 subset 是 group 名，展开为组内所有 task；否则返回自身。

    Args:
        dataset: 点路径，如 toolrex.web 或 toolrex.apigen
    """
    from tool_retrieval.dataset.toolrex import TREX_GROUPS, TREX_GROUP_SUBSETS

    ds, subset = dataset.split(".", 1)
    if ds == "toolrex" and subset in TREX_GROUPS:
        return list(TREX_GROUP_SUBSETS[subset])
    return [subset]


def _run_single_subset(config: SynthesizerConfig) -> Path:
    """对单个 subset 执行完整合成流程"""
    documents = load_documents(config)
    logger.info(f"数据集={config.dataset}, 工具数={len(documents)}")

    output_dir = config.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)

    checkpoint_files = []
    round_names = get_all_round_names(config.dataset)

    for round_id in range(config.num_rounds):
        round_name = round_names[round_id] if round_id < len(round_names) else f"round-{round_id}"
        logger.info(f"[第{round_id}轮: {round_name} 合成视角]")
        cp_file = run_round(documents, round_id, config)
        checkpoint_files.append(cp_file)

    final_output = config.get_final_output()
    aggregate_checkpoints_to_final(checkpoint_files, final_output)

    return final_output


def run_synthesis(config: SynthesizerConfig) -> Path | list[Path]:
    """执行合成流程

    如果 subset 是 group 名（code/web/customized），自动拆解为组内各 task 分别执行。
    """
    ds_name, subset = config.dataset.split(".", 1)
    subsets = _expand_subset(config.dataset)

    if len(subsets) == 1:
        return _run_single_subset(config)

    # group 模式：逐个 task 执行
    logger.info(f"组模式: {subset} → {subsets}")
    results = []
    for sub in subsets:
        logger.info(f"===== 开始处理: {sub} =====")
        sub_config = config.model_copy(update={"dataset": f"{ds_name}.{sub}"})
        output = _run_single_subset(sub_config)
        results.append(output)
        logger.info(f"===== 完成处理: {sub} → {output} =====")

    return results
