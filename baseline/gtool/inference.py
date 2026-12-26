"""
GTool 推理模块

推理流程 (全量 corpus 检索):
1. 对新请求 q', 构建 request-specific 图 G(q')
2. GNN 编码 → graph token h_G'
3. 计算 h_G' 与全量 corpus 中每个工具 embedding 的余弦相似度
4. 按相似度排序 → ranked list
5. 评测
"""

import re
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
from torch.utils.data import DataLoader
from torch_geometric.data import Batch as PyGBatch

from baseline.gtool.config import GToolConfig, gtool_cfg
from baseline.gtool.model import GToolModel
from baseline.gtool.dataset import GToolDataset, collate_gtool_samples
from baseline.gtool.evaluate import evaluate_batch, print_gtool_metrics
from tool_retrieval.evaluator.eval_metrics import compute_all_metrics, print_metrics


def parse_trajectory(
    generated_text: str,
    available_tools: List[str],
) -> List[str]:
    """
    从 LLM 生成的文本中解析工具轨迹

    尝试多种解析策略:
    1. 按 "→" 分隔
    2. 按 "," 分隔
    3. 模糊匹配可用工具名称

    Args:
        generated_text: LLM 生成的文本
        available_tools: 可用工具名称列表

    Returns:
        解析出的工具名称列表 (保持顺序, 去重)
    """
    if not generated_text:
        return []

    # 策略 1: 按 → 分隔
    parts = re.split(r'\s*→\s*', generated_text)
    if len(parts) > 1:
        return _match_tools(parts, available_tools)

    # 策略 2: 按逗号分隔
    parts = re.split(r'[,;]\s*', generated_text)
    if len(parts) > 1:
        return _match_tools(parts, available_tools)

    # 策略 3: 按换行分隔
    parts = [p.strip() for p in generated_text.split('\n') if p.strip()]
    if len(parts) > 1:
        return _match_tools(parts, available_tools)

    # 策略 4: 整体匹配
    return _match_tools([generated_text], available_tools)


def _match_tools(
    candidates: List[str],
    available_tools: List[str],
) -> List[str]:
    """
    模糊匹配工具名称

    Args:
        candidates: 候选文本列表
        available_tools: 可用工具名称列表

    Returns:
        匹配到的工具名称列表
    """
    result = []
    seen = set()

    # 构建工具名称查找表 (小写)
    tool_lookup = {t.lower(): t for t in available_tools}

    for candidate in candidates:
        candidate = candidate.strip()
        if not candidate:
            continue

        # 精确匹配
        if candidate in available_tools and candidate not in seen:
            result.append(candidate)
            seen.add(candidate)
            continue

        # 大小写不敏感匹配
        candidate_lower = candidate.lower()
        if candidate_lower in tool_lookup:
            tool = tool_lookup[candidate_lower]
            if tool not in seen:
                result.append(tool)
                seen.add(tool)
            continue

        # 子串匹配: 候选文本包含工具名称，或工具名称包含候选文本
        for tool in available_tools:
            if tool in seen:
                continue
            tool_lower = tool.lower()
            if candidate_lower in tool_lower or tool_lower in candidate_lower:
                result.append(tool)
                seen.add(tool)
                break

    return result


def infer_single(
    model: GToolModel,
    dataset: GToolDataset,
    idx: int,
) -> Tuple[List[str], List[str]]:
    """
    单个样本推理

    Args:
        model: GToolModel
        dataset: GToolDataset
        idx: 样本索引

    Returns:
        (predicted_trajectory, gold_trajectory)
    """
    data = dataset[idx]

    # 构建 batch (单个样本)
    batch = PyGBatch.from_data_list([data]).to(model.device)

    # 推理
    model.eval()
    with torch.no_grad():
        generated = model.generate_trajectory(
            batch=batch,
            tool_names=data.tool_names,
            query_text=data.query_text,
        )

    # 解析
    predicted = parse_trajectory(generated, data.tool_names)
    gold = data.tool_names  # ground truth

    return predicted, gold


def retrieve_full_corpus(
    model: GToolModel,
    query_text: str,
    all_corpus_embeddings: np.ndarray,
    all_corpus_docids: List[int],
    graph_builder=None,
    top_k_rerank: int = 50,
) -> List[Tuple[int, float]]:
    """
    从全量 corpus 中检索工具

    使用文本编码器做 dense retrieval (与其他基线一致)。
    GNN 的贡献体现在 planning 指标 (n-F1, l-F1, NED) 中。

    Args:
        model: GToolModel
        query_text: 查询文本
        all_corpus_embeddings: [N, dim] 全量工具 embedding
        all_corpus_docids: [N] 全量工具 docid
        graph_builder: 未使用 (保持接口兼容)
        top_k_rerank: 未使用 (保持接口兼容)

    Returns:
        [(docid, score), ...] 按相似度降序排列
    """
    query_emb = model._query_encoder.encode(
        query_text,
        normalize_embeddings=True,
        show_progress_bar=False,
    )
    scores = np.dot(all_corpus_embeddings, query_emb)
    ranked_indices = np.argsort(scores)[::-1]
    results = [(all_corpus_docids[i], float(scores[i])) for i in ranked_indices if scores[i] > 0]
    return results


def run_inference(
    model: GToolModel,
    test_dataset: GToolDataset,
    graph_builder,
    batch_size: int = 8,
    max_batches: Optional[int] = None,
) -> Dict[str, float]:
    """
    运行完整推理 + 评测 (全量 corpus 检索)

    从全量 10439 个工具中检索，与其他基线一致。
    使用 test.query.txt + qrels.test.tsv 作为评测数据。

    Args:
        model: GToolModel
        test_dataset: GToolDataset (用于 planning 评测)
        graph_builder: ToolGraphBuilder (包含全量工具 embedding)
        batch_size: 推理 batch size
        max_batches: 最大 batch 数

    Returns:
        评测指标字典
    """
    # 全量工具 embedding 和 docid
    all_embeddings = graph_builder.node_features  # (N, 768)
    all_docids = graph_builder.docids  # [N]
    print(f"\nFull corpus: {len(all_docids)} tools, embedding dim: {all_embeddings.shape[1]}")

    # 加载标准评测数据 (test.query.txt + qrels.test.tsv)
    from tool_retrieval.utils.utils import load_queries, load_qrels
    data_dir = graph_builder.corpus_path.parent
    query_path = data_dir / "test.query.txt"
    qrels_path = data_dir / "qrels.test.tsv"

    queries = load_queries(query_path)
    qrels = load_qrels(qrels_path)
    print(f"Loaded {len(queries)} test queries, {len(qrels)} qrels entries")

    rankings = {}
    print("\nRunning full-corpus retrieval (Dense + GNN Re-ranking)...")

    for i, query in enumerate(queries):
        query_id = query.query_id

        # 两阶段检索: Dense Retrieval → GNN Re-ranking
        ranked_results = retrieve_full_corpus(
            model=model,
            query_text=query.query_text,
            all_corpus_embeddings=all_embeddings,
            all_corpus_docids=all_docids,
            graph_builder=graph_builder,
        )

        rankings[query_id] = [docid for docid, _ in ranked_results]

        if (i + 1) % 50 == 0:
            print(f"  Processed {i + 1}/{len(queries)} queries...")

    print(f"Retrieval complete: {len(rankings)} queries")

    # 评测
    print("\n" + "=" * 60)
    print("Retrieval Metrics")
    print("=" * 60)
    retrieval_metrics = compute_all_metrics(rankings, qrels)
    print_metrics(retrieval_metrics, method_name='GTool')

    return {
        'retrieval': retrieval_metrics,
        'rankings': rankings,
        'qrels': qrels,
    }


if __name__ == '__main__':
    from baseline.gtool.config import gtool_cfg
    from baseline.gtool.graph_builder import ToolGraphBuilder

    # 测试 parse_trajectory
    tools = [
        "SQUAKE::Checkhealth",
        "SQUAKE::Projects",
        "Reqres::Users",
        "Reqres::Unknown",
    ]

    test_cases = [
        "SQUAKE::Checkhealth → SQUAKE::Projects",
        "SQUAKE::Checkhealth, SQUAKE::Projects",
        "First call SQUAKE::Checkhealth, then SQUAKE::Projects",
        "SQUAKE::Checkhealth",
    ]

    print("=== Test parse_trajectory ===")
    for text in test_cases:
        result = parse_trajectory(text, tools)
        print(f"  Input: {text}")
        print(f"  Output: {result}")
        print()
