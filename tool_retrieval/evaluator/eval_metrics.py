"""
计算信息检索指标。

以下指标只统计同时出现在 qrels 和 rankings 中的查询。
缺少排名记录的查询会被跳过，存在记录但排名列表为空的查询仍计入分母。
"""

import csv
import math


def compute_mrr(rankings: dict[int, list[int]], qrels: dict[int, list[int]], k: int) -> float:
    """
    计算MRR (Mean Reciprocal Rank)

    Args:
        rankings: query_id -> 排序后的docid列表
        qrels: query_id -> 相关docid列表
        k: 考虑前k个结果

    Returns:
        MRR@k值
    """
    mrr_sum = 0.0
    num_queries = 0

    for query_id, relevant_docs in qrels.items():
        if query_id not in rankings:
            continue

        ranked_list = rankings[query_id][:k]
        num_queries += 1

        for rank, docid in enumerate(ranked_list, 1):
            if docid in relevant_docs:
                mrr_sum += 1.0 / rank
                break

    return mrr_sum / num_queries if num_queries > 0 else 0.0


def compute_recall_at_k(rankings: dict[int, list[int]], qrels: dict[int, list[int]], k: int) -> float:
    """
    计算Recall@K

    Args:
        rankings: query_id -> 排序后的docid列表
        qrels: query_id -> 相关docid列表
        k: 考虑前k个结果

    Returns:
        Recall@k值
    """
    recall_sum = 0.0
    num_queries = 0

    for query_id, relevant_docs in qrels.items():
        if query_id not in rankings:
            continue

        ranked_list = rankings[query_id][:k]
        num_queries += 1

        retrieved_relevant = len(set(ranked_list) & set(relevant_docs))
        recall_sum += retrieved_relevant / len(relevant_docs)

    return recall_sum / num_queries if num_queries > 0 else 0.0


def compute_precision_at_k(rankings: dict[int, list[int]], qrels: dict[int, list[int]], k: int) -> float:
    """
    计算Precision@K

    Args:
        rankings: query_id -> 排序后的docid列表
        qrels: query_id -> 相关docid列表
        k: 考虑前k个结果

    Returns:
        Precision@k值
    """
    precision_sum = 0.0
    num_queries = 0

    for query_id, relevant_docs in qrels.items():
        if query_id not in rankings:
            continue

        ranked_list = rankings[query_id][:k]
        num_queries += 1

        retrieved_relevant = len(set(ranked_list) & set(relevant_docs))
        precision_sum += retrieved_relevant / k

    return precision_sum / num_queries if num_queries > 0 else 0.0


def compute_ndcg_at_k(rankings: dict[int, list[int]], qrels: dict[int, list[int]], k: int) -> float:
    """
    计算NDCG@K (Normalized Discounted Cumulative Gain)

    Args:
        rankings: query_id -> 排序后的docid列表
        qrels: query_id -> 相关docid列表
        k: 考虑前k个结果

    Returns:
        NDCG@k值
    """
    ndcg_sum = 0.0
    num_queries = 0

    for query_id, relevant_docs in qrels.items():
        if query_id not in rankings:
            continue

        ranked_list = rankings[query_id][:k]
        num_queries += 1

        # 计算DCG
        dcg = 0.0
        for rank, docid in enumerate(ranked_list, 1):
            if docid in relevant_docs:
                dcg += 1.0 / math.log2(rank + 1)

        # 计算IDCG (理想情况下的DCG)
        idcg = 0.0
        for rank in range(1, min(len(relevant_docs), k) + 1):
            idcg += 1.0 / math.log2(rank + 1)

        # 计算NDCG
        if idcg > 0:
            ndcg_sum += dcg / idcg

    return ndcg_sum / num_queries if num_queries > 0 else 0.0


def compute_map(rankings: dict[int, list[int]], qrels: dict[int, list[int]]) -> float:
    """
    计算MAP (Mean Average Precision)

    Args:
        rankings: query_id -> 排序后的docid列表
        qrels: query_id -> 相关docid列表

    Returns:
        MAP值
    """
    ap_sum = 0.0
    num_queries = 0

    for query_id, relevant_docs in qrels.items():
        if query_id not in rankings:
            continue

        ranked_list = rankings[query_id]
        num_queries += 1

        # 计算Average Precision
        precision_sum = 0.0
        num_relevant = 0

        for rank, docid in enumerate(ranked_list, 1):
            if docid in relevant_docs:
                num_relevant += 1
                precision_sum += num_relevant / rank

        if len(relevant_docs) > 0:
            ap_sum += precision_sum / len(relevant_docs)

    return ap_sum / num_queries if num_queries > 0 else 0.0


def compute_pass_rate(rankings: dict[int, list[int]], qrels: dict[int, list[int]], k: int) -> float:
    """
    计算 PassRate@K。仅统计有排名记录的查询，若前 K 项覆盖全部相关 API，则该查询通过。

    pass@k = (1/|Q|) * sum_q I(Φ(q) ⊆ Ψ^k(q))

    Args:
        rankings: query_id -> 排序后的 docid 列表
        qrels: query_id -> 相关 docid 列表
        k: 考虑前 k 个结果

    Returns:
        PassRate@k 值
    """
    if not qrels:
        return 0.0

    pass_count = 0
    total = 0

    for query_id, relevant_docs in qrels.items():
        if query_id not in rankings:
            continue

        total += 1
        ranked_list = set(rankings[query_id][:k])

        # 检查所有相关文档是否都在 top-k 中
        if all(doc in ranked_list for doc in relevant_docs):
            pass_count += 1

    return pass_count / total if total > 0 else 0.0


def compute_all_metrics(
    rankings: dict[int, list[int]],
    qrels: dict[int, list[int]],
    k_values: list[int] = None,
    metric_names: list[str] = None,
) -> dict[str, float]:
    """
    按配置计算各截断位置的检索指标

    Args:
        rankings: query_id -> 排序后的docid列表
        qrels: query_id -> 相关docid列表
        k_values: K值列表，默认从 exconfig.eval.k_values 读取
        metric_names: 指标名称列表，默认从 exconfig.eval.metric_names 读取

    Returns:
        指标名称 -> 值的映射
    """
    from tool_retrieval.config import exconfig

    if k_values is None:
        k_values = exconfig.eval.k_values
    if metric_names is None:
        metric_names = exconfig.eval.metric_names

    # 指标名称 -> 计算函数（接收 rankings, qrels, k）
    metric_fns = {
        "Recall": compute_recall_at_k,
        "Precision": compute_precision_at_k,
        "NDCG": compute_ndcg_at_k,
        "PassRate": compute_pass_rate,
    }

    metrics = {}
    for name in metric_names:
        fn = metric_fns.get(name)
        if fn is None:
            raise ValueError(f"未知指标: {name}，可选: {list(metric_fns)}")
        for k in k_values:
            metrics[f"{name}@{k}"] = fn(rankings, qrels, k)

    return metrics


def print_metrics(metrics: dict[str, float], method_name: str = "") -> None:
    """
    打印评估指标（横向表格格式，方便对比）

    Args:
        metrics: 指标名称 -> 值的映射
        method_name: 方法名称
    """
    # 按固定顺序排列指标（@5 @10 @20）
    ordered_metrics = _ordered_keys(metrics)

    # 计算列宽
    col_width = 13

    # 打印表头
    print("\n" + "=" * (15 + col_width * len(ordered_metrics) + 5))
    if method_name:
        print(f"Method: {method_name}")
        print("-" * (15 + col_width * len(ordered_metrics) + 5))

    # 打印指标名称行
    header = f"{'Metric':<15}"
    for m in ordered_metrics:
        header += f"{m:>{col_width}}"
    print(header)
    print("-" * (15 + col_width * len(ordered_metrics) + 5))

    # 打印指标值行
    values = f"{'Value':<15}"
    for m in ordered_metrics:
        values += f"{metrics[m]:>{col_width}.4f}"
    print(values)
    print("=" * (15 + col_width * len(ordered_metrics) + 5))


def print_comparison_table(all_metrics: dict[str, dict[str, float]]) -> None:
    """
    打印多个方法的对比表格

    Args:
        all_metrics: 方法名 -> 指标映射的字典
    """
    if not all_metrics:
        return

    # 获取第一个方法的指标作为参考
    first_metrics = next(iter(all_metrics.values()))
    ordered_metrics = _ordered_keys(first_metrics)

    # 计算列宽
    method_width = max(len(name) for name in all_metrics.keys()) + 2
    col_width = 13

    # 打印表头
    total_width = method_width + col_width * len(ordered_metrics)
    print("\n" + "=" * total_width)
    print("Comparison Table")
    print("=" * total_width)

    # 打印指标名称行
    header = f"{'Method':<{method_width}}"
    for m in ordered_metrics:
        header += f"{m:>{col_width}}"
    print(header)
    print("-" * total_width)

    # 打印每个方法的指标值
    for method_name, metrics in all_metrics.items():
        row = f"{method_name:<{method_width}}"
        for m in ordered_metrics:
            row += f"{metrics[m]:>{col_width}.4f}"
        print(row)

    print("=" * total_width)


def _ordered_keys(metrics: dict[str, float]) -> list[str]:
    """按@5 @10 @20顺序排列指标键"""
    from tool_retrieval.config import exconfig

    return [k for k in exconfig.eval.metric_order if k in metrics]


def save_metrics(metrics: dict[str, float], output_path: str, name: str = ""):
    """
    保存评估指标到CSV文件

    Args:
        metrics: 指标名称 -> 值的映射
        output_path: 输出文件路径
        name: 方法名称
    """
    keys = _ordered_keys(metrics)
    with open(output_path, "w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["Method"] + keys)
        writer.writerow([name] + [f"{metrics[k]:.4f}" for k in keys])


def append_metrics(
    output_path: str,
    method_name: str,
    metrics: dict[str, float],
    settings: str = "",
):
    """追加评估指标到CSV文件（用于多方法对比）"""
    from pathlib import Path

    file_exists = Path(output_path).exists()
    keys = _ordered_keys(metrics)

    with open(output_path, "a", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)

        if not file_exists:
            writer.writerow(["Method"] + keys + ["Settings"])

        writer.writerow([method_name] + [f"{metrics[k]:.4f}" for k in keys] + [settings] if settings else [])


def save_rankings(rankings: dict[int, list[int]], output_path: str, k: int) -> None:
    """
    保存检索结果到文件

    Args:
        rankings: query_id -> 排序后的docid列表
        output_path: 输出文件路径
        k: 保存前k个结果
    """
    with open(output_path, "w", encoding="utf-8") as f:
        f.write("query_id\trank\tdocid\n")
        for query_id, ranked_list in sorted(rankings.items()):
            for rank, docid in enumerate(ranked_list[:k], 1):
                f.write(f"{query_id}\t{rank}\t{docid}\n")
