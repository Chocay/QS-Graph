"""
合成查询质量评估

3 步评估，每步按轮次分组 + 综合合并分析：
1. 查询-工具相似度统计
2. 检索准确率评估
3. 与真实查询分布对比

用法:
    python -m tool_retrieval.synthesizer.evaluate \
        --synth_file data/toolrex/query_shots/apibank/query_shot_from_synth.jsonl \
        --dataset toolrex.apibank
"""

import argparse
import json
import logging
from collections import defaultdict
from pathlib import Path

import numpy as np

logger = logging.getLogger(__name__)


# 数据加载


def load_synth_queries(path: Path) -> dict[str, list[dict]]:
    """加载合成查询

    Returns:
        {docid_str: [{"query": "...", "round": 0}, ...]}
    """
    grouped = defaultdict(list)
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            item = json.loads(line)
            docid = str(item["docid"])
            for q in item["queries"]:
                grouped[docid].append(q)
    return dict(grouped)


def load_synth_queries_by_round(path: Path, num_rounds: int) -> dict[int, list[tuple[str, str]]]:
    """按轮次加载合成查询（从子文件）

    Returns:
        {round_id: [(docid, query_text), ...]}
    """
    parent = path.parent
    by_round = {}
    for r in range(num_rounds):
        round_file = parent / f".synth_round_{r}.jsonl"
        if not round_file.exists():
            continue
        entries = []
        with open(round_file, "r", encoding="utf-8") as f:
            for line in f:
                item = json.loads(line)
                entries.append((str(item["docid"]), item["query"]))
        by_round[r] = entries
    return by_round


# 嵌入编码


def encode_texts(texts: list[str], model_name: str, batch_size: int = 256) -> np.ndarray:
    """批量编码文本为归一化嵌入"""
    from tool_retrieval.utils.model_pool import get_encoder

    encoder = get_encoder(model_name)
    embeddings = encoder.encode(texts, batch_size=batch_size, normalize_embeddings=True, show_progress_bar=True)
    return np.array(embeddings, dtype=np.float32)


# Step 1: 查询-工具相似度统计


def compute_similarity_stats(
    query_embeddings: np.ndarray,
    tool_embeddings: np.ndarray,
    query_to_tool_idx: list[int],
    labels: list[str] = None,
) -> dict:
    """计算查询与目标工具的相似度统计

    Args:
        query_embeddings: 查询嵌入 (N, D)
        tool_embeddings: 工具嵌入 (M, D)
        query_to_tool_idx: 每个查询对应的目标工具索引
        labels: 可选标签（用于分组）

    Returns:
        {"stats": {...}, "similarities": [...]}
    """
    sims = []
    for i, tool_idx in enumerate(query_to_tool_idx):
        sim = float(query_embeddings[i] @ tool_embeddings[tool_idx])
        sims.append(sim)

    sims_arr = np.array(sims)
    stats = {
        "count": len(sims),
        "mean": float(np.mean(sims_arr)),
        "std": float(np.std(sims_arr)),
        "min": float(np.min(sims_arr)),
        "max": float(np.max(sims_arr)),
        "median": float(np.median(sims_arr)),
        "p25": float(np.percentile(sims_arr, 25)),
        "p75": float(np.percentile(sims_arr, 75)),
    }
    return {"stats": stats, "similarities": sims}


# Step 2: 检索准确率评估


def compute_retrieval_metrics(
    query_embeddings: np.ndarray,
    tool_embeddings: np.ndarray,
    query_to_tool_idx: list[int],
    k_values: list[int] = None,
) -> dict:
    """计算检索准确率指标

    Args:
        query_embeddings: 查询嵌入 (N, D)
        tool_embeddings: 工具嵌入 (M, D)
        query_to_tool_idx: 每个查询对应的目标工具索引
        k_values: Recall@k 的 k 值列表

    Returns:
        {"ranks": [...], "metrics": {...}}
    """
    if k_values is None:
        k_values = [1, 3, 5, 10, 20]

    # 全量检索打分
    scores = query_embeddings @ tool_embeddings.T  # (N, M)

    ranks = []
    for i, target_idx in enumerate(query_to_tool_idx):
        # 目标工具的排名（1-based）
        rank = int(np.sum(scores[i] >= scores[i, target_idx]))
        ranks.append(rank)

    ranks_arr = np.array(ranks, dtype=np.float32)

    metrics = {
        "count": len(ranks),
        "mrr": float(np.mean(1.0 / ranks_arr)),
        "mean_rank": float(np.mean(ranks_arr)),
        "median_rank": float(np.median(ranks_arr)),
    }
    for k in k_values:
        metrics[f"recall@{k}"] = float(np.mean(ranks_arr <= k))

    return {"ranks": ranks, "metrics": metrics}


# Step 3: 分布对比


def compute_distribution_comparison(
    synth_embeddings: np.ndarray,
    real_embeddings: np.ndarray,
) -> dict:
    """计算合成查询与真实查询的嵌入分布差异

    Returns:
        {"mmd": ..., "centroid_sim": ..., "avg_nn_sim": ...}
    """
    # 1. 中心点余弦相似度
    synth_centroid = np.mean(synth_embeddings, axis=0)
    real_centroid = np.mean(real_embeddings, axis=0)
    synth_centroid /= np.linalg.norm(synth_centroid) + 1e-8
    real_centroid /= np.linalg.norm(real_centroid) + 1e-8
    centroid_sim = float(synth_centroid @ real_centroid)

    # 2. 最大均值差异 (MMD) with RBF kernel
    mmd = _compute_mmd_rbf(synth_embeddings, real_embeddings)

    # 3. 平均最近邻相似度（合成查询到最近真实查询的平均距离）
    nn_sims = []
    batch_size = 256
    for i in range(0, len(synth_embeddings), batch_size):
        batch = synth_embeddings[i : i + batch_size]
        sim_matrix = batch @ real_embeddings.T  # (batch, M)
        max_sims = np.max(sim_matrix, axis=1)
        nn_sims.extend(max_sims.tolist())
    avg_nn_sim = float(np.mean(nn_sims))

    return {
        "mmd": mmd,
        "centroid_sim": centroid_sim,
        "avg_nn_sim": avg_nn_sim,
        "synth_count": len(synth_embeddings),
        "real_count": len(real_embeddings),
    }


def _compute_mmd_rbf(X: np.ndarray, Y: np.ndarray, gamma: float = None) -> float:
    """计算 MMD (Maximum Mean Discrepancy) with RBF kernel

    Args:
        X: 样本集1 (N, D)
        Y: 样本集2 (M, D)
        gamma: RBF kernel 参数，None 则自动选择
    """
    from scipy.spatial.distance import cdist

    if gamma is None:
        # median heuristic
        Z = np.vstack([X[:500], Y[:500]])
        dists = cdist(Z, Z, "sqeuclidean")
        gamma = 1.0 / (np.median(dists[dists > 0]) + 1e-8)

    XX = cdist(X, X, "sqeuclidean")
    YY = cdist(Y, Y, "sqeuclidean")
    XY = cdist(X, Y, "sqeuclidean")

    K_XX = np.exp(-gamma * XX)
    K_YY = np.exp(-gamma * YY)
    K_XY = np.exp(-gamma * XY)

    mmd_sq = K_XX.mean() + K_YY.mean() - 2 * K_XY.mean()
    return float(np.sqrt(max(mmd_sq, 0)))


# 报告输出


def print_similarity_report(results: dict[str, dict]):
    """打印相似度统计报告"""
    print("\n" + "=" * 70)
    print("Step 1: 查询-工具相似度统计")
    print("=" * 70)
    print(f"{'分组':<12} {'数量':>6} {'均值':>8} {'标准差':>8} {'最小':>8} {'中位':>8} {'最大':>8} {'P25':>8} {'P75':>8}")
    print("-" * 70)
    for name, data in results.items():
        s = data["stats"]
        print(
            f"{name:<12} {s['count']:>6} {s['mean']:>8.4f} {s['std']:>8.4f} "
            f"{s['min']:>8.4f} {s['median']:>8.4f} {s['max']:>8.4f} "
            f"{s['p25']:>8.4f} {s['p75']:>8.4f}"
        )


def print_retrieval_report(results: dict[str, dict]):
    """打印检索准确率报告"""
    print("\n" + "=" * 80)
    print("Step 2: 检索准确率评估")
    print("=" * 80)
    header = f"{'分组':<12} {'数量':>6} {'MRR':>8} {'均排名':>8} {'中排名':>8}"
    k_values = []
    for name, data in results.items():
        for k in data["metrics"]:
            if k.startswith("recall@") and k not in header:
                k_values.append(k)
                header += f" {k:>10}"
        break
    print(header)
    print("-" * 80)
    for name, data in results.items():
        m = data["metrics"]
        line = f"{name:<12} {m['count']:>6} {m['mrr']:>8.4f} {m['mean_rank']:>8.1f} {m['median_rank']:>8.1f}"
        for k in k_values:
            line += f" {m.get(k, 0):>10.4f}"
        print(line)


def print_distribution_report(results: dict[str, dict]):
    """打印分布对比报告"""
    print("\n" + "=" * 60)
    print("Step 3: 与真实查询分布对比")
    print("=" * 60)
    print(f"{'分组':<12} {'合成数':>8} {'真实数':>8} {'MMD':>10} {'中心相似度':>12} {'近邻相似度':>12}")
    print("-" * 60)
    for name, data in results.items():
        print(
            f"{name:<12} {data['synth_count']:>8} {data['real_count']:>8} "
            f"{data['mmd']:>10.6f} {data['centroid_sim']:>12.4f} {data['avg_nn_sim']:>12.4f}"
        )




def run_evaluation(
    synth_file: Path,
    dataset: str,
    model_name: str = "BAAI/bge-base-en-v1.5",
    output_dir: Path = None,
):
    """执行完整的合成查询质量评估

    Args:
        synth_file: 合成查询文件路径
        dataset: 数据集点路径（toolrex.apigen / toolbench.G1 / ...）
        model_name: 嵌入模型名称
        output_dir: 输出目录
    """
    if output_dir is None:
        output_dir = synth_file.parent / "eval"
    output_dir.mkdir(parents=True, exist_ok=True)

    # 加载数据
    from tool_retrieval.dataset import get_dataset

    ds = get_dataset(dataset)

    logger.info("加载合成查询...")
    synth_queries = load_synth_queries(synth_file)
    synth_by_round = load_synth_queries_by_round(synth_file, num_rounds=3)
    logger.info(f"合成查询: {len(synth_queries)} 个工具, {sum(len(v) for v in synth_queries.values())} 条查询")

    logger.info("加载工具文档...")
    tool_docs = [(d.docid, d.to_text()) for d in ds.corpus.values()]
    logger.info(f"工具文档: {len(tool_docs)} 个")

    logger.info("加载真实测试查询...")
    real_queries = [(q.query_id, q.query_text) for q in ds.test_queries]
    logger.info(f"真实查询: {len(real_queries)} 条")

    # 构建编码文本
    # 工具文本
    tool_docids = [d[0] for d in tool_docs]
    tool_texts = [d[1] for d in tool_docs]
    docid_to_idx = {did: i for i, did in enumerate(tool_docids)}

    # 合成查询文本（合并所有轮次）
    all_synth_docids = []
    all_synth_texts = []
    for docid, queries in synth_queries.items():
        for q in queries:
            all_synth_docids.append(docid)
            all_synth_texts.append(q["query"])

    # 按轮次的查询
    round_data = {}
    for r, entries in synth_by_round.items():
        round_data[r] = {
            "docids": [e[0] for e in entries],
            "texts": [e[1] for e in entries],
        }

    # 真实查询文本
    real_texts = [q[1] for q in real_queries]

    # 编码
    logger.info(f"编码工具文档 ({len(tool_texts)} 条)...")
    tool_embeddings = encode_texts(tool_texts, model_name)

    logger.info(f"编码合成查询 ({len(all_synth_texts)} 条)...")
    synth_embeddings = encode_texts(all_synth_texts, model_name)

    round_embeddings = {}
    for r, rd in round_data.items():
        logger.info(f"编码第 {r} 轮查询 ({len(rd['texts'])} 条)...")
        round_embeddings[r] = encode_texts(rd["texts"], model_name)

    logger.info(f"编码真实查询 ({len(real_texts)} 条)...")
    real_embeddings = encode_texts(real_texts, model_name)

    # Step 1: 相似度统计
    logger.info("Step 1: 计算查询-工具相似度...")

    # 合并所有轮次
    all_tool_indices = [docid_to_idx[d] for d in all_synth_docids]
    sim_results = {"all": compute_similarity_stats(synth_embeddings, tool_embeddings, all_tool_indices)}

    round_names = {0: "task-need", 1: "detail-rich", 2: "workflow"}
    for r, rd in round_data.items():
        tool_indices = [docid_to_idx[d] for d in rd["docids"]]
        sim_results[round_names.get(r, f"round-{r}")] = compute_similarity_stats(
            round_embeddings[r], tool_embeddings, tool_indices
        )

    print_similarity_report(sim_results)

    # Step 2: 检索准确率
    logger.info("Step 2: 计算检索准确率...")

    retrieval_results = {"all": compute_retrieval_metrics(synth_embeddings, tool_embeddings, all_tool_indices)}

    for r, rd in round_data.items():
        tool_indices = [docid_to_idx[d] for d in rd["docids"]]
        retrieval_results[round_names.get(r, f"round-{r}")] = compute_retrieval_metrics(
            round_embeddings[r], tool_embeddings, tool_indices
        )

    print_retrieval_report(retrieval_results)

    # Step 3: 分布对比
    logger.info("Step 3: 计算分布差异...")

    dist_results = {"all": compute_distribution_comparison(synth_embeddings, real_embeddings)}

    for r in round_data:
        dist_results[round_names.get(r, f"round-{r}")] = compute_distribution_comparison(round_embeddings[r], real_embeddings)

    print_distribution_report(dist_results)

    # 保存结果
    save_results = {
        "similarity": {k: v["stats"] for k, v in sim_results.items()},
        "retrieval": {k: v["metrics"] for k, v in retrieval_results.items()},
        "distribution": dist_results,
    }
    result_path = output_dir / "eval_report.json"
    with open(result_path, "w", encoding="utf-8") as f:
        json.dump(save_results, f, indent=2, ensure_ascii=False)
    logger.info(f"评估报告已保存: {result_path}")

    return save_results


# CLI 入口


def main():
    parser = argparse.ArgumentParser(description="合成查询质量评估")
    parser.add_argument("--synth_file", type=str, required=True, help="合成查询文件路径")
    parser.add_argument("--dataset", "-d", type=str, default="toolrex.apibank", help="数据集点路径")
    parser.add_argument("--model", type=str, default="BAAI/bge-base-en-v1.5", help="嵌入模型名称")
    parser.add_argument("--output_dir", type=str, default=None, help="输出目录")
    args = parser.parse_args()

    from tool_retrieval.utils.m_logging import setup_logging

    setup_logging()

    run_evaluation(
        synth_file=Path(args.synth_file),
        dataset=args.dataset,
        model_name=args.model,
        output_dir=Path(args.output_dir) if args.output_dir else None,
    )


if __name__ == "__main__":
    main()
