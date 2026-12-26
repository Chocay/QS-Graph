"""
查询感知的图注意力检索 (Query-Aware Graph Attention Retrieval)

核心创新:
- 将图传播从查询无关升级为查询感知
- 注意力权重基于查询与邻居工具的相似度动态调整
- 保持训练无关特性

与现有 GraphExpand 的区别:
- GraphExpand: 所有邻居等权传播
- GraphAttention: 邻居按与查询的相关性加权传播
"""

import time
import argparse
from pathlib import Path
from typing import Dict, List, Tuple, Set

import numpy as np
from tqdm import tqdm

from tool_retrieval.config import exconfig
from tool_retrieval.utils.utils import (
    load_and_prepare_data,
    results_to_rankings,
    save_baseline_results,
    create_base_parser,
    print_banner,
)
from tool_retrieval.evaluator.eval_metrics import compute_all_metrics, print_metrics
from baseline.dense_plus.graph_loader import load_graph, ToolGraph


# 查询感知的图注意力扩展


def query_aware_expand_and_rerank(
    query_embedding: np.ndarray,
    doc_embeddings: np.ndarray,
    docids: List[int],
    graph: ToolGraph,
    seed_k: int = 5,
    depth: int = 2,
    alpha: float = 0.9,
    beta: float = 0.5,
    temperature: float = 1.0,
    recall_k: int = 20,
    final_k: int = 20,
) -> List[Tuple[int, float]]:
    """
    查询感知的图注意力扩展 + 重排序

    Args:
        query_embedding: 查询嵌入 (emb_dim,)
        doc_embeddings: 文档嵌入矩阵 (num_docs, emb_dim)
        docids: 文档ID列表
        graph: 工具依赖图
        seed_k: 种子数量
        depth: 扩展跳数
        alpha: 原始分数权重
        beta: 图传播权重
        temperature: 注意力温度
        recall_k: 召回数量
        final_k: 最终返回数量

    Returns:
        List of (docid, score) 元组
    """
    docid_to_idx = {d: i for i, d in enumerate(docids)}

    # Dense retrieval top-recall_k
    q_scores = doc_embeddings @ query_embedding
    top_idx = np.argsort(q_scores)[-recall_k:][::-1]
    dense_map = {docids[idx]: float(q_scores[idx]) for idx in top_idx if q_scores[idx] > 0}

    # Seeds
    seed_docids = {docids[idx] for idx in top_idx[:seed_k] if q_scores[idx] > 0}

    # 查询感知的图注意力扩展
    expanded_scores = {}  # docid -> attention-weighted score

    for seed in seed_docids:
        if seed not in docid_to_idx:
            continue

        seed_score = dense_map.get(seed, 0.0)

        # 获取邻居
        neighbors = graph.get_neighbors(seed)

        if not neighbors:
            continue

        # 计算注意力权重: 基于查询与邻居的相似度
        neighbor_list = [n for n in neighbors if n in docid_to_idx]
        if not neighbor_list:
            continue

        neighbor_indices = [docid_to_idx[n] for n in neighbor_list]
        neighbor_embs = doc_embeddings[neighbor_indices]  # (num_neighbors, emb_dim)

        # 注意力分数: query · neighbor / temperature
        attn_scores = (neighbor_embs @ query_embedding) / temperature
        attn_weights = np.exp(attn_scores - np.max(attn_scores))  # 数值稳定
        attn_weights = attn_weights / attn_weights.sum()

        # 加权传播
        for j, neighbor in enumerate(neighbor_list):
            propagated_score = seed_score * attn_weights[j]
            if neighbor not in expanded_scores:
                expanded_scores[neighbor] = 0.0
            expanded_scores[neighbor] += propagated_score

    # 多跳扩展
    if depth > 1:
        current_frontier = set(seed_docids)
        all_expanded = set(seed_docids)

        for hop in range(1, depth):
            new_frontier = set()
            for node in current_frontier:
                neighbors = graph.get_neighbors(node)
                for neighbor in neighbors:
                    if neighbor not in all_expanded and neighbor in docid_to_idx:
                        new_frontier.add(neighbor)
                        all_expanded.add(neighbor)

            # 对新扩展的邻居计算注意力
            if new_frontier:
                new_neighbor_list = list(new_frontier)
                new_neighbor_indices = [docid_to_idx[n] for n in new_neighbor_list]
                new_neighbor_embs = doc_embeddings[new_neighbor_indices]

                attn_scores = (new_neighbor_embs @ query_embedding) / temperature
                attn_weights = np.exp(attn_scores - np.max(attn_scores))
                attn_weights = attn_weights / attn_weights.sum()

                for j, neighbor in enumerate(new_neighbor_list):
                    # 使用上一轮的分数作为种子分数
                    parent_score = expanded_scores.get(neighbor, 0.0)
                    propagated_score = parent_score * attn_weights[j] * (beta ** hop)
                    if neighbor not in expanded_scores:
                        expanded_scores[neighbor] = 0.0
                    expanded_scores[neighbor] += propagated_score

            current_frontier = new_frontier

    # 融合分数
    dense_key_set = set(dense_map.keys())
    scored = []

    for did in dense_key_set | set(expanded_scores.keys()):
        if did not in docid_to_idx:
            continue

        # Dense 分数
        ds = dense_map.get(did)
        if ds is None:
            ds = float(doc_embeddings[docid_to_idx[did]] @ query_embedding)

        # 图注意力分数
        gs = expanded_scores.get(did, 0.0)

        # 融合
        fs = alpha * max(ds, 0) + (1 - alpha) * gs
        scored.append((did, fs))

    scored.sort(key=lambda x: -x[1])
    return scored[:final_k]




def run_graph_attention(
    data_dir: str,
    output_dir: str,
    model_name: str = exconfig.model_name,
    device: str = "cuda",
    batch_size: int = exconfig.batch_size,
    top_k: int = exconfig.dense_cfg.top_k,
    seed_k: int = 5,
    recall_k: int = 20,
    depth: int = 2,
    alpha: float = 0.9,
    beta: float = 0.5,
    temperature: float = 1.0,
    queryshot_source: str = "Train",
    doc_alpha: float = 0.5,
) -> Dict[str, float]:
    """运行查询感知的图注意力检索"""

    from sentence_transformers import SentenceTransformer
    from baseline.dense_plus.dense_doc2query import (
        load_queryshot_examples,
        build_queryshot_embeddings,
    )

    Path(output_dir).mkdir(parents=True, exist_ok=True)

    docids, doc_texts, query_ids, query_texts, qrels, corpus = load_and_prepare_data(data_dir)
    graph = load_graph()
    print(f"Graph: {graph}")

    # 加载模型
    print(f"Loading model: {model_name}")
    model = SentenceTransformer(model_name, device=device)

    # 构建 query-shot 增强嵌入
    print("\nBuilding query-shot augmented embeddings...")
    queryshot_examples = load_queryshot_examples(queryshot_source)
    print(f"  query-shot for {len(queryshot_examples)} docs")
    doc_embeddings = build_queryshot_embeddings(
        docids,
        corpus,
        model,
        queryshot_examples,
        queryshot_mode="mean",
        doc_alpha=doc_alpha,
        batch_size=batch_size,
    )

    print("Encoding queries...")
    query_embeddings = model.encode(
        query_texts, batch_size=batch_size, show_progress_bar=True, normalize_embeddings=True
    )

    # 图注意力检索
    print(f"\nGraph Attention: seed_k={seed_k}, depth={depth}, α={alpha}, β={beta}, τ={temperature}")
    start_time = time.time()
    search_results = []
    for i in tqdm(range(len(query_embeddings)), desc="GraphAttn"):
        result = query_aware_expand_and_rerank(
            query_embeddings[i],
            doc_embeddings,
            docids,
            graph,
            seed_k=seed_k,
            depth=depth,
            alpha=alpha,
            beta=beta,
            temperature=temperature,
            recall_k=recall_k,
            final_k=top_k,
        )
        search_results.append(result)
    print(f"Graph attention completed in {time.time() - start_time:.2f}s")

    rankings = results_to_rankings(query_ids, search_results)
    method_name = f"GraphAttn+QS[{queryshot_source}](seed={seed_k};d={depth};α={alpha};β={beta};τ={temperature})"
    metrics = compute_all_metrics(rankings, qrels)
    print_metrics(metrics, method_name=method_name)
    save_baseline_results(metrics, rankings, output_dir, method_name=method_name, top_k=top_k)

    return metrics


# CLI


def main():
    parser = create_base_parser(description="Query-Aware Graph Attention Retrieval")
    parser.add_argument("--output_dir", type=str, default=str(exconfig.result_dir))
    parser.add_argument("--model_name", type=str, default=exconfig.model_name)
    parser.add_argument("--batch_size", type=int, default=exconfig.batch_size)
    parser.add_argument("--recall_k", type=int, default=20)
    parser.add_argument("--seed_k", type=int, default=5)
    parser.add_argument("--depth", type=int, default=2)
    parser.add_argument("--alpha", type=float, default=0.9, help="Dense score weight")
    parser.add_argument("--beta", type=float, default=0.5, help="Graph propagation decay")
    parser.add_argument("--temperature", type=float, default=1.0, help="Attention temperature")
    parser.add_argument(
        "--queryshot_source",
        type=str,
        default="Synth",
        choices=["Synth", "Train", "Clean"],
    )
    parser.add_argument("--doc_alpha", type=float, default=0.5)

    args = parser.parse_args()
    print_banner(
        "GraphAttn",
        args,
        extra_lines=[
            f"Model: {args.model_name}",
            f"Seed-K: {args.seed_k}",
            f"Depth: {args.depth}, Alpha: {args.alpha}",
            f"Beta: {args.beta}, Temperature: {args.temperature}",
            f"Query-shot source: {args.queryshot_source}",
        ],
    )

    run_graph_attention(
        data_dir=args.data_dir,
        output_dir=args.output_dir,
        model_name=args.model_name,
        device=args.device,
        batch_size=args.batch_size,
        top_k=args.top_k,
        seed_k=args.seed_k,
        recall_k=args.recall_k,
        depth=args.depth,
        alpha=args.alpha,
        beta=args.beta,
        temperature=args.temperature,
        queryshot_source=args.queryshot_source,
        doc_alpha=args.doc_alpha,
    )

    print("\nGraph Attention completed!")


if __name__ == "__main__":
    main()
