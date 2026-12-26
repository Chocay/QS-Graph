"""
图扩展检索 (Graph Expansion Retrieval)

在 dense_doc2query.py 的 query-shot 增强嵌入基础上，叠加图扩展：
  1) 复用 dense_doc2query 构建 query-shot(mean)+Doc(α) 增强嵌入 + 稠密检索
  2) 选取 top-seed_k 作为种子，通过图边扩展其邻居
  3) 合并原始候选与图扩展候选，用融合分数重排序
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

# 图扩展核心


def expand_candidates(seed_docids: Set[int], graph: ToolGraph, depth: int) -> Set[int]:
    """从种子出发，沿图边 depth-hop 扩展"""
    expanded = set(seed_docids)
    frontier = set(seed_docids)
    for _ in range(depth):
        nf = set()
        for docid in frontier:
            for n in graph.get_neighbors(docid):
                if n not in expanded:
                    nf.add(n)
                    expanded.add(n)
        frontier = nf
    return expanded


def graph_expand_and_rerank(
    query_embedding: np.ndarray,
    doc_embeddings: np.ndarray,
    docids: List[int],
    graph: ToolGraph,
    seed_k: int = 5,
    depth: int = 2,
    alpha: float = 0.9,
    recall_k: int = 20,
    final_k: int = 20,
) -> List[Tuple[int, float]]:
    """图扩展 + 重排序"""
    docid_to_idx = {d: i for i, d in enumerate(docids)}

    # Dense retrieval top-recall_k
    q_scores = doc_embeddings @ query_embedding
    top_idx = np.argsort(q_scores)[-recall_k:][::-1]
    dense_map = {docids[idx]: float(q_scores[idx]) for idx in top_idx if q_scores[idx] > 0}

    # Seeds → graph expansion
    seed_docids = {docids[idx] for idx in top_idx[:seed_k] if q_scores[idx] > 0}
    expanded = expand_candidates(seed_docids, graph, depth)

    # Fuse scores for all candidates
    dense_key_set = set(dense_map.keys())
    scored = []
    for did in dense_key_set | expanded:
        if did not in docid_to_idx:
            continue
        ds = dense_map.get(did)
        if ds is None:
            ds = float(doc_embeddings[docid_to_idx[did]] @ query_embedding)

        in_exp = 1.0 if did in expanded else 0.0
        overlap = len(graph.get_neighbors(did) & dense_key_set)
        gs = 0.5 * in_exp + 0.5 * min(overlap / 3.0, 1.0)

        fs = alpha * max(ds, 0) + (1 - alpha) * gs
        scored.append((did, fs))

    scored.sort(key=lambda x: -x[1])
    return scored[:final_k]




def run_graph_expansion(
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
    queryshot_source: str = "Train",
    doc_alpha: float = 0.5,
) -> Dict[str, float]:
    """运行图扩展检索"""
    from sentence_transformers import SentenceTransformer
    from baseline.dense_plus.dense_doc2query import (
        load_queryshot_examples,
        build_queryshot_embeddings,
    )

    Path(output_dir).mkdir(parents=True, exist_ok=True)

    docids, doc_texts, query_ids, query_texts, qrels, corpus = load_and_prepare_data(data_dir)
    graph = load_graph()
    print(f"Graph: {graph}")

    # 复用 dense_doc2query 的增强嵌入构建
    print(f"Loading model: {model_name}")
    model = SentenceTransformer(model_name, device=device)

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
    query_embeddings = model.encode(query_texts, batch_size=batch_size, show_progress_bar=True, normalize_embeddings=True)

    # 图扩展检索
    print(f"\nGraph expansion: seed_k={seed_k}, depth={depth}, α={alpha}, recall_k={recall_k}")
    start_time = time.time()
    search_results = []
    for i in tqdm(range(len(query_embeddings)), desc="GraphExpand"):
        result = graph_expand_and_rerank(
            query_embeddings[i],
            doc_embeddings,
            docids,
            graph,
            seed_k=seed_k,
            depth=depth,
            alpha=alpha,
            recall_k=recall_k,
            final_k=top_k,
        )
        search_results.append(result)
    print(f"Graph expansion completed in {time.time() - start_time:.2f}s")

    rankings = results_to_rankings(query_ids, search_results)
    method_name = f"GraphExpand+QS[{queryshot_source}](seed={seed_k};d={depth};α={alpha})"
    metrics = compute_all_metrics(rankings, qrels)
    print_metrics(metrics, method_name=method_name)
    save_baseline_results(metrics, rankings, output_dir, method_name=method_name, top_k=top_k)

    return metrics


def main():
    parser = create_base_parser(description="Graph Expansion Retrieval")
    parser.add_argument("--output_dir", type=str, default=str(exconfig.result_dir))
    parser.add_argument("--model_name", type=str, default=exconfig.model_name)
    parser.add_argument("--batch_size", type=int, default=exconfig.batch_size)
    parser.add_argument("--recall_k", type=int, default=20)
    parser.add_argument("--seed_k", type=int, default=5)
    parser.add_argument("--depth", type=int, default=2)
    parser.add_argument("--alpha", type=float, default=0.9)
    parser.add_argument(
        "--queryshot_source",
        type=str,
        default="Synth",
        choices=["Synth", "Train", "Clean"],
    )
    parser.add_argument("--doc_alpha", type=float, default=0.5)

    args = parser.parse_args()
    print_banner(
        "GraphExpand",
        args,
        extra_lines=[
            f"Model: {args.model_name}",
            f"Seed-K: {args.seed_k}",
            f"Depth: {args.depth}, Alpha: {args.alpha}",
            f"Query-shot source: {args.queryshot_source}",
        ],
    )

    run_graph_expansion(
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
        queryshot_source=args.queryshot_source,
        doc_alpha=args.doc_alpha,
    )
    print("\nGraph Expansion completed!")


if __name__ == "__main__":
    main()
