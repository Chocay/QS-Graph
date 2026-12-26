"""
SGC (Simple Graph Convolution) 基线

参考 GNN4TaskPlan 的 SGC 方法，适配 ToolBench 检索任务。
核心公式: emb = alpha * emb + (1 - alpha) * A_norm @ emb
"""

import csv
import json
import time
from pathlib import Path
from collections import defaultdict

import numpy as np
from scipy import sparse

from tool_retrieval.config import exconfig
from tool_retrieval.utils.utils import load_qrels
from tool_retrieval.evaluator.eval_metrics import compute_all_metrics, print_metrics, append_metrics, save_rankings


# 图构建

def build_normalized_adj(
    edges: list[tuple[int, int]],
    node_ids: list[int],
) -> sparse.csr_matrix:
    """
    从边列表构建归一化邻接矩阵 (对称归一化)

    Args:
        edges: [(src_docid, dst_docid), ...]
        node_ids: 节点 docid 列表

    Returns:
        D^{-1/2} A D^{-1/2} (稀疏 CSR)
    """
    id_to_local = {docid: i for i, docid in enumerate(node_ids)}
    n = len(node_ids)

    rows, cols = [], []
    for src, dst in edges:
        if src in id_to_local and dst in id_to_local:
            rows.append(id_to_local[dst])
            cols.append(id_to_local[src])
            # 双向边
            rows.append(id_to_local[src])
            cols.append(id_to_local[dst])

    if not rows:
        return sparse.csr_matrix((n, n), dtype=np.float32)

    data = np.ones(len(rows), dtype=np.float32)
    A = sparse.csr_matrix((data, (rows, cols)), shape=(n, n), dtype=np.float32)

    # 对称归一化: D^{-1/2} A D^{-1/2}
    degrees = np.array(A.sum(axis=1)).flatten()
    degrees = np.maximum(degrees, 1e-10)
    d_inv_sqrt = 1.0 / np.sqrt(degrees)
    D_inv_sqrt = sparse.diags(d_inv_sqrt, format='csr')

    return D_inv_sqrt @ A @ D_inv_sqrt


# SGC 变换

def sgc_transform(
    embeddings: np.ndarray,
    A_norm: sparse.csr_matrix,
    alpha: float = 0.5,
) -> np.ndarray:
    """
    SGC 风格的图平滑: emb = alpha * emb + (1 - alpha) * A_norm @ emb

    Args:
        embeddings: 原始嵌入矩阵 (N × d)
        A_norm: 归一化邻接矩阵 (N × N)
        alpha: 原始嵌入的权重

    Returns:
        平滑后的嵌入矩阵 (N × d)
    """
    neighbor_emb = A_norm @ embeddings
    smoothed = alpha * embeddings + (1 - alpha) * neighbor_emb

    # L2 归一化
    norms = np.linalg.norm(smoothed, axis=1, keepdims=True)
    norms = np.maximum(norms, 1e-10)
    return smoothed / norms


# 主流程

def load_docid_to_category(corpus_path: Path) -> dict[int, str]:
    """加载 docid → category 映射"""
    docid_to_category = {}
    with open(corpus_path, 'r', encoding='utf-8') as f:
        reader = csv.reader(f, delimiter='\t')
        next(reader)
        seen = set()
        for row in reader:
            docid = int(row[0])
            if docid not in seen:
                seen.add(docid)
                content = json.loads(row[1])
                docid_to_category[docid] = content.get('category_name', '')
    return docid_to_category


def apply_sgc_to_embeddings(
    embeddings: np.ndarray,
    graph_path: Path,
    corpus_path: Path,
    alpha: float = 0.5,
    num_layers: int = 1,
    verbose: bool = True,
) -> np.ndarray:
    """
    对整个语料库应用 SGC 图平滑

    Args:
        embeddings: 原始嵌入矩阵
        graph_path: 依赖图 JSON 文件路径
        corpus_path: corpus.tsv 路径
        alpha: 原始嵌入权重 (越大越保留原始信息)
        num_layers: SGC 层数
        verbose: 是否打印统计

    Returns:
        平滑后的嵌入矩阵
    """
    if verbose:
        print(f"Input embeddings: {embeddings.shape}")

    with open(graph_path, 'r') as f:
        graph_data = json.load(f)

    docid_to_category = load_docid_to_category(corpus_path)
    docid_to_idx = {docid: i for i, docid in enumerate(docid_to_category.keys())}

    if verbose:
        print(f"Unique APIs: {len(docid_to_idx)}")

    # 按 category 分组
    category_docids = defaultdict(list)
    for docid, cat in docid_to_category.items():
        category_docids[cat].append(docid)

    # 对每个 category 应用 SGC
    updated_embeddings = embeddings.copy()
    total_updated = 0

    for cat, edges_data in graph_data.items():
        if not edges_data:
            continue

        cat_docids = category_docids.get(cat, [])
        if not cat_docids:
            continue

        # 构建归一化邻接矩阵
        A_norm = build_normalized_adj(
            [tuple(e) for e in edges_data],
            cat_docids,
        )

        # 提取该 category 的嵌入
        cat_indices = [docid_to_idx[d] for d in cat_docids]
        cat_embeddings = embeddings[cat_indices]

        # 多层 SGC
        for layer in range(num_layers):
            cat_embeddings = sgc_transform(cat_embeddings, A_norm, alpha=alpha)

        # 写回
        for i, idx in enumerate(cat_indices):
            updated_embeddings[idx] = cat_embeddings[i]

        connected = set()
        for s, d in edges_data:
            connected.add(s)
            connected.add(d)
        total_updated += len(connected)

        if verbose:
            print(f"  [{cat}] {len(cat_docids)} nodes, {len(edges_data)} edges, "
                  f"{len(connected)} updated")

    if verbose:
        print(f"\nTotal updated: {total_updated}/{len(docid_to_idx)} APIs "
              f"({total_updated / len(docid_to_idx) * 100:.1f}%)")

    return updated_embeddings


def retrieve(
    query_embeddings: np.ndarray,
    doc_embeddings: np.ndarray,
    docids: list[int],
    top_k: int,
) -> list[list[tuple[int, float]]]:
    """批量检索"""
    q_normed = query_embeddings / np.maximum(
        np.linalg.norm(query_embeddings, axis=1, keepdims=True), 1e-10
    )
    d_normed = doc_embeddings / np.maximum(
        np.linalg.norm(doc_embeddings, axis=1, keepdims=True), 1e-10
    )
    sim_matrix = q_normed @ d_normed.T

    results = []
    for i in range(len(query_embeddings)):
        scores = sim_matrix[i]
        top_indices = np.argsort(scores)[::-1][:top_k]
        results.append([(docids[idx], float(scores[idx])) for idx in top_indices])
    return results


def run_eval(
    doc_embeddings: np.ndarray,
    query_embeddings: np.ndarray,
    docids: list[int],
    query_ids: list[int],
    qrels: dict,
    label: str,
    top_k: int,
) -> dict:
    """检索、评估、保存"""
    print("=" * 60)
    print(f"Evaluating: {label}")
    print("=" * 60)

    print(f"Docs: {len(docids)}, Queries: {len(query_ids)}, Qrels: {len(qrels)}")
    print(f"Doc embeddings: {doc_embeddings.shape}")

    search_results = retrieve(query_embeddings, doc_embeddings, docids, top_k)
    rankings = {qid: [docid for docid, _ in search_results[i]] for i, qid in enumerate(query_ids)}

    metrics = compute_all_metrics(rankings, qrels)
    print_metrics(metrics, method_name=label)

    exconfig.result_dir.mkdir(parents=True, exist_ok=True)
    append_metrics(exconfig.res_csv_path, label, metrics, settings=f"top_k={top_k}")
    print(f"Metrics appended to {exconfig.res_csv_path}")

    safe_name = label.lower().replace(" ", "_").replace("(", "").replace(")", "").replace("=", "")
    rankings_path = exconfig.result_dir / f"{safe_name}_rankings.tsv"
    save_rankings(rankings, str(rankings_path), k=top_k)
    print(f"Rankings saved to {rankings_path}")

    return metrics


def main():
    import argparse
    from tool_retrieval.utils.utils import load_and_prepare_data
    from baseline.dense_baseline import DenseRetriever

    parser = argparse.ArgumentParser(description="SGC Baseline for Tool Retrieval")
    parser.add_argument('--data_dir', type=str, default=str(exconfig.toolbench_dir))
    parser.add_argument('--top_k', type=int, default=exconfig.dense_cfg.top_k)
    parser.add_argument('--device', type=str, default=exconfig.device)
    parser.add_argument('--model_name', type=str, default=exconfig.model_name)
    parser.add_argument('--batch_size', type=int, default=exconfig.batch_size)
    parser.add_argument('--alpha', type=float, default=0.5, help='Weight for original embeddings (0~1)')
    parser.add_argument('--num_layers', type=int, default=1, help='Number of SGC layers')
    parser.add_argument('--graph_path', type=str, default=str(exconfig.graph_path))
    args = parser.parse_args()

    print("=" * 60)
    print("SGC Baseline for Tool Retrieval")
    print("=" * 60)
    print(f"Data directory: {args.data_dir}")
    print(f"Model: {args.model_name}")
    print(f"Alpha: {args.alpha}")
    print(f"Num layers: {args.num_layers}")
    print(f"Top-K: {args.top_k}")
    print("=" * 60)

    # Step 0: 加载数据并编码
    print("\nStep 0: Loading data and encoding...")
    docids, doc_texts, query_ids, query_texts, qrels, _ = load_and_prepare_data(args.data_dir)

    retriever = DenseRetriever(model_name=args.model_name, device=args.device)
    retriever.encode_documents(docids, doc_texts, batch_size=args.batch_size)
    query_embeddings = retriever.encode_queries(query_texts, batch_size=args.batch_size)

    # Step 1: SGC 图平滑
    print("\nStep 1: Applying SGC...")
    graph_path = Path(args.graph_path)
    corpus_path = Path(args.data_dir) / exconfig.corpus_file

    sgc_embeddings = apply_sgc_to_embeddings(
        retriever.doc_embeddings,
        graph_path,
        corpus_path,
        alpha=args.alpha,
        num_layers=args.num_layers,
        verbose=True,
    )

    # Step 2: 评估
    model_short_name = args.model_name.split("/")[-1]
    label = f"Dense+SGC(alpha={args.alpha};layers={args.num_layers})"
    run_eval(sgc_embeddings, query_embeddings, docids, query_ids, qrels, label, args.top_k)


if __name__ == "__main__":
    main()
