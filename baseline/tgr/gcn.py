"""使用带自环的归一化邻接矩阵更新 API 嵌入。"""

import numpy as np
import json
from pathlib import Path
from typing import Dict, List, Tuple, Optional, Union
from scipy import sparse


def build_adjacency_matrix(
    edges: List[Tuple[int, int]],
    node_ids: List[int],
) -> sparse.csr_matrix:
    """
    从边列表构建邻接矩阵 (有向图)

    Args:
        edges: [(src_docid, dst_docid), ...] 表示 src → dst (dst depends on src)
        node_ids: 该子图的节点 docid 列表

    Returns:
        邻接矩阵 A (N×N), scipy sparse CSR 格式
    """
    id_to_local = {docid: i for i, docid in enumerate(node_ids)}
    n = len(node_ids)

    rows, cols = [], []
    for src, dst in edges:
        if src in id_to_local and dst in id_to_local:
            rows.append(id_to_local[dst])  # A[dst, src] = 1 (dst depends on src)
            cols.append(id_to_local[src])

    if not rows:
        return sparse.csr_matrix((n, n), dtype=np.float32)

    data = np.ones(len(rows), dtype=np.float32)
    A = sparse.csr_matrix((data, (rows, cols)), shape=(n, n), dtype=np.float32)
    return A


def gcn_transform(
    embeddings: np.ndarray,
    A: sparse.csr_matrix,
) -> np.ndarray:
    """
    应用单层无参数 GCN: G(X, A) = D^{-1/2}(A+I)D^{-1/2}X

    Args:
        embeddings: 节点嵌入矩阵 (N × d)
        A: 邻接矩阵 (N × N), sparse CSR

    Returns:
        更新后的嵌入矩阵 (N × d)
    """
    n = A.shape[0]
    # A + I (添加自环)
    A_hat = A + sparse.eye(n, dtype=np.float32, format='csr')

    # 度矩阵 D
    degrees = np.array(A_hat.sum(axis=1)).flatten()
    # 避免除零
    degrees = np.maximum(degrees, 1e-10)
    # D^{-1/2}
    d_inv_sqrt = 1.0 / np.sqrt(degrees)
    D_inv_sqrt = sparse.diags(d_inv_sqrt, format='csr')

    # 左右两侧均使用加自环后的行和计算归一化系数。
    normalized = D_inv_sqrt @ A_hat @ D_inv_sqrt

    updated = normalized @ embeddings

    # L2 归一化
    norms = np.linalg.norm(updated, axis=1, keepdims=True)
    norms = np.maximum(norms, 1e-10)
    updated = updated / norms

    return updated


def apply_gcn_to_embeddings(
    embeddings: np.ndarray,
    graph_path: Union[str, Path],
    corpus_path: Union[str, Path],
    num_layers: int = 1,
    verbose: bool = True,
) -> np.ndarray:
    """
    对整个语料库应用 GCN

    Args:
        embeddings: 原始嵌入矩阵
        graph_path: 依赖图 JSON 文件路径
        corpus_path: corpus.tsv 路径
        num_layers: GCN 层数
        verbose: 是否打印统计

    Returns:
        更新后的嵌入矩阵
    """
    if verbose:
        print(f"Input embeddings: {embeddings.shape}")

    # 加载图
    with open(graph_path, 'r') as f:
        graph_data = json.load(f)

    # 加载 corpus 获取每个 docid 的 category
    import csv
    docid_to_category = {}
    docid_to_idx = {}
    with open(corpus_path, 'r', encoding='utf-8') as f:
        reader = csv.reader(f, delimiter='\t')
        next(reader)
        idx = 0
        seen = set()
        for row in reader:
            docid = int(row[0])
            if docid not in seen:
                seen.add(docid)
                content = json.loads(row[1])
                docid_to_category[docid] = content.get('category_name', '')
                docid_to_idx[docid] = idx
                idx += 1

    if verbose:
        print(f"Unique APIs: {len(docid_to_idx)}")

    # 按 category 分组 docids
    from collections import defaultdict
    category_docids = defaultdict(list)
    for docid, cat in docid_to_category.items():
        category_docids[cat].append(docid)

    # 对每个 category 应用 GCN
    updated_embeddings = embeddings.copy()
    total_updated = 0

    for cat, edges_data in graph_data.items():
        if not edges_data:
            continue

        # 获取该 category 的节点
        cat_docids = category_docids.get(cat, [])
        if not cat_docids:
            continue

        # 构建邻接矩阵
        A = build_adjacency_matrix(
            [tuple(e) for e in edges_data],
            cat_docids,
        )

        # 提取该 category 的嵌入
        cat_indices = [docid_to_idx[d] for d in cat_docids]
        cat_embeddings = embeddings[cat_indices]

        # 应用 GCN (支持多层)
        for layer in range(num_layers):
            cat_embeddings = gcn_transform(cat_embeddings, A)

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
              f"({total_updated/len(docid_to_idx)*100:.1f}%)")

    return updated_embeddings


if __name__ == '__main__':
    import sys
    from tool_retrieval.config import exconfig
    from tool_retrieval.utils.utils import load_and_prepare_data
    from baseline.dense_baseline import DenseRetriever

    for path in [exconfig.graph_path, exconfig.corpus_path]:
        if not path.exists():
            print(f"Not found: {path}")
            sys.exit(1)

    docids, doc_texts, _, _, _, _ = load_and_prepare_data(str(exconfig.toolbench_dir))
    retriever = DenseRetriever(model_name=exconfig.model_name, device="cuda")
    retriever.encode_documents(docids, doc_texts, batch_size=exconfig.batch_size)

    apply_gcn_to_embeddings(retriever.doc_embeddings, exconfig.graph_path, exconfig.corpus_path, verbose=True)
