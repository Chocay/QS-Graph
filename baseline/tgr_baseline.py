"""
TGR 评估脚本

读取 build_graph/result/graph_edges.json，GCN 更新嵌入，检索并评估。
"""

import csv
import json
from pathlib import Path

import numpy as np

from tool_retrieval.config import exconfig
from tool_retrieval.utils.utils import load_qrels
from tool_retrieval.evaluator.eval_metrics import compute_all_metrics, print_metrics, append_metrics, save_rankings


# 工具函数

def load_docids() -> list[int]:
    """从 corpus.tsv 加载去重后的 docid 列表（按首次出现顺序）"""
    docids = []
    seen = set()
    with open(exconfig.corpus_path, "r", encoding="utf-8") as f:
        reader = csv.reader(f, delimiter="\t")
        next(reader)
        for row in reader:
            docid = int(row[0])
            if docid not in seen:
                seen.add(docid)
                docids.append(docid)
    return docids


def load_query_ids() -> list[int]:
    query_ids = []
    with open(exconfig.query_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                parts = line.split("\t", 1)
                if len(parts) >= 2:
                    query_ids.append(int(parts[0]))
    return query_ids


def retrieve(query_embeddings: np.ndarray, doc_embeddings: np.ndarray,
             docids: list, top_k: int | None = None) -> list:
    """批量检索：对每个 query 返回 top-k (docid, score)"""
    top_k = top_k or exconfig.dense_cfg.top_k
    q_normed = query_embeddings / np.maximum(np.linalg.norm(query_embeddings, axis=1, keepdims=True), 1e-10)
    d_normed = doc_embeddings / np.maximum(np.linalg.norm(doc_embeddings, axis=1, keepdims=True), 1e-10)
    sim_matrix = q_normed @ d_normed.T

    results = []
    for i in range(len(query_embeddings)):
        scores = sim_matrix[i]
        top_indices = np.argsort(scores)[::-1][:top_k]
        results.append([(docids[idx], float(scores[idx])) for idx in top_indices])
    return results


def run_eval(doc_embeddings: np.ndarray, query_embeddings: np.ndarray,
             docids: list[int], query_ids: list[int], qrels: dict,
             label: str, top_k: int | None = None) -> dict:
    """检索、评估、保存"""
    top_k = top_k or exconfig.dense_cfg.top_k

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


# 主流程

def main():
    from baseline.tgr.gcn import apply_gcn_to_embeddings
    from tool_retrieval.utils.utils import load_and_prepare_data
    from baseline.dense_baseline import DenseRetriever

    # Step 0: 编码文档和查询
    print("=" * 60)
    print("Step 0: Encoding documents and queries")
    print("=" * 60)
    docids, doc_texts, query_ids, query_texts, qrels, _ = load_and_prepare_data(str(exconfig.toolbench_dir))
    retriever = DenseRetriever(model_name=exconfig.model_name, device="cuda")
    retriever.encode_documents(docids, doc_texts, batch_size=exconfig.batch_size)
    query_embeddings = retriever.encode_queries(query_texts, batch_size=exconfig.batch_size)

    # Step 1: GCN 更新嵌入
    print("=" * 60)
    print("Step 1: Applying GCN")
    print("=" * 60)
    gcn_embeddings = apply_gcn_to_embeddings(retriever.doc_embeddings, exconfig.graph_path, exconfig.corpus_path, verbose=True)

    # Step 2: 评估
    run_eval(gcn_embeddings, query_embeddings, docids, query_ids, qrels, "Dense + TGR")


if __name__ == "__main__":
    main()
