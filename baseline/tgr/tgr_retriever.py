"""使用图卷积更新后的工具嵌入进行检索。"""

import sys
import argparse
from pathlib import Path

import numpy as np

# 添加 baseline 目录到路径
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from baseline.dense_baseline import DenseRetriever
from tool_retrieval.utils.utils import load_and_prepare_data, results_to_rankings, save_baseline_results
from tool_retrieval.evaluator.eval_metrics import compute_all_metrics, print_metrics


class TGRetriever(DenseRetriever):
    """
    TGR 检索器 - 继承 DenseRetriever，使用 GCN 更新后的文档嵌入
    """

    def __init__(self, device: str = 'cuda'):
        super().__init__(device=device)
        self.doc_embeddings = None
        self.docids = None

    def set_doc_embeddings(self, docids: list, doc_embeddings: np.ndarray):
        """
        设置 GCN 更新后的文档嵌入

        Args:
            docids: 文档 ID 列表 (按顺序)
            doc_embeddings: 文档嵌入矩阵
        """
        self.docids = docids
        self.doc_embeddings = doc_embeddings
        assert len(self.doc_embeddings) == len(docids), \
            f"Embeddings ({len(self.doc_embeddings)}) != docids ({len(docids)})"

    def search(self, query_embedding: np.ndarray, top_k: int = 20) -> list:
        """
        用 GCN 嵌入检索

        Args:
            query_embedding: 查询嵌入向量
            top_k: 返回前 k 个结果

        Returns:
            [(docid, score), ...] 排序后的结果
        """
        # 计算余弦相似度 (嵌入已 L2 归一化)
        similarities = np.dot(self.doc_embeddings, query_embedding)

        # 获取 top-k
        top_indices = np.argsort(similarities)[::-1][:top_k]

        results = []
        for idx in top_indices:
            score = similarities[idx]
            if score > 0:
                results.append((self.docids[idx], float(score)))

        return results


def run_tgr(
    gcn_embeddings: np.ndarray,
    docids: list,
    query_ids: list,
    query_texts: list,
    qrels: dict,
    output_dir: str,
    top_k: int = 20,
    method_name: str = 'Dense + TGR',
    device: str = 'cuda',
) -> dict:
    """
    运行 TGR 检索并评估

    Args:
        gcn_embeddings: GCN 更新后的文档嵌入矩阵
        docids: 文档 ID 列表
        query_ids: 查询 ID 列表
        query_texts: 查询文本列表
        qrels: 相关性标注
        output_dir: 输出目录
        top_k: 检索 top-k
        method_name: 方法名
        device: 设备

    Returns:
        评估指标字典
    """
    # 初始化 TGR 检索器
    retriever = TGRetriever(device=device)
    retriever.set_doc_embeddings(docids, gcn_embeddings)

    print("Encoding queries...")
    query_embeddings = retriever.encode_queries(query_texts)

    # 批量检索
    print(f"Running retrieval (top-{top_k})...")
    search_results = []
    for i in range(len(query_ids)):
        search_results.append(retriever.search(query_embeddings[i], top_k=top_k))
    rankings = results_to_rankings(query_ids, search_results)

    print("\nEvaluating...")
    metrics = compute_all_metrics(rankings, qrels)
    print_metrics(metrics, method_name=method_name)
    save_baseline_results(metrics, rankings, output_dir, method_name=method_name, top_k=top_k)

    return metrics
