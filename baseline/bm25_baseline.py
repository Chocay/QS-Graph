"""
BM25 稀疏检索基线（numpy 向量化实现）
"""

import re
import time
from typing import Dict, List, Tuple

import numpy as np
from tqdm import tqdm

from tool_retrieval.config import exconfig
from tool_retrieval.utils.utils import (
    load_and_prepare_data,
    results_to_rankings,
    save_baseline_results,
    create_base_parser,
    print_banner
)
from tool_retrieval.evaluator.eval_metrics import compute_all_metrics, print_metrics


_TOKEN_PATTERN = re.compile(r'\b\w+\b')


def tokenize(text: str) -> List[str]:
    """
    分词函数，使用与 sklearn TfidfVectorizer 默认一致的词边界切分。

    Args:
        text: 输入文本

    Returns:
        分词结果列表
    """
    return _TOKEN_PATTERN.findall(text.lower())


class BM25Retriever:
    """BM25检索器（numpy 向量化实现）"""

    def __init__(self, k1: float = 1.5, b: float = 0.75, epsilon: float = 0.25):
        """
        初始化BM25检索器

        Args:
            k1: BM25参数k1
            b: BM25参数b
            epsilon: 负IDF的平滑系数（与rank_bm25一致）
        """
        self.k1 = k1
        self.b = b
        self.epsilon = epsilon
        self.docids: List[int] = []
        self.doc_len: np.ndarray = np.array([])   # 每篇文档的 token 数
        self.avgdl: float = 0.0
        self.N: int = 0
        self.inv_index: Dict[str, Dict[int, int]] = {}  # term -> {doc_idx: tf}
        self.idf: Dict[str, float] = {}                   # term -> idf

    def build_index(self, docids: List[int], texts: List[str]) -> None:
        """
        构建BM25倒排索引

        Args:
            docids: 文档ID列表
            texts: 文档文本列表
        """
        print("Building BM25 index...")
        self.docids = docids
        self.N = len(docids)

        # 分词 & 构建倒排索引
        doc_lens = []
        inv_index: Dict[str, Dict[int, int]] = {}

        for i, text in enumerate(tqdm(texts, desc="Tokenizing & indexing")):
            tokens = tokenize(text)
            doc_lens.append(len(tokens))
            # 统计词频
            tf_map: Dict[str, int] = {}
            for t in tokens:
                tf_map[t] = tf_map.get(t, 0) + 1
            for t, tf in tf_map.items():
                if t not in inv_index:
                    inv_index[t] = {}
                inv_index[t][i] = tf

        self.doc_len = np.array(doc_lens, dtype=np.float64)
        self.avgdl = float(self.doc_len.mean())
        self.inv_index = inv_index

        # 预计算 IDF（与 rank_bm25 BM25Okapi 一致）
        # idf = log(N - n + 0.5) - log(n + 0.5)，负 IDF 用 epsilon * avg_idf 替代
        idf_sum = 0.0
        negative_idfs = []
        for term, posting in inv_index.items():
            n_t = len(posting)
            idf = np.log(self.N - n_t + 0.5) - np.log(n_t + 0.5)
            self.idf[term] = idf
            idf_sum += idf
            if idf < 0:
                negative_idfs.append(term)
        avg_idf = idf_sum / len(self.idf) if self.idf else 0.0
        eps = self.epsilon * avg_idf
        for term in negative_idfs:
            self.idf[term] = eps

        print(f"Index built: {self.N} documents, {len(inv_index)} unique terms")

    def get_scores(self, query_tokens: List[str]) -> np.ndarray:
        """
        计算查询对所有文档的 BM25 得分（numpy 向量化）

        Args:
            query_tokens: 查询的 token 列表

        Returns:
            长度为 N 的得分数组
        """
        scores = np.zeros(self.N, dtype=np.float64)
        k1, b = self.k1, self.b

        for t in query_tokens:
            idf = self.idf.get(t)
            if idf is None:
                continue

            posting = self.inv_index[t]
            indices = np.fromiter(posting.keys(), dtype=np.intp)
            tfs = np.fromiter(posting.values(), dtype=np.float64)

            # BM25 TF 归一化
            tf_norm = (tfs * (k1 + 1)) / (tfs + k1 * (1 - b + b * self.doc_len[indices] / self.avgdl))
            scores[indices] += idf * tf_norm

        return scores

    def search(self, query: str, top_k: int = 100) -> List[Tuple[int, float]]:
        """
        检索相关文档

        Args:
            query: 查询文本
            top_k: 返回前k个结果

        Returns:
            (docid, score)列表
        """
        query_tokens = tokenize(query)
        scores = self.get_scores(query_tokens)

        # argpartition 比 argsort 快: O(n) vs O(n log n)
        if len(scores) > top_k:
            top_indices = np.argpartition(scores, -top_k)[-top_k:]
        else:
            top_indices = np.arange(len(scores))
        # 按分数降序排列
        top_indices = top_indices[np.argsort(scores[top_indices])[::-1]]

        results = []
        for idx in top_indices:
            if scores[idx] > 0:
                results.append((self.docids[idx], float(scores[idx])))

        return results

    def batch_search(self, queries: List[str], top_k: int = 100) -> List[List[Tuple[int, float]]]:
        """
        批量检索

        Args:
            queries: 查询文本列表
            top_k: 返回前k个结果

        Returns:
            每个查询的(docid, score)列表
        """
        results = []
        for query in tqdm(queries, desc="Searching"):
            results.append(self.search(query, top_k))
        return results


def run_bm25_baseline(data_dir: str,
                      output_dir: str,
                      k1: float = exconfig.bm25_cfg.k1,
                      b: float = exconfig.bm25_cfg.b,
                      top_k: int = exconfig.dense_cfg.top_k) -> Dict[str, float]:
    """
    运行BM25基线

    Args:
        data_dir: 数据目录
        output_dir: 输出目录
        k1: BM25参数k1
        b: BM25参数b
        top_k: 检索前k个结果

    Returns:
        评估指标
    """
    from pathlib import Path
    Path(output_dir).mkdir(parents=True, exist_ok=True)

    docids, doc_texts, query_ids, query_texts, qrels, _ = load_and_prepare_data(data_dir)

    retriever = BM25Retriever(k1=k1, b=b)
    retriever.build_index(docids, doc_texts)

    print("\nRunning retrieval...")
    start_time = time.time()
    search_results = retriever.batch_search(query_texts, top_k=top_k)
    retrieval_time = time.time() - start_time
    print(f"Retrieval completed in {retrieval_time:.2f} seconds")

    rankings = results_to_rankings(query_ids, search_results)

    metrics = compute_all_metrics(rankings, qrels)
    print_metrics(metrics, method_name='BM25')

    save_baseline_results(metrics, rankings, output_dir, method_name='BM25', top_k=top_k)

    return metrics


def main():
    parser = create_base_parser(description='BM25 Baseline for Tool Retrieval')
    parser.add_argument('--output_dir', type=str, default=str(exconfig.result_dir))
    parser.add_argument('--k1', type=float, default=exconfig.bm25_cfg.k1)
    parser.add_argument('--b', type=float, default=exconfig.bm25_cfg.b)

    args = parser.parse_args()
    print_banner('BM25', args, extra_lines=[f"BM25 parameters: k1={args.k1}, b={args.b}"])

    metrics = run_bm25_baseline(
        data_dir=args.data_dir,
        output_dir=args.output_dir,
        k1=args.k1,
        b=args.b,
        top_k=args.top_k
    )

    print("\nBM25 Baseline completed!")


if __name__ == '__main__':
    main()
