"""
TF-IDF 稀疏检索基线
"""

import time
from typing import Dict, List, Tuple

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from tqdm import tqdm

from tool_retrieval.config import exconfig
from tool_retrieval.utils.utils import (
    load_and_prepare_data,
    results_to_rankings,
    save_baseline_results,
    create_base_parser,
    print_banner,
    preprocess_text
)
from tool_retrieval.evaluator.eval_metrics import compute_all_metrics, print_metrics


class TFIDFRetriever:
    """TF-IDF 检索器"""

    def __init__(self, max_features: int = None, sublinear_tf: bool = True,
                 norm: str = 'l2', ngram_range: Tuple[int, int] = (1, 1)):
        """
        初始化 TF-IDF 检索器

        Args:
            max_features: 最大特征数（词汇表大小上限），None 表示不限制
            sublinear_tf: 是否使用 1 + log(tf) 替代 tf
            norm: 归一化方式 ('l1', 'l2', None)
            ngram_range: n-gram 范围，如 (1, 2) 表示 unigram + bigram
        """
        self.max_features = max_features
        self.sublinear_tf = sublinear_tf
        self.norm = norm
        self.ngram_range = ngram_range

        self.vectorizer = None
        self.docids = []
        self.doc_matrix = None  # scipy sparse matrix: (n_docs, n_features)

    def build_index(self, docids: List[int], texts: List[str]) -> None:
        """
        构建 TF-IDF 索引

        Args:
            docids: 文档 ID 列表
            texts: 文档文本列表
        """
        self.docids = docids

        print("Building TF-IDF index...")
        self.vectorizer = TfidfVectorizer(
            max_features=self.max_features,
            sublinear_tf=self.sublinear_tf,
            norm=self.norm,
            ngram_range=self.ngram_range,
            lowercase=True,
            token_pattern=r'(?u)\b\w+\b',
        )
        self.doc_matrix = self.vectorizer.fit_transform(texts)
        print(f"Index built with {len(docids)} documents, "
              f"vocabulary size: {len(self.vectorizer.vocabulary_)}")

    def search(self, query: str, top_k: int = 100) -> List[Tuple[int, float]]:
        """
        检索相关文档

        Args:
            query: 查询文本
            top_k: 返回前 k 个结果

        Returns:
            (docid, score) 列表，按分数降序排列
        """
        query_vec = self.vectorizer.transform([query])
        scores = cosine_similarity(query_vec, self.doc_matrix).flatten()

        # 获取 top-k 索引（按分数降序）
        if len(scores) <= top_k:
            top_indices = scores.argsort()[::-1]
        else:
            # argpartition 比 argsort 快，但只保证前 k 个无序
            top_indices = np.argpartition(scores, -top_k)[-top_k:]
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
            top_k: 返回前 k 个结果

        Returns:
            每个查询的 (docid, score) 列表
        """
        results = []
        for query in tqdm(queries, desc="Searching"):
            results.append(self.search(query, top_k))
        return results


def run_tfidf_baseline(data_dir: str,
                       output_dir: str,
                       max_features: int = None,
                       sublinear_tf: bool = True,
                       ngram_range: Tuple[int, int] = (1, 1),
                       top_k: int = exconfig.dense_cfg.top_k) -> Dict[str, float]:
    """
    运行 TF-IDF 基线

    Args:
        data_dir: 数据目录
        output_dir: 输出目录
        max_features: 最大特征数
        sublinear_tf: 是否使用 sublinear TF
        ngram_range: n-gram 范围
        top_k: 检索前 k 个结果

    Returns:
        评估指标字典
    """
    from pathlib import Path
    Path(output_dir).mkdir(parents=True, exist_ok=True)

    docids, doc_texts, query_ids, query_texts, qrels, _ = load_and_prepare_data(data_dir)

    retriever = TFIDFRetriever(
        max_features=max_features,
        sublinear_tf=sublinear_tf,
        ngram_range=ngram_range,
    )
    retriever.build_index(docids, doc_texts)

    print("\nRunning retrieval...")
    start_time = time.time()
    search_results = retriever.batch_search(query_texts, top_k=top_k)
    retrieval_time = time.time() - start_time
    print(f"Retrieval completed in {retrieval_time:.2f} seconds")

    rankings = results_to_rankings(query_ids, search_results)

    metrics = compute_all_metrics(rankings, qrels)
    print_metrics(metrics, method_name='TF-IDF')

    save_baseline_results(metrics, rankings, output_dir, method_name='TF-IDF', top_k=top_k)

    return metrics


def main():
    parser = create_base_parser(description='TF-IDF Baseline for Tool Retrieval')
    parser.add_argument('--output_dir', type=str, default=str(exconfig.result_dir))
    parser.add_argument('--max_features', type=int, default=None,
                        help='Maximum vocabulary size (default: unlimited)')
    parser.add_argument('--no_sublinear_tf', action='store_true',
                        help='Disable sublinear TF scaling (1 + log(tf))')
    parser.add_argument('--ngram_range', type=int, nargs=2, default=[1, 1],
                        metavar=('MIN', 'MAX'),
                        help='N-gram range, e.g. --ngram_range 1 2 for unigram+bigram')

    args = parser.parse_args()
    print_banner('TF-IDF', args, extra_lines=[
        f"TF-IDF parameters: max_features={args.max_features}, "
        f"sublinear_tf={not args.no_sublinear_tf}, "
        f"ngram_range={tuple(args.ngram_range)}"
    ])

    metrics = run_tfidf_baseline(
        data_dir=args.data_dir,
        output_dir=args.output_dir,
        max_features=args.max_features,
        sublinear_tf=not args.no_sublinear_tf,
        ngram_range=tuple(args.ngram_range),
        top_k=args.top_k
    )

    print("\nTF-IDF Baseline completed!")


if __name__ == '__main__':
    main()
