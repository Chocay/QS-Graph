"""
混合检索基线 (Hybrid Retrieval)
结合BM25和语义检索，支持多种分数融合策略

融合策略：
- score_minmax: min-max 归一化后线性插值（推荐）
- rank: 基于排名的融合（倒数排名加权）
- rrf: Reciprocal Rank Fusion（经典方法，无需调 alpha）
"""

import time
from pathlib import Path

import numpy as np
from typing import Dict, List, Tuple
from tqdm import tqdm

from tool_retrieval.config import exconfig
from baseline.bm25_baseline import BM25Retriever, tokenize
from baseline.dense_baseline import DenseRetriever
from tool_retrieval.utils.utils import (
    load_and_prepare_data,
    results_to_rankings,
    save_baseline_results,
    create_base_parser,
    print_banner,
    preprocess_text
)
from tool_retrieval.evaluator.eval_metrics import compute_all_metrics, print_metrics


def _minmax_normalize(scores: Dict[int, float]) -> Dict[int, float]:
    """Min-max 归一化到 [0, 1]"""
    if not scores:
        return scores
    vals = list(scores.values())
    lo, hi = min(vals), max(vals)
    rng = hi - lo if hi > lo else 1.0
    return {k: (v - lo) / rng for k, v in scores.items()}


def _rank_normalize(scores: Dict[int, float], n_total: int) -> Dict[int, float]:
    """排名归一化：rank_i -> (N - rank_i) / N，排名越靠前分数越高"""
    sorted_docs = sorted(scores.items(), key=lambda x: x[1], reverse=True)
    result = {}
    for rank, (docid, _) in enumerate(sorted_docs, 1):
        result[docid] = (n_total - rank) / n_total
    return result


class HybridRetriever:
    """混合检索器"""

    def __init__(self,
                 bm25_k1: float = exconfig.bm25_cfg.k1,
                 bm25_b: float = exconfig.bm25_cfg.b,
                 model_name: str = exconfig.model_name,
                 device: str = 'cuda',
                 alpha: float = exconfig.hybrid_alpha,
                 fusion_strategy: str = "score_minmax"):
        """
        初始化混合检索器

        Args:
            bm25_k1: BM25参数k1
            bm25_b: BM25参数b
            model_name: 预训练模型名称
            device: 计算设备
            alpha: BM25权重 (1-alpha为语义检索权重)，rrf 策略忽略此参数
            fusion_strategy: 融合策略 ('score_minmax' | 'rank' | 'rrf')
        """
        self.alpha = alpha
        self.fusion_strategy = fusion_strategy
        self.bm25_retriever = BM25Retriever(k1=bm25_k1, b=bm25_b)
        self.dense_retriever = DenseRetriever(model_name=model_name, device=device)
        self.n_docs = 0

    def build_index(self, docids: List[int], texts: List[str],
                    batch_size: int = exconfig.batch_size) -> None:
        """构建索引"""
        self.bm25_retriever.build_index(docids, texts)
        self.dense_retriever.encode_documents(docids, texts, batch_size=batch_size)
        self.n_docs = len(docids)

    def _get_bm25_scores(self, query: str) -> Dict[int, float]:
        """获取全量 BM25 分数（不截断）"""
        query_tokens = tokenize(query)
        scores = self.bm25_retriever.bm25.get_scores(query_tokens)
        return {self.bm25_retriever.docids[i]: float(scores[i])
                for i in range(len(scores)) if scores[i] > 0}

    def _get_dense_scores(self, query_embedding: np.ndarray) -> Dict[int, float]:
        """获取全量 Dense 分数（不截断）"""
        scores = np.dot(self.dense_retriever.doc_embeddings, query_embedding)
        return {self.dense_retriever.docids[i]: float(scores[i])
                for i in range(len(scores)) if scores[i] > 0}

    def search(self, query: str, query_embedding: np.ndarray,
               top_k: int = 100) -> List[Tuple[int, float]]:
        """
        混合检索

        Args:
            query: 查询文本
            query_embedding: 查询嵌入向量
            top_k: 返回前k个结果

        Returns:
            (docid, score)列表
        """
        bm25_scores = self._get_bm25_scores(query)
        dense_scores = self._get_dense_scores(query_embedding)

        if self.fusion_strategy == "score_minmax":
            return self._fuse_score_minmax(bm25_scores, dense_scores, top_k)
        elif self.fusion_strategy == "rank":
            return self._fuse_rank(bm25_scores, dense_scores, top_k)
        elif self.fusion_strategy == "rrf":
            return self._fuse_rrf(bm25_scores, dense_scores, top_k)
        else:
            raise ValueError(f"Unknown fusion strategy: {self.fusion_strategy}")

    def _fuse_score_minmax(self, bm25_scores: Dict[int, float],
                           dense_scores: Dict[int, float],
                           top_k: int) -> List[Tuple[int, float]]:
        """Min-max 归一化后线性插值"""
        bm25_norm = _minmax_normalize(bm25_scores)
        dense_norm = _minmax_normalize(dense_scores)

        all_docids = set(bm25_norm.keys()) | set(dense_norm.keys())
        hybrid_scores = {}
        for docid in all_docids:
            b = bm25_norm.get(docid, 0.0)
            d = dense_norm.get(docid, 0.0)
            hybrid_scores[docid] = self.alpha * b + (1 - self.alpha) * d

        sorted_docs = sorted(hybrid_scores.items(), key=lambda x: x[1], reverse=True)
        return sorted_docs[:top_k]

    def _fuse_rank(self, bm25_scores: Dict[int, float],
                   dense_scores: Dict[int, float],
                   top_k: int) -> List[Tuple[int, float]]:
        """基于排名的融合：rank_score = (N - rank) / N"""
        bm25_ranked = _rank_normalize(bm25_scores, self.n_docs)
        dense_ranked = _rank_normalize(dense_scores, self.n_docs)

        all_docids = set(bm25_ranked.keys()) | set(dense_ranked.keys())
        hybrid_scores = {}
        for docid in all_docids:
            b = bm25_ranked.get(docid, 0.0)
            d = dense_ranked.get(docid, 0.0)
            hybrid_scores[docid] = self.alpha * b + (1 - self.alpha) * d

        sorted_docs = sorted(hybrid_scores.items(), key=lambda x: x[1], reverse=True)
        return sorted_docs[:top_k]

    def _fuse_rrf(self, bm25_scores: Dict[int, float],
                  dense_scores: Dict[int, float],
                  top_k: int, k: int = 60) -> List[Tuple[int, float]]:
        """
        Reciprocal Rank Fusion (RRF)
        score(d) = Σ 1 / (k + rank_i(d))
        无需归一化，无需调 alpha，经典且稳健。
        """
        bm25_sorted = sorted(bm25_scores.items(), key=lambda x: x[1], reverse=True)
        dense_sorted = sorted(dense_scores.items(), key=lambda x: x[1], reverse=True)

        bm25_rank = {docid: rank for rank, (docid, _) in enumerate(bm25_sorted, 1)}
        dense_rank = {docid: rank for rank, (docid, _) in enumerate(dense_sorted, 1)}

        all_docids = set(bm25_scores.keys()) | set(dense_scores.keys())
        hybrid_scores = {}
        for docid in all_docids:
            rrf = 0.0
            if docid in bm25_rank:
                rrf += 1.0 / (k + bm25_rank[docid])
            if docid in dense_rank:
                rrf += 1.0 / (k + dense_rank[docid])
            hybrid_scores[docid] = rrf

        sorted_docs = sorted(hybrid_scores.items(), key=lambda x: x[1], reverse=True)
        return sorted_docs[:top_k]

    def batch_search(self, queries: List[str], query_embeddings: np.ndarray,
                     top_k: int = 100) -> List[List[Tuple[int, float]]]:
        """批量混合检索"""
        results = []
        for i in tqdm(range(len(queries)), desc="Hybrid searching"):
            result = self.search(queries[i], query_embeddings[i], top_k=top_k)
            results.append(result)
        return results


def run_hybrid_baseline(data_dir: str,
                        output_dir: str,
                        model_name: str = exconfig.model_name,
                        device: str = 'cuda',
                        batch_size: int = exconfig.batch_size,
                        top_k: int = exconfig.dense_cfg.top_k,
                        alpha: float = exconfig.hybrid_alpha,
                        bm25_k1: float = exconfig.bm25_cfg.k1,
                        bm25_b: float = exconfig.bm25_cfg.b,
                        fusion_strategy: str = "score_minmax") -> Dict[str, float]:
    """
    运行混合检索基线
    """
    Path(output_dir).mkdir(parents=True, exist_ok=True)

    docids, doc_texts, query_ids, query_texts, qrels, _ = load_and_prepare_data(data_dir)

    # 初始化混合检索器
    retriever = HybridRetriever(
        bm25_k1=bm25_k1,
        bm25_b=bm25_b,
        model_name=model_name,
        device=device,
        alpha=alpha,
        fusion_strategy=fusion_strategy,
    )

    retriever.build_index(docids, doc_texts, batch_size=batch_size)

    query_embeddings = retriever.dense_retriever.encode_queries(query_texts, batch_size=batch_size)

    print(f"\nRunning hybrid retrieval (strategy={fusion_strategy}, alpha={alpha})...")
    start_time = time.time()
    search_results = retriever.batch_search(query_texts, query_embeddings, top_k=top_k)
    retrieval_time = time.time() - start_time
    print(f"Retrieval completed in {retrieval_time:.2f} seconds")

    rankings = results_to_rankings(query_ids, search_results)

    model_short_name = model_name.split('/')[-1]
    if fusion_strategy == "rrf":
        method_name = f'Hybrid-RRF ({model_short_name})'
    else:
        method_name = f'Hybrid-{fusion_strategy} ({model_short_name} α={alpha})'

    metrics = compute_all_metrics(rankings, qrels)
    print_metrics(metrics, method_name=method_name)

    save_baseline_results(metrics, rankings, output_dir, method_name=method_name, top_k=top_k)

    return metrics


def main():
    parser = create_base_parser(description='Hybrid Retrieval Baseline for Tool Retrieval')
    parser.add_argument('--output_dir', type=str, default=str(exconfig.result_dir))
    parser.add_argument('--model_name', type=str, default=exconfig.model_name)
    parser.add_argument('--batch_size', type=int, default=exconfig.batch_size)
    parser.add_argument('--alpha', type=float, default=exconfig.hybrid_alpha)
    parser.add_argument('--bm25_k1', type=float, default=exconfig.bm25_cfg.k1)
    parser.add_argument('--bm25_b', type=float, default=exconfig.bm25_cfg.b)
    parser.add_argument('--fusion', type=str, default="score_minmax",
                        choices=["score_minmax", "rank", "rrf"],
                        help="Fusion strategy: 'score_minmax' (min-max + linear), 'rank' (rank-based), 'rrf' (Reciprocal Rank Fusion)")

    args = parser.parse_args()
    print_banner('Hybrid', args, extra_lines=[
        f"Model: {args.model_name}",
        f"Fusion strategy: {args.fusion}",
        f"BM25 weight (alpha): {args.alpha}" if args.fusion != "rrf" else "RRF (no alpha needed)",
    ])

    metrics = run_hybrid_baseline(
        data_dir=args.data_dir,
        output_dir=args.output_dir,
        model_name=args.model_name,
        device=args.device,
        batch_size=args.batch_size,
        top_k=args.top_k,
        alpha=args.alpha,
        bm25_k1=args.bm25_k1,
        bm25_b=args.bm25_b,
        fusion_strategy=args.fusion,
    )

    print("\nHybrid Baseline completed!")


if __name__ == '__main__':
    main()
