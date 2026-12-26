"""
稠密检索 + Cross-Encoder 重排序基线 (Dense Retrieval + Cross-Encoder Reranking)

流程：
1. 双塔模型（DenseRetriever）粗排，召回 top-k_recall 个候选
2. Cross-Encoder 对每个 (query, candidate) 做细粒度打分
3. 按 cross-encoder 分数重排，取 top-k
"""

import warnings

warnings.filterwarnings("ignore", category=FutureWarning, module="deepspeed")
warnings.filterwarnings("ignore", category=UserWarning, module="accelerate")

import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
from tqdm import tqdm

from tool_retrieval.config import exconfig
from baseline.dense_baseline import DenseRetriever
from tool_retrieval.utils.utils import (
    load_and_prepare_data,
    results_to_rankings,
    save_baseline_results,
    create_base_parser,
    print_banner,
)
from tool_retrieval.evaluator.eval_metrics import compute_all_metrics, print_metrics


class CrossEncoderReranker:
    """Cross-Encoder 重排序器"""

    def __init__(self, model_name: str = "BAAI/bge-reranker-base", device: str = "cuda"):
        """
        初始化 Cross-Encoder

        Args:
            model_name: Cross-Encoder 模型名称
            device: 计算设备
        """
        from sentence_transformers import CrossEncoder

        print(f"Loading cross-encoder: {model_name}")
        self.model = CrossEncoder(model_name, device=device, max_length=512)
        self.model_name = model_name

    def rerank(
        self,
        query: str,
        candidates: List[Tuple[int, str]],
        top_k: int = 20,
    ) -> List[Tuple[int, float]]:
        """对单个查询的候选文档重排序

        Args:
            query: 查询文本
            candidates: 候选 (docid, doc_text) 列表
            top_k: 返回数量

        Returns:
            重排后的 (docid, score) 列表
        """
        if not candidates:
            return []

        # 构建 (query, doc) 对
        pairs = [(query, doc_text) for _, doc_text in candidates]
        docids = [docid for docid, _ in candidates]

        # Cross-Encoder 打分
        scores = self.model.predict(pairs, show_progress_bar=False)

        # 排序取 top-k
        scored = list(zip(docids, scores.tolist()))
        scored.sort(key=lambda x: x[1], reverse=True)

        return scored[:top_k]

    def batch_rerank(
        self,
        queries: List[str],
        candidates_per_query: List[List[Tuple[int, str]]],
        top_k: int = 20,
        batch_size: int = 64,
    ) -> List[List[Tuple[int, float]]]:
        """批量重排序

        Args:
            queries: 查询文本列表
            candidates_per_query: 每个查询的候选 (docid, doc_text) 列表
            top_k: 每个查询返回数量
            batch_size: cross-encoder 推理批大小

        Returns:
            每个查询的重排结果
        """
        all_pairs = []
        query_candidate_counts = []  # 每个查询有几个候选

        for query, candidates in zip(queries, candidates_per_query):
            query_candidate_counts.append(len(candidates))
            for _, doc_text in candidates:
                all_pairs.append((query, doc_text))

        print(f"Cross-encoder scoring {len(all_pairs)} (query, doc) pairs...")
        all_scores = self.model.predict(all_pairs, batch_size=batch_size, show_progress_bar=True)

        # 按查询拆分分数并重排
        results = []
        offset = 0
        for i, (query, candidates) in enumerate(zip(queries, candidates_per_query)):
            n = query_candidate_counts[i]
            scores = all_scores[offset : offset + n]
            offset += n

            docids = [docid for docid, _ in candidates]
            scored = list(zip(docids, scores.tolist()))
            scored.sort(key=lambda x: x[1], reverse=True)
            results.append(scored[:top_k])

        return results


def run_rerank_baseline(
    data_dir: str,
    output_dir: str,
    model_name: str = exconfig.model_name,
    reranker_name: str = "BAAI/bge-reranker-base",
    device: str = "cuda",
    batch_size: int = exconfig.batch_size,
    top_k: int = exconfig.dense_cfg.top_k,
    recall_k: int = 20,
    candidate_scope: str = "corpus",
) -> Dict[str, float]:
    """
    运行稠密检索 + Cross-Encoder 重排序基线

    Args:
        data_dir: 数据目录
        output_dir: 输出目录
        model_name: 双塔模型名称（粗排）
        reranker_name: Cross-Encoder 模型名称（精排）
        device: 计算设备
        batch_size: 批处理大小
        top_k: 最终返回数量
        recall_k: 粗排召回数量
        candidate_scope: 候选池范围

    Returns:
        评估指标
    """
    Path(output_dir).mkdir(parents=True, exist_ok=True)

    docids, doc_texts, query_ids, query_texts, qrels, corpus = load_and_prepare_data(data_dir)

    # 根据候选池范围过滤文档
    if candidate_scope == "testset":
        test_docids = set()
        for doc_list in qrels.values():
            test_docids.update(doc_list)
        filtered = [(did, txt) for did, txt in zip(docids, doc_texts) if did in test_docids]
        docids = [did for did, _ in filtered]
        doc_texts = [txt for _, txt in filtered]
        print(f"Candidate pool filtered to test set: {len(docids)} documents")

    # Stage 1: 双塔粗排
    print("\n" + "=" * 60)
    print(f"Stage 1: Dense Recall (top-{recall_k})")
    print("=" * 60)

    retriever = DenseRetriever(model_name=model_name, device=device)
    retriever.encode_documents(docids, doc_texts, batch_size=batch_size)
    query_embeddings = retriever.encode_queries(query_texts, batch_size=batch_size)

    start_time = time.time()
    recall_results = retriever.batch_search(query_embeddings, top_k=recall_k)
    recall_time = time.time() - start_time
    print(f"Dense recall completed in {recall_time:.2f} seconds")

    # 构建 docid -> doc_text 映射
    docid_to_text = {did: txt for did, txt in zip(docids, doc_texts)}

    # 为每个查询构建候选 (docid, doc_text) 列表
    candidates_per_query = []
    for query_results in recall_results:
        candidates = [
            (docid, docid_to_text[docid])
            for docid, _ in query_results
            if docid in docid_to_text
        ]
        candidates_per_query.append(candidates)

    avg_candidates = np.mean([len(c) for c in candidates_per_query])
    print(f"Average candidates per query: {avg_candidates:.1f}")

    # Stage 2: Cross-Encoder 精排
    print("\n" + "=" * 60)
    print(f"Stage 2: Cross-Encoder Reranking (top-{top_k})")
    print("=" * 60)

    reranker = CrossEncoderReranker(model_name=reranker_name, device=device)

    start_time = time.time()
    reranked_results = reranker.batch_rerank(
        query_texts, candidates_per_query, top_k=top_k, batch_size=64,
    )
    rerank_time = time.time() - start_time
    print(f"Reranking completed in {rerank_time:.2f} seconds")

    rankings = results_to_rankings(query_ids, reranked_results)

    model_short = model_name.split("/")[-1]
    reranker_short = reranker_name.split("/")[-1]
    scope_suffix = f";scope={candidate_scope}" if candidate_scope != "corpus" else ""
    method_name = f"Dense+Rerank(recall={recall_k}{scope_suffix})"

    metrics = compute_all_metrics(rankings, qrels)
    print_metrics(metrics, method_name=method_name)

    save_baseline_results(metrics, rankings, output_dir, method_name=method_name, top_k=top_k)

    return metrics


def main():
    parser = create_base_parser(description="Dense Retrieval + Cross-Encoder Reranking Baseline")
    parser.add_argument("--output_dir", type=str, default=str(exconfig.result_dir))
    parser.add_argument("--model_name", type=str, default=exconfig.model_name,
                        help="双塔模型名称（粗排阶段）")
    parser.add_argument("--batch_size", type=int, default=exconfig.batch_size)
    parser.add_argument(
        "--reranker_name", type=str, default="BAAI/bge-reranker-base",
        help="Cross-Encoder 重排序模型名称",
    )
    parser.add_argument(
        "--recall_k", type=int, default=40,
        help="粗排召回数量",
    )
    parser.add_argument(
        "--candidate_scope", type=str, default="corpus",
        choices=["corpus", "testset"],
        help="候选池范围: corpus=全量语料, testset=仅测试集文档",
    )

    args = parser.parse_args()

    print_banner(
        "Dense+Rerank",
        args,
        extra_lines=[
            f"Dense model: {args.model_name}",
            f"Reranker: {args.reranker_name}",
            f"Recall k: {args.recall_k}",
            f"Batch size: {args.batch_size}",
            f"Candidate scope: {args.candidate_scope}",
        ],
    )

    metrics = run_rerank_baseline(
        data_dir=args.data_dir,
        output_dir=args.output_dir,
        model_name=args.model_name,
        reranker_name=args.reranker_name,
        device=args.device,
        batch_size=args.batch_size,
        top_k=args.top_k,
        recall_k=args.recall_k,
        candidate_scope=args.candidate_scope,
    )

    print("\nDense+Rerank Baseline completed!")


if __name__ == "__main__":
    main()
