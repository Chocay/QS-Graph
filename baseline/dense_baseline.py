"""
语义检索基线 (Dense Retrieval)
"""

import warnings

warnings.filterwarnings("ignore", category=FutureWarning, module="deepspeed")
warnings.filterwarnings("ignore", category=UserWarning, module="accelerate")

import time
from pathlib import Path

import numpy as np
from typing import Dict, List, Tuple, Optional
from tqdm import tqdm

from tool_retrieval.config import exconfig
from tool_retrieval.utils.utils import (
    load_and_prepare_data,
    results_to_rankings,
    save_baseline_results,
    create_base_parser,
    print_banner,
    cache_embeddings,
)
from tool_retrieval.evaluator.eval_metrics import compute_all_metrics, print_metrics


class DenseRetriever:
    """语义检索器"""

    def __init__(self, model_name: str = exconfig.model_name, device: str = "cuda"):
        """
        初始化语义检索器

        Args:
            model_name: 预训练模型名称
            device: 计算设备 (cuda/cpu)
        """
        print(f"Loading model: {model_name}")
        from sentence_transformers import SentenceTransformer

        self.model = SentenceTransformer(model_name, device=device)
        self.model_name = model_name
        self.docids = []
        self.doc_embeddings = None

    @cache_embeddings
    def encode_documents(self, docids: List[int], texts: List[str], batch_size: int = exconfig.batch_size):
        """
        编码文档

        Args:
            docids: 文档ID列表
            texts: 文档文本列表
            batch_size: 批处理大小
        """
        print(f"Encoding {len(texts)} documents...")
        emb = self.model.encode(texts, batch_size=batch_size, show_progress_bar=True, normalize_embeddings=True)
        return emb

    @cache_embeddings
    def encode_queries(self, queries: List[str], batch_size: int = exconfig.batch_size) -> np.ndarray:
        """
        编码查询

        Args:
            queries: 查询文本列表
            batch_size: 批处理大小

        Returns:
            查询嵌入矩阵
        """
        print(f"Encoding {len(queries)} queries...")
        return self.model.encode(queries, batch_size=batch_size, show_progress_bar=True, normalize_embeddings=True)

    def search(self, query_embedding: np.ndarray, top_k: int = 100) -> List[Tuple[int, float]]:
        """
        检索相关文档

        Args:
            query_embedding: 查询嵌入向量
            top_k: 返回前k个结果

        Returns:
            (docid, score)列表
        """
        # 计算余弦相似度
        scores = np.dot(self.doc_embeddings, query_embedding)

        # 获取top-k索引
        top_indices = np.argsort(scores)[-top_k:][::-1]

        results = []
        for idx in top_indices:
            if scores[idx] > 0:
                results.append((self.docids[idx], float(scores[idx])))

        return results

    def batch_search(self, query_embeddings: np.ndarray, top_k: int = 100) -> List[List[Tuple[int, float]]]:
        """
        批量检索

        Args:
            query_embeddings: 查询嵌入矩阵
            top_k: 返回前k个结果

        Returns:
            每个查询的(docid, score)列表
        """
        print("Running retrieval...")
        results = []

        # 使用矩阵乘法加速批量检索
        all_scores = np.dot(query_embeddings, self.doc_embeddings.T)

        for i in tqdm(range(len(query_embeddings)), desc="Searching"):
            scores = all_scores[i]
            top_indices = np.argsort(scores)[-top_k:][::-1]

            query_results = []
            for idx in top_indices:
                if scores[idx] > 0:
                    query_results.append((self.docids[idx], float(scores[idx])))
            results.append(query_results)

        return results


def run_dense_baseline(
    data_dir: str,
    output_dir: str,
    model_name: str = exconfig.dense_cfg.model_name,
    device: str = "cuda",
    batch_size: int = exconfig.dense_cfg.batch_size,
    top_k: int = exconfig.dense_cfg.top_k,
    candidate_scope: str = "corpus",
) -> Dict[str, float]:
    """
    运行语义检索基线

    Args:
        data_dir: 数据目录
        output_dir: 输出目录
        model_name: 预训练模型名称
        device: 计算设备
        batch_size: 批处理大小
        top_k: 检索前k个结果
        candidate_scope: 候选池范围，'corpus'=全量语料，'testset'=仅测试集出现的文档

    Returns:
        评估指标
    """
    Path(output_dir).mkdir(parents=True, exist_ok=True)

    docids, doc_texts, query_ids, query_texts, qrels, corpus = load_and_prepare_data(data_dir)

    # 根据候选池范围过滤文档
    if candidate_scope == "testset":
        # 收集测试集 qrels 中出现的所有 docid
        test_docids = set()
        for doc_list in qrels.values():
            test_docids.update(doc_list)
        # 过滤，只保留测试集中出现的文档
        filtered = [(did, txt) for did, txt in zip(docids, doc_texts) if did in test_docids]
        docids = [did for did, _ in filtered]
        doc_texts = [txt for _, txt in filtered]
        print(f"Candidate pool filtered to test set: {len(docids)} documents (from full corpus)")

    retriever = DenseRetriever(model_name=model_name, device=device)

    retriever.encode_documents(docids, doc_texts, batch_size=batch_size)
    query_embeddings = retriever.encode_queries(query_texts, batch_size=batch_size)

    print("\nRunning retrieval...")
    start_time = time.time()
    search_results = retriever.batch_search(query_embeddings, top_k=top_k)
    retrieval_time = time.time() - start_time
    print(f"Retrieval completed in {retrieval_time:.2f} seconds")

    rankings = results_to_rankings(query_ids, search_results)

    model_short_name = model_name.split("/")[-1]
    scope_suffix = f";scope={candidate_scope}" if candidate_scope != "corpus" else ""
    method_name = f"Dense ({model_short_name}{scope_suffix})"
    metrics = compute_all_metrics(rankings, qrels)
    print_metrics(metrics, method_name=method_name)

    save_baseline_results(metrics, rankings, output_dir, method_name=method_name, top_k=top_k)

    return metrics


def main():
    parser = create_base_parser(description="Dense Retrieval Baseline for Tool Retrieval")
    parser.add_argument("--output_dir", type=str, default=str(exconfig.result_dir))
    parser.add_argument("--model_name", type=str, default=exconfig.dense_cfg.model_name)
    parser.add_argument("--batch_size", type=int, default=exconfig.dense_cfg.batch_size)
    parser.add_argument(
        "--candidate_scope",
        type=str,
        default="corpus",
        choices=["corpus", "testset"],
        help="候选池范围: corpus=全量语料, testset=仅测试集文档",
    )

    args = parser.parse_args()
    print_banner(
        "Dense",
        args,
        extra_lines=[
            f"Model: {args.model_name}",
            f"Batch size: {args.batch_size}",
            f"Candidate scope: {args.candidate_scope}",
        ],
    )

    metrics = run_dense_baseline(
        data_dir=args.data_dir,
        output_dir=args.output_dir,
        model_name=args.model_name,
        device=args.device,
        batch_size=args.batch_size,
        top_k=args.top_k,
        candidate_scope=args.candidate_scope,
    )

    print("\nDense Baseline completed!")


if __name__ == "__main__":
    main()
