"""
语义检索基线 + 查询分解增强 (Dense Retrieval with Query Decomposition)

基于 dense_baseline.py，增加查询分解功能：
1. 将复杂查询分解为多个子步骤
2. 用 [SEP] 增强子查询（保留原始查询上下文）
3. 原始查询 + 增强子查询嵌入融合
4. 融合后的嵌入用于检索
"""

import warnings

warnings.filterwarnings("ignore", category=FutureWarning, module="deepspeed")
warnings.filterwarnings("ignore", category=UserWarning, module="accelerate")

import json
import time
from pathlib import Path

import numpy as np
from typing import Dict, List, Tuple, Optional
from tqdm import tqdm

from tool_retrieval.config import exconfig
from tool_retrieval.utils.utils import (
    load_and_prepare_data, results_to_rankings, save_baseline_results,
    create_base_parser, print_banner, cache_embeddings,
)
from tool_retrieval.evaluator.eval_metrics import compute_all_metrics, print_metrics


class DenseDecomposeRetriever:
    """语义检索器 + 查询分解增强"""

    def __init__(self, model_name: str = exconfig.model_name, device: str = "cuda"):
        """
        初始化检索器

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
        """编码文档"""
        print(f"Encoding {len(texts)} documents...")
        emb = self.model.encode(texts, batch_size=batch_size, show_progress_bar=True, normalize_embeddings=True)
        return emb

    def encode_texts(self, texts: List[str], batch_size: int = exconfig.batch_size) -> np.ndarray:
        """编码任意文本列表"""
        return self.model.encode(texts, batch_size=batch_size, show_progress_bar=False, normalize_embeddings=True)

    def enhance_subqueries(
        self,
        original_queries: List[str],
        decomposed_queries: Dict[int, List[str]],
        query_ids: List[int],
        orig_weight: float = 0.6,
    ) -> np.ndarray:
        """
        增强子查询嵌入

        核心思路：
        1. 用 [SEP] 将原始查询和子查询拼接
        2. 编码增强后的子查询
        3. 与原始查询嵌入融合

        Args:
            original_queries: 原始查询列表
            decomposed_queries: 分解后的查询 {query_id: [steps]}
            query_ids: 查询ID列表
            orig_weight: 原始查询权重 (0-1)

        Returns:
            融合后的查询嵌入矩阵
        """
        print(f"Enhancing subqueries with orig_weight={orig_weight}...")

        # 编码原始查询
        orig_embs = self.encode_texts(original_queries)

        # 对每个查询，构建增强嵌入
        enhanced_embs = []
        num_decomposed = 0

        for i, qid in enumerate(tqdm(query_ids, desc="Enhancing")):
            if qid in decomposed_queries and decomposed_queries[qid]:
                # 有分解结果：用 [SEP] 增强子查询
                steps = decomposed_queries[qid]
                enhanced_steps = [f"{original_queries[i]} [SEP] {step}" for step in steps]

                # 编码增强后的子查询
                step_embs = self.encode_texts(enhanced_steps)

                # 子查询的加权平均（与原始查询相似度高的权重更大）
                sims = step_embs @ orig_embs[i]
                weights = np.exp(sims * 10)
                weights = weights / weights.sum()
                step_agg = (weights[:, None] * step_embs).sum(axis=0)

                # 与原始查询融合
                q_emb = orig_weight * orig_embs[i] + (1 - orig_weight) * step_agg
                q_emb = q_emb / np.linalg.norm(q_emb)

                num_decomposed += 1
            else:
                # 无分解结果：使用原始查询
                q_emb = orig_embs[i]

            enhanced_embs.append(q_emb)

        print(f"  Decomposed: {num_decomposed}/{len(query_ids)} queries")
        return np.array(enhanced_embs)

    def search(self, query_embedding: np.ndarray, top_k: int = 100) -> List[Tuple[int, float]]:
        """检索相关文档"""
        scores = np.dot(self.doc_embeddings, query_embedding)
        top_indices = np.argsort(scores)[-top_k:][::-1]

        results = []
        for idx in top_indices:
            if scores[idx] > 0:
                results.append((self.docids[idx], float(scores[idx])))
        return results

    def batch_search(self, query_embeddings: np.ndarray, top_k: int = 100) -> List[List[Tuple[int, float]]]:
        """批量检索"""
        print("Running retrieval...")
        results = []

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


def load_decomposed_queries(path: Path) -> Dict[int, List[str]]:
    """
    加载分解后的查询

    Args:
        path: JSONL 文件路径

    Returns:
        {query_id: [steps]} 映射
    """
    decomposed = {}
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                item = json.loads(line)
                query_id = int(item["query_id"])
                steps = item.get("steps", [])
                if steps:
                    decomposed[query_id] = steps
    return decomposed


def run_dense_decompose(
    data_dir: str,
    output_dir: str,
    decomposed_path: str,
    model_name: str = exconfig.model_name,
    device: str = "cuda",
    batch_size: int = exconfig.batch_size,
    top_k: int = exconfig.dense_cfg.top_k,
    orig_weight: float = 0.6,
    candidate_scope: str = "corpus",
) -> Dict[str, float]:
    """
    运行语义检索 + 查询分解增强

    Args:
        data_dir: 数据目录
        output_dir: 输出目录
        decomposed_path: 分解结果 JSONL 路径
        model_name: 预训练模型名称
        device: 计算设备
        batch_size: 批处理大小
        top_k: 检索前k个结果
        orig_weight: 原始查询权重 (0-1)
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

    print(f"\nLoading decomposed queries from {decomposed_path}")
    decomposed_map = load_decomposed_queries(Path(decomposed_path))

    # 统计分解情况
    num_decomposed = sum(1 for qid in query_ids if qid in decomposed_map)
    total_steps = sum(len(decomposed_map.get(qid, [])) for qid in query_ids)
    print(f"Decomposed: {num_decomposed}/{len(query_ids)} queries, "
          f"{total_steps} total steps (avg {total_steps / max(num_decomposed, 1):.1f})")

    retriever = DenseDecomposeRetriever(model_name=model_name, device=device)

    retriever.docids = docids
    retriever.encode_documents(docids, doc_texts, batch_size=batch_size)

    # 增强查询嵌入
    query_embeddings = retriever.enhance_subqueries(
        query_texts, decomposed_map, query_ids, orig_weight=orig_weight
    )

    print("\nRunning retrieval...")
    start_time = time.time()
    search_results = retriever.batch_search(query_embeddings, top_k=top_k)
    retrieval_time = time.time() - start_time
    print(f"Retrieval completed in {retrieval_time:.2f} seconds")

    rankings = results_to_rankings(query_ids, search_results)

    model_short = model_name.split("/")[-1]
    method_name = f"Dense+Decompose({model_short};orig_w={orig_weight})"

    metrics = compute_all_metrics(rankings, qrels)
    print_metrics(metrics, method_name=method_name)

    save_baseline_results(metrics, rankings, output_dir, method_name=method_name, top_k=top_k)

    return metrics


def main():
    parser = create_base_parser(description="Dense Retrieval with Query Decomposition")
    parser.add_argument("--output_dir", type=str, default=str(exconfig.result_dir))
    parser.add_argument("--model_name", type=str, default=exconfig.model_name)
    parser.add_argument("--batch_size", type=int, default=exconfig.batch_size)
    parser.add_argument(
        "--decomposed_path",
        type=str,
        default=str(exconfig.data_dir / "test_decomposed.jsonl"),
        help="分解结果 JSONL 文件路径",
    )
    parser.add_argument(
        "--orig_weight",
        type=float,
        default=0.6,
        help="原始查询权重 (0-1, 默认 0.6)",
    )
    parser.add_argument(
        "--candidate_scope",
        type=str,
        default="corpus",
        choices=["corpus", "testset"],
        help="候选池范围: corpus=全量语料, testset=仅测试集文档",
    )

    args = parser.parse_args()
    print_banner(
        "Dense+Decompose",
        args,
        extra_lines=[
            f"Model: {args.model_name}",
            f"Batch size: {args.batch_size}",
            f"Decomposed path: {args.decomposed_path}",
            f"Original weight: {args.orig_weight}",
            f"Candidate scope: {args.candidate_scope}",
        ],
    )

    metrics = run_dense_decompose(
        data_dir=args.data_dir,
        output_dir=args.output_dir,
        decomposed_path=args.decomposed_path,
        model_name=args.model_name,
        device=args.device,
        batch_size=args.batch_size,
        top_k=args.top_k,
        orig_weight=args.orig_weight,
        candidate_scope=args.candidate_scope,
    )

    print("\nDense Decompose completed!")


if __name__ == "__main__":
    main()
