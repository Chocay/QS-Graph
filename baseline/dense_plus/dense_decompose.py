"""
分解检索基线 (Dense Retrieval with Query Decomposition)

增强策略：
- 将复杂查询分解为多个子步骤
- 每个子步骤独立进行稠密检索
- 取并集后用原始查询全局重排

依赖：
- 先运行 decompose_test_query.py 生成 data/test_decomposed.jsonl
"""

from __future__ import annotations

import warnings

warnings.filterwarnings("ignore", category=FutureWarning, module="deepspeed")
warnings.filterwarnings("ignore", category=UserWarning, module="accelerate")

import json
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
from tqdm import tqdm

from tool_retrieval.config import exconfig
from tool_retrieval.utils.utils import (
    load_and_prepare_data,
    results_to_rankings,
    save_baseline_results,
    create_base_parser,
    print_banner,
    preprocess_text,
)
from tool_retrieval.evaluator.eval_metrics import compute_all_metrics, print_metrics


# 分解检索器


class DecompositionRetriever:
    """分解检索器：支持子步骤独立检索 + 并集重排"""

    def __init__(self, model_name: str = exconfig.model_name, device: str = "cuda"):
        """
        初始化检索器

        Args:
            model_name: 预训练模型名称
            device: 计算设备
        """
        from sentence_transformers import SentenceTransformer

        print(f"Loading model: {model_name}")
        self.model = SentenceTransformer(model_name, device=device)
        self.model_name = model_name
        self.docids: List[int] = []
        self.docid_to_idx: Dict[int, int] = {}
        self.doc_embeddings: Optional[np.ndarray] = None

    def encode_documents(self, docids: List[int], texts: List[str], batch_size: int = exconfig.batch_size) -> None:
        """编码文档并建立索引映射"""
        self.docids = docids
        self.docid_to_idx = {docid: i for i, docid in enumerate(docids)}

        print(f"Encoding {len(texts)} documents...")
        self.doc_embeddings = self.model.encode(
            texts, batch_size=batch_size, show_progress_bar=True, normalize_embeddings=True
        )
        print(f"Document embeddings shape: {self.doc_embeddings.shape}")

    def encode_texts(self, texts: List[str], batch_size: int = exconfig.batch_size) -> np.ndarray:
        """编码任意文本列表"""
        return self.model.encode(
            texts, batch_size=batch_size, show_progress_bar=False, normalize_embeddings=True
        )

    def retrieve_per_step(
        self, step_embeddings: np.ndarray, top_k_per_step: int = 20
    ) -> List[List[Tuple[int, float]]]:
        """每个子步骤独立检索 top-k

        Args:
            step_embeddings: 子步骤嵌入矩阵 (num_steps, emb_dim)
            top_k_per_step: 每个子步骤返回的数量

        Returns:
            每个子步骤的 (docid, score) 列表
        """
        all_scores = np.dot(step_embeddings, self.doc_embeddings.T)
        results = []

        for i in range(len(step_embeddings)):
            scores = all_scores[i]
            top_indices = np.argsort(scores)[-top_k_per_step:][::-1]

            step_results = []
            for idx in top_indices:
                if scores[idx] > 0:
                    step_results.append((self.docids[idx], float(scores[idx])))
            results.append(step_results)

        return results

    def merge_and_rerank(
        self,
        step_results: List[List[Tuple[int, float]]],
        query_embedding: np.ndarray,
        top_k: int = 20,
        merge_strategy: str = "union_rerank",
    ) -> List[Tuple[int, float]]:
        """合并子步骤检索结果并重排

        Args:
            step_results: 每个子步骤的检索结果
            query_embedding: 原始查询的嵌入向量
            top_k: 最终返回数量
            merge_strategy: 合并策略
                - 'union_rerank': 取并集 + 原始查询重排
                - 'union_maxscore': 取并集 + 各步骤最高分
                - 'rrf': Reciprocal Rank Fusion

        Returns:
            合并后的 (docid, score) 列表
        """
        if merge_strategy == "union_rerank":
            return self._merge_union_rerank(step_results, query_embedding, top_k)
        elif merge_strategy == "union_maxscore":
            return self._merge_union_maxscore(step_results, top_k)
        elif merge_strategy == "rrf":
            return self._merge_rrf(step_results, top_k)
        else:
            raise ValueError(f"Unknown merge strategy: {merge_strategy}")

    def _merge_union_rerank(
        self,
        step_results: List[List[Tuple[int, float]]],
        query_embedding: np.ndarray,
        top_k: int,
    ) -> List[Tuple[int, float]]:
        """取并集 + 原始查询全局重排"""
        # 1. 收集所有候选 docid（并集）
        candidate_docids = set()
        for step_result in step_results:
            for docid, _ in step_result:
                candidate_docids.add(docid)

        if not candidate_docids:
            return []

        # 2. 用原始查询对候选集重新打分
        candidate_indices = [self.docid_to_idx[d] for d in candidate_docids if d in self.docid_to_idx]
        candidate_embs = self.doc_embeddings[candidate_indices]
        rerank_scores = np.dot(query_embedding, candidate_embs.T)

        # 3. 构建 (docid, score) 并排序
        candidate_docid_list = [self.docids[i] for i in candidate_indices]
        scored = list(zip(candidate_docid_list, rerank_scores.tolist()))
        scored.sort(key=lambda x: x[1], reverse=True)

        return scored[:top_k]

    def _merge_union_maxscore(
        self,
        step_results: List[List[Tuple[int, float]]],
        top_k: int,
    ) -> List[Tuple[int, float]]:
        """取并集 + 各步骤最高分"""
        docid_best_score: Dict[int, float] = {}

        for step_result in step_results:
            for docid, score in step_result:
                if docid not in docid_best_score or score > docid_best_score[docid]:
                    docid_best_score[docid] = score

        scored = list(docid_best_score.items())
        scored.sort(key=lambda x: x[1], reverse=True)

        return scored[:top_k]

    def _merge_rrf(
        self,
        step_results: List[List[Tuple[int, float]]],
        top_k: int,
        k: int = 60,
    ) -> List[Tuple[int, float]]:
        """Reciprocal Rank Fusion"""
        rrf_scores: Dict[int, float] = {}

        for step_result in step_results:
            for rank, (docid, _) in enumerate(step_result):
                rrf_scores[docid] = rrf_scores.get(docid, 0.0) + 1.0 / (k + rank + 1)

        scored = list(rrf_scores.items())
        scored.sort(key=lambda x: x[1], reverse=True)

        return scored[:top_k]

    def retrieve_hybrid(
        self,
        query_embedding: np.ndarray,
        step_embeddings: np.ndarray,
        top_k: int = 20,
        top_k_query: int = 50,
        top_k_per_step: int = 30,
        alpha: float = 0.7,
    ) -> List[Tuple[int, float]]:
        """混合检索：原始查询 + 子步骤取长补短

        核心思路：
        - 原始查询检索覆盖"整体语义"匹配的文档
        - 子步骤检索覆盖"单意图"精准匹配的文档（可能被原始查询遗漏）
        - 两者取并集，用融合分数重排

        Args:
            query_embedding: 原始查询嵌入
            step_embeddings: 子步骤嵌入矩阵
            top_k: 最终返回数量
            top_k_query: 原始查询的召回范围
            top_k_per_step: 每个子步骤的召回范围
            alpha: 原始查询分数权重 (0=纯子步骤, 1=纯原始查询)

        Returns:
            (docid, score) 列表
        """
        # 1. 原始查询检索
        query_scores = np.dot(self.doc_embeddings, query_embedding)
        query_top_indices = np.argsort(query_scores)[-top_k_query:][::-1]

        # 2. 子步骤检索（每个步骤独立召回）
        step_top_docids = set()
        step_best_scores: Dict[int, float] = {}
        if len(step_embeddings) > 0:
            all_step_scores = np.dot(step_embeddings, self.doc_embeddings.T)
            for s in range(len(step_embeddings)):
                s_scores = all_step_scores[s]
                s_top_indices = np.argsort(s_scores)[-top_k_per_step:][::-1]
                for idx in s_top_indices:
                    if s_scores[idx] > 0:
                        docid = self.docids[idx]
                        step_top_docids.add(docid)
                        score = float(s_scores[idx])
                        if docid not in step_best_scores or score > step_best_scores[docid]:
                            step_best_scores[docid] = score

        # 3. 合并候选集（并集）
        candidate_docids = set()
        for idx in query_top_indices:
            if query_scores[idx] > 0:
                candidate_docids.add(self.docids[idx])
        candidate_docids.update(step_top_docids)

        # 4. 融合打分：alpha * query_score + (1-alpha) * max_step_score
        #    对于只有 query 命中、step 未命中的文档，step 分数视为 0（反之亦然）
        query_score_map = {self.docids[idx]: float(query_scores[idx]) for idx in query_top_indices if query_scores[idx] > 0}

        fused_scores = {}
        for docid in candidate_docids:
            q_score = query_score_map.get(docid, 0.0)
            s_score = step_best_scores.get(docid, 0.0)
            fused_scores[docid] = alpha * q_score + (1 - alpha) * s_score

        # 5. 排序取 top-k
        scored = sorted(fused_scores.items(), key=lambda x: x[1], reverse=True)
        return scored[:top_k]

    def batch_decompose_search(
        self,
        decomposed_queries: List[Dict],
        query_embeddings: np.ndarray,
        top_k: int = 20,
        top_k_query: int = 50,
        top_k_per_step: int = 30,
        merge_strategy: str = "hybrid",
        alpha: float = 0.7,
    ) -> List[List[Tuple[int, float]]]:
        """批量分解检索

        Args:
            decomposed_queries: 分解后的查询列表，每个元素包含 query_id 和 steps
            query_embeddings: 原始查询的嵌入矩阵
            top_k: 每个查询最终返回数量
            top_k_query: 原始查询的召回范围（hybrid 策略）
            top_k_per_step: 每个子步骤的召回范围
            merge_strategy: 合并策略
                - 'hybrid': 原始查询 + 子步骤取长补短（推荐）
                - 'boost': 原始查询检索 + 子步骤信号增强
                - 'union_rerank': 取并集 + 原始查询重排
                - 'union_maxscore': 取并集 + 各步骤最高分
                - 'rrf': Reciprocal Rank Fusion
            alpha: 原始查询分数权重，仅 hybrid 策略有效 (0=纯子步骤, 1=纯原始查询)

        Returns:
            每个查询的检索结果
        """
        results = []

        for i, dq in enumerate(tqdm(decomposed_queries, desc="Decomposed searching")):
            steps = dq.get("steps", [])

            # 没有分解结果时，回退到原始查询检索
            if not steps:
                scores = np.dot(self.doc_embeddings, query_embeddings[i])
                top_indices = np.argsort(scores)[-top_k:][::-1]
                query_results = [
                    (self.docids[idx], float(scores[idx]))
                    for idx in top_indices if scores[idx] > 0
                ]
                results.append(query_results)
                continue

            # 编码子步骤
            step_texts = [preprocess_text(s) for s in steps]
            step_embs = self.encode_texts(step_texts)

            if merge_strategy == "hybrid":
                # 推荐策略：原始查询 + 子步骤取长补短
                merged = self.retrieve_hybrid(
                    query_embeddings[i], step_embs,
                    top_k=top_k, top_k_query=top_k_query,
                    top_k_per_step=top_k_per_step, alpha=alpha,
                )
            elif merge_strategy == "boost":
                merged = self.retrieve_with_boost(
                    query_embeddings[i], step_embs,
                    top_k=top_k, top_k_per_step=top_k_per_step,
                    boost_alpha=alpha,
                )
            else:
                # 原有策略
                step_results = self.retrieve_per_step(step_embs, top_k_per_step)
                merged = self.merge_and_rerank(
                    step_results, query_embeddings[i], top_k, merge_strategy
                )
            results.append(merged)

        return results




def load_decomposed_queries(path: Path) -> Dict[int, Dict]:
    """加载分解后的查询

    Args:
        path: JSONL 文件路径

    Returns:
        {query_id: {"query_text": ..., "steps": [...]}} 映射
    """
    decomposed = {}
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                item = json.loads(line)
                decomposed[int(item["query_id"])] = item
    return decomposed




def run_decomposition_retrieval(
    data_dir: str,
    output_dir: str,
    decomposed_path: str,
    model_name: str = exconfig.model_name,
    device: str = "cuda",
    batch_size: int = exconfig.batch_size,
    top_k: int = exconfig.dense_cfg.top_k,
    top_k_query: int = 50,
    top_k_per_step: int = 30,
    merge_strategy: str = "hybrid",
    alpha: float = 0.7,
    candidate_scope: str = "corpus",
) -> Dict[str, float]:
    """
    运行分解检索

    Args:
        data_dir: 数据目录
        output_dir: 输出目录
        decomposed_path: 分解结果 JSONL 路径
        model_name: 预训练模型名称
        device: 计算设备
        batch_size: 批处理大小
        top_k: 最终返回数量
        top_k_query: 原始查询的召回范围（hybrid 策略）
        top_k_per_step: 每个子步骤的召回范围
        merge_strategy: 合并策略 (hybrid | boost | union_rerank | union_maxscore | rrf)
        alpha: 融合权重，hybrid 策略下为原始查询分数权重，boost 策略下为增强系数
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
    num_decomposed = sum(1 for qid in query_ids if qid in decomposed_map and decomposed_map[qid].get("steps"))
    num_fallback = len(query_ids) - num_decomposed
    total_steps = sum(
        len(decomposed_map[qid].get("steps", []))
        for qid in query_ids if qid in decomposed_map
    )
    print(f"Decomposed: {num_decomposed}/{len(query_ids)} queries, "
          f"{total_steps} total steps (avg {total_steps / max(num_decomposed, 1):.1f})")
    print(f"Fallback to original query: {num_fallback}")

    # 构建分解查询列表（与 query_ids 顺序对齐）
    decomposed_list = []
    for qid in query_ids:
        if qid in decomposed_map:
            decomposed_list.append(decomposed_map[qid])
        else:
            decomposed_list.append({"query_id": qid, "steps": []})

    retriever = DecompositionRetriever(model_name=model_name, device=device)

    retriever.encode_documents(docids, doc_texts, batch_size=batch_size)

    # 编码原始查询
    print("\nEncoding original queries...")
    query_embeddings = retriever.encode_texts(query_texts, batch_size=batch_size)

    # 分解检索
    print("\n" + "=" * 60)
    print(f"Decomposition Retrieval (top_k={top_k}, per_step={top_k_per_step}, strategy={merge_strategy})")
    print("=" * 60)

    start_time = time.time()
    search_results = retriever.batch_decompose_search(
        decomposed_list, query_embeddings,
        top_k=top_k, top_k_query=top_k_query, top_k_per_step=top_k_per_step,
        merge_strategy=merge_strategy, alpha=alpha,
    )
    retrieval_time = time.time() - start_time
    print(f"Retrieval completed in {retrieval_time:.2f} seconds")

    rankings = results_to_rankings(query_ids, search_results)

    model_short = model_name.split("/")[-1]
    method_name = f"Dense+Decompose({merge_strategy};per_step={top_k_per_step})"
    if candidate_scope != "corpus":
        method_name += f" (scope={candidate_scope})"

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
        "--top_k_query",
        type=int,
        default=50,
        help="原始查询的召回范围（默认 50）",
    )
    parser.add_argument(
        "--top_k_per_step",
        type=int,
        default=30,
        help="每个子步骤检索的文档数量（默认 30）",
    )
    parser.add_argument(
        "--merge_strategy",
        type=str,
        default="hybrid",
        choices=["hybrid", "boost", "union_rerank", "union_maxscore", "rrf"],
        help="合并策略: hybrid(取长补短), boost(增强), union_rerank(并集+重排), union_maxscore(并集+最高分), rrf(倒数排名融合)",
    )
    parser.add_argument(
        "--alpha",
        type=float,
        default=0.7,
        help="hybrid策略: 原始查询分数权重 (0=纯子步骤, 1=纯原始查询, 默认 0.7); boost策略: 增强系数",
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
            f"Top-k query: {args.top_k_query}",
            f"Top-k per step: {args.top_k_per_step}",
            f"Merge strategy: {args.merge_strategy}",
            f"Alpha: {args.alpha}",
            f"Candidate scope: {args.candidate_scope}",
        ],
    )

    metrics = run_decomposition_retrieval(
        data_dir=args.data_dir,
        output_dir=args.output_dir,
        decomposed_path=args.decomposed_path,
        model_name=args.model_name,
        device=args.device,
        batch_size=args.batch_size,
        top_k=args.top_k,
        top_k_query=args.top_k_query,
        top_k_per_step=args.top_k_per_step,
        merge_strategy=args.merge_strategy,
        alpha=args.alpha,
        candidate_scope=args.candidate_scope,
    )

    print("\nDecomposition Retrieval completed!")


if __name__ == "__main__":
    main()
