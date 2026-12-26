"""
增强稠密检索 + 查询分解 (Dense + Query-shot + Decomposition)

核心思路：
- 文档侧：用 query-shot 增强文档嵌入（与 dense_doc2query.py 一致）
- 查询侧：将查询分解为子步骤，每个子步骤独立检索
- 合并：从各子步骤的结果中轮流取 top 直至填满 top_k

与 dense_doc2query.py 的区别：
- dense_doc2query.py: 原始查询 → 检索增强后的语料
- 本脚本: 子步骤分别 → 检索增强后的语料 → 轮流合并

依赖：
- 先运行 decompose_test_query.py 生成 data/test_decomposed.jsonl
"""

from __future__ import annotations

import warnings

warnings.filterwarnings("ignore", category=FutureWarning, module="deepspeed")
warnings.filterwarnings("ignore", category=UserWarning, module="accelerate")

import json
import time
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Tuple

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
from baseline.dense_plus.query_shot import (
    compute_queryshot_mean_embeddings,
    compute_queryshot_svd_embeddings,
    compute_queryshot_weighted_embeddings,
    fuse_doc_query_embeddings,
    augmented_doc_to_text,
)
from baseline.dense_plus.dense_doc2query import AugmentedDenseRetriever




def load_decomposed_queries(path: Path) -> Dict[int, Dict]:
    """加载分解后的查询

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


# 分解检索：轮流取 top


def batch_decompose_search(
    doc_embeddings: np.ndarray,
    docids: List[int],
    decomposed_list: List[Dict],
    query_embeddings: np.ndarray,
    model,
    top_k: int = 20,
    batch_size: int = 256,
    query_blend: float = 0.0,
) -> List[List[Tuple[int, float]]]:
    """批量分解检索：每个子步骤独立检索，轮流取 top 直至填满 top_k

    Args:
        doc_embeddings: 文档嵌入矩阵 (num_docs, emb_dim)，已归一化
        docids: 文档 ID 列表
        decomposed_list: 分解后的查询列表（与 query_ids 顺序对齐）
        query_embeddings: 原始查询的嵌入矩阵（用于无分解时回退）
        model: SentenceTransformer 模型
        top_k: 每个查询最终返回数量
        batch_size: 编码批大小
        query_blend: 子步骤嵌入与原始查询嵌入的混合比例 (0=纯子步骤, 1=纯原始查询)

    Returns:
        每个查询的 (docid, score) 列表
    """
    # 收集所有子步骤文本，批量编码
    all_step_texts = []
    step_mapping = []  # (query_idx, global_step_idx)
    fallback_indices = set()  # 没有分解结果的查询索引
    global_step_idx = 0

    for i, dq in enumerate(decomposed_list):
        steps = dq.get("steps", [])
        if not steps:
            fallback_indices.add(i)
        else:
            for step in steps:
                all_step_texts.append(preprocess_text(step))
                step_mapping.append((i, global_step_idx))
                global_step_idx += 1

    # 批量编码所有子步骤
    step_embeddings = None
    if all_step_texts:
        print(f"Encoding {len(all_step_texts)} sub-steps...")
        step_embeddings = model.encode(
            all_step_texts, batch_size=batch_size,
            show_progress_bar=True, normalize_embeddings=True,
        )

        # 混合：step_emb = (1-blend) * step_emb + blend * query_emb
        if query_blend > 0:
            print(f"Blending sub-steps with original queries (blend={query_blend})")
            for q_idx, s_idx in step_mapping:
                blended = (1 - query_blend) * step_embeddings[s_idx] + query_blend * query_embeddings[q_idx]
                norm = np.linalg.norm(blended)
                if norm > 0:
                    blended = blended / norm
                step_embeddings[s_idx] = blended

    # 计算所有子步骤对所有文档的相似度
    step_doc_scores = None
    if step_embeddings is not None:
        step_doc_scores = np.dot(step_embeddings, doc_embeddings.T)  # (num_steps, num_docs)

    # 计算原始查询对所有文档的相似度（用于回退）
    query_doc_scores = np.dot(query_embeddings, doc_embeddings.T)  # (num_queries, num_docs)

    # 为每个查询构建结果
    results = []
    docid_to_idx = {docid: idx for idx, docid in enumerate(docids)}

    for i in range(len(decomposed_list)):
        if i in fallback_indices:
            # 无分解结果，回退到原始查询检索
            scores = query_doc_scores[i]
            top_indices = np.argsort(scores)[-top_k:][::-1]
            query_results = [
                (docids[idx], float(scores[idx]))
                for idx in top_indices if scores[idx] > 0
            ]
            results.append(query_results)
            continue

        # 找到属于当前查询的所有子步骤
        sub_step_indices = [ss_idx for q_idx, ss_idx in step_mapping if q_idx == i]
        num_steps = len(sub_step_indices)

        # 每个子步骤取 top-⌈top_k/num_steps⌉，轮流填充
        per_step_k = max(1, (top_k + num_steps - 1) // num_steps)  # 向上取整

        # 收集每个子步骤的 top 结果
        step_tops = []
        for ss_idx in sub_step_indices:
            scores = step_doc_scores[ss_idx]
            top_indices = np.argsort(scores)[-per_step_k:][::-1]
            step_top = [
                (docids[idx], float(scores[idx]))
                for idx in top_indices if scores[idx] > 0
            ]
            step_tops.append(step_top)

        # 轮流取 top：round-robin 填充
        merged = []
        seen = set()
        for rank in range(per_step_k):
            for step_top in step_tops:
                if rank < len(step_top):
                    docid, score = step_top[rank]
                    if docid not in seen:
                        seen.add(docid)
                        merged.append((docid, score))
                    if len(merged) >= top_k:
                        break
            if len(merged) >= top_k:
                break

        # 如果 round-robin 没填满，用原始查询补充
        if len(merged) < top_k:
            q_scores = query_doc_scores[i]
            q_top_indices = np.argsort(q_scores)[-top_k:][::-1]
            for idx in q_top_indices:
                docid = docids[idx]
                if docid not in seen and q_scores[idx] > 0:
                    seen.add(docid)
                    merged.append((docid, float(q_scores[idx])))
                if len(merged) >= top_k:
                    break

        results.append(merged[:top_k])

    return results




def run_decompose_augmented_retrieval(
    data_dir: str,
    output_dir: str,
    decomposed_path: str,
    model_name: str = exconfig.model_name,
    device: str = "cuda",
    batch_size: int = exconfig.batch_size,
    top_k: int = exconfig.dense_cfg.top_k,
    use_queryshot: bool = True,
    queryshot_mode: str = "mean",
    queryshot_source: str = "Train",
    max_shot_per_doc: int = 3,
    doc_alpha: float = 0.5,
    weighted_temperature: float = 10.0,
    candidate_scope: str = "corpus",
    query_blend: float = 0.0,
) -> Dict[str, float]:
    """运行 query-shot 增强 + 查询分解检索

    流程：
    1. 用 query-shot 增强文档嵌入（同 dense_doc2query.py）
    2. 将查询分解为子步骤
    3. 每个子步骤独立从增强后的语料中检索
    4. 轮流取 top 直至填满 top_k
    """
    Path(output_dir).mkdir(parents=True, exist_ok=True)

    docids, doc_texts, query_ids, query_texts, qrels, corpus = load_and_prepare_data(data_dir)

    # 候选池过滤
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

    # 统计
    num_decomposed = sum(1 for qid in query_ids if qid in decomposed_map and decomposed_map[qid].get("steps"))
    total_steps = sum(
        len(decomposed_map[qid].get("steps", []))
        for qid in query_ids if qid in decomposed_map
    )
    print(f"Decomposed: {num_decomposed}/{len(query_ids)} queries, "
          f"{total_steps} total steps (avg {total_steps / max(num_decomposed, 1):.1f})")

    # 构建分解查询列表（与 query_ids 顺序对齐）
    decomposed_list = []
    for qid in query_ids:
        if qid in decomposed_map:
            decomposed_list.append(decomposed_map[qid])
        else:
            decomposed_list.append({"query_id": qid, "steps": []})

    retriever = AugmentedDenseRetriever(model_name=model_name, device=device)

    # 构建 query-shot 增强的文档嵌入
    # （复用 dense_doc2query.py 的逻辑）
    enhanced_doc_texts = doc_texts.copy()

    if use_queryshot:
        print("\n" + "=" * 60)
        print(f"Phase 1: Loading Query-shot Examples (mode={queryshot_mode}, source={queryshot_source})")
        print("=" * 60)

        if queryshot_source == "Train":
            queryshot_path = exconfig.data_dir / "toolbench" / "query_shot_from_sampled.jsonl"
        elif queryshot_source == "Clean":
            queryshot_path = exconfig.data_dir / "toolbench" / "query_shot_from_sampled_cleaned.jsonl"
        else:
            queryshot_path = exconfig.data_dir / "toolbench" / "query_shot_from_synth.jsonl"

        print(f"Loading query-shot examples from {queryshot_path}")
        queryshot_examples = {}
        with open(queryshot_path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    item = json.loads(line)
                    queryshot_examples[int(item["docid"])] = item["queries"]
        queryshot_examples = {
            docid: exs[:max_shot_per_doc] for docid, exs in queryshot_examples.items() if exs[:max_shot_per_doc]
        }

    if use_queryshot and queryshot_mode in ["mean", "svd", "weighted"]:
        print(f"\nComputing {queryshot_mode} embeddings...")

        need_desc_embeddings = (queryshot_mode == "weighted") or (doc_alpha > 0)
        desc_emb_dict = {}
        if need_desc_embeddings:
            print("Encoding description embeddings...")
            desc_texts = [corpus[docid].to_text() for docid in docids]
            desc_embs = retriever.model.encode(
                desc_texts, batch_size=batch_size, show_progress_bar=True, normalize_embeddings=True
            )
            desc_emb_dict = {docid: desc_embs[i] for i, docid in enumerate(docids)}

        if queryshot_mode == "mean":
            queryshot_emb_dict = compute_queryshot_mean_embeddings(queryshot_examples, retriever.model, batch_size=batch_size)
        elif queryshot_mode == "weighted":
            queryshot_emb_dict = compute_queryshot_weighted_embeddings(
                queryshot_examples, retriever.model, desc_emb_dict, temperature=weighted_temperature, batch_size=batch_size
            )
        else:
            queryshot_emb_dict = compute_queryshot_svd_embeddings(queryshot_examples, retriever.model, batch_size=batch_size)

        if doc_alpha > 0:
            print(f"Fusing: alpha={doc_alpha}")
            queryshot_emb_dict = fuse_doc_query_embeddings(queryshot_emb_dict, desc_emb_dict, alpha=doc_alpha)

        emb_dim = retriever.model.get_embedding_dimension()
        doc_embeddings = np.zeros((len(docids), emb_dim), dtype=np.float32)

        docs_without = []
        docs_without_idx = []
        for i, docid in enumerate(docids):
            if docid in queryshot_emb_dict:
                doc_embeddings[i] = queryshot_emb_dict[docid]
            else:
                docs_without.append(corpus[docid].to_text())
                docs_without_idx.append(i)

        if docs_without:
            print(f"Encoding {len(docs_without)} documents without query-shot...")
            other_embs = retriever.model.encode(
                docs_without, batch_size=batch_size, show_progress_bar=True, normalize_embeddings=True
            )
            for idx, emb in zip(docs_without_idx, other_embs):
                doc_embeddings[idx] = emb

        norms = np.linalg.norm(doc_embeddings, axis=1, keepdims=True)
        doc_embeddings = doc_embeddings / norms
        print(f"Document embeddings shape: {doc_embeddings.shape}")

    elif use_queryshot and queryshot_mode == "text":
        enhanced_doc_texts = []
        for docid in docids:
            doc = corpus[docid]
            examples = queryshot_examples.get(docid, [])
            if doc_alpha > 0:
                text = preprocess_text(augmented_doc_to_text(doc, examples, max_shot_per_doc))
            else:
                shot_texts = [ex.get("query", "") for ex in examples[:max_shot_per_doc] if ex.get("query")]
                text = preprocess_text(" ".join(shot_texts)) if shot_texts else preprocess_text(doc.to_text())
            enhanced_doc_texts.append(text)

        doc_embeddings = retriever.model.encode(
            enhanced_doc_texts, batch_size=batch_size, show_progress_bar=True, normalize_embeddings=True
        )
    else:
        doc_embeddings = retriever.model.encode(
            enhanced_doc_texts, batch_size=batch_size, show_progress_bar=True, normalize_embeddings=True
        )

    retriever.docids = docids
    retriever.doc_embeddings = doc_embeddings

    # 编码原始查询（用于回退）
    print("\n" + "=" * 60)
    print("Phase 2: Encoding Queries")
    print("=" * 60)
    query_embeddings = retriever.encode_queries(query_texts, batch_size=batch_size)

    # 分解检索
    print("\n" + "=" * 60)
    print(f"Phase 3: Decomposed Retrieval (top_k={top_k})")
    print("=" * 60)

    start_time = time.time()
    search_results = batch_decompose_search(
        doc_embeddings=doc_embeddings,
        docids=docids,
        decomposed_list=decomposed_list,
        query_embeddings=query_embeddings,
        model=retriever.model,
        top_k=top_k,
        batch_size=batch_size,
        query_blend=query_blend,
    )
    retrieval_time = time.time() - start_time
    print(f"Retrieval completed in {retrieval_time:.2f} seconds")

    rankings = results_to_rankings(query_ids, search_results)

    method_name = f"Dense+query-shot({queryshot_mode})[{queryshot_source}]+Decompose"
    if doc_alpha > 0:
        method_name += f"+Doc({doc_alpha})"
    if candidate_scope != "corpus":
        method_name += f" (scope={candidate_scope})"

    metrics = compute_all_metrics(rankings, qrels)
    print_metrics(metrics, method_name=method_name)

    save_baseline_results(metrics, rankings, output_dir, method_name=method_name, top_k=top_k)

    return metrics




def main():
    parser = create_base_parser(description="Dense + Query-shot + Query Decomposition")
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
        "--queryshot_mode", default="mean", type=str,
        choices=["text", "mean", "svd", "weighted"],
    )
    parser.add_argument(
        "--queryshot_source", type=str, default="Synth",
        choices=["Synth", "Train", "Clean"],
    )
    parser.add_argument("--max_shot_per_doc", default=3, type=int)
    parser.add_argument("--doc_alpha", default=0.5, type=float)
    parser.add_argument("--weighted_temperature", default=10.0, type=float)
    parser.add_argument(
        "--candidate_scope", type=str, default="corpus",
        choices=["corpus", "testset"],
    )
    parser.add_argument(
        "--query_blend", type=float, default=0.7,
        help="子步骤嵌入与原始查询嵌入的混合比例 (0=纯子步骤, 1=纯原始查询, 默认 0.0)",
    )

    args = parser.parse_args()

    print_banner(
        "Dense+Query-shot+Decompose",
        args,
        extra_lines=[
            f"Model: {args.model_name}",
            f"Query-shot: mode={args.queryshot_mode}, source={args.queryshot_source}",
            f"Doc alpha: {args.doc_alpha}",
            f"Decomposed path: {args.decomposed_path}",
            f"Query blend: {args.query_blend}",
            f"Candidate scope: {args.candidate_scope}",
        ],
    )

    metrics = run_decompose_augmented_retrieval(
        data_dir=args.data_dir,
        output_dir=args.output_dir,
        decomposed_path=args.decomposed_path,
        model_name=args.model_name,
        device=args.device,
        batch_size=args.batch_size,
        top_k=args.top_k,
        queryshot_mode=args.queryshot_mode,
        queryshot_source=args.queryshot_source,
        max_shot_per_doc=args.max_shot_per_doc,
        doc_alpha=args.doc_alpha,
        weighted_temperature=args.weighted_temperature,
        candidate_scope=args.candidate_scope,
        query_blend=args.query_blend,
    )

    print("\nDense+Query-shot+Decompose completed!")


if __name__ == "__main__":
    main()
