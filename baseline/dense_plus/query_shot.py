"""
Query-shot: 为每个工具合成查询示例，用于增强稠密检索

包含：
- 从训练集加载真实查询 (load_queryshot_from_train)
- 多种嵌入策略: mean / svd / weighted
- 描述-查询融合 (fuse_doc_query_embeddings)
- 增强文档文本构建 (augmented_doc_to_text)

LLM 合成逻辑见 synthesize_query.py
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
from tqdm import tqdm

from tool_retrieval.dataset import Document

# Query-shot: 从训练集加载使用示例


def load_queryshot_from_train(
    data_dir: str,
    max_shot_per_doc: int = 3,
    verbose: bool = True,
) -> Dict[int, List[Dict[str, str]]]:
    """
    从训练集加载 query-shot 示例

    Args:
        data_dir: 数据目录，需包含 qrels.train.tsv 和 train.query.txt
        max_shot_per_doc: 每个文档最多保留的示例数
        verbose: 是否打印进度

    Returns:
        {docid: [examples]} 映射，每个 example 格式 {"query": "..."}
    """
    data_dir = Path(data_dir)

    # 1. 加载训练集查询
    query_path = data_dir / "train.query.txt"
    if not query_path.exists():
        if verbose:
            print(f"[Query-shot] Train query file not found: {query_path}")
        return {}

    query_map: Dict[int, str] = {}
    with open(query_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                parts = line.split("\t", 1)
                if len(parts) >= 2:
                    query_id = int(parts[0])
                    query_text = parts[1]
                    query_map[query_id] = query_text

    if verbose:
        print(f"[Query-shot] Loaded {len(query_map)} train queries")

    # 2. 加载训练集 qrels，建立 docid -> [query_id] 映射
    qrels_path = data_dir / "qrels.train.tsv"
    if not qrels_path.exists():
        if verbose:
            print(f"[Query-shot] Train qrels file not found: {qrels_path}")
        return {}

    doc_to_queries: Dict[int, List[int]] = {}
    with open(qrels_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                parts = line.split("\t")
                if len(parts) >= 4:
                    query_id = int(parts[0])
                    docid = int(parts[2])
                    relevance = int(parts[3])

                    if relevance > 0:
                        if docid not in doc_to_queries:
                            doc_to_queries[docid] = []
                        doc_to_queries[docid].append(query_id)

    if verbose:
        print(f"[Query-shot] Found {len(doc_to_queries)} docs with train queries")

    # 3. 构建 query-shot 示例
    queryshot_examples: Dict[int, List[Dict[str, str]]] = {}
    for docid, query_ids in doc_to_queries.items():
        examples = []
        for qid in query_ids[:max_shot_per_doc]:
            if qid in query_map:
                examples.append({"query": query_map[qid]})
        if examples:
            queryshot_examples[docid] = examples

    if verbose:
        total_examples = sum(len(v) for v in queryshot_examples.values())
        print(f"[Query-shot] Built {total_examples} examples for {len(queryshot_examples)} docs")

    return queryshot_examples


# Query-shot 嵌入策略


def compute_queryshot_svd_embeddings(
    queryshot_examples: Dict[int, List[Dict[str, str]]],
    model,
    n_components: int = 1,
    batch_size: int = 256,
    verbose: bool = True,
) -> Dict[int, np.ndarray]:
    """
    对每个 API 的 query-shot 查询进行 SVD/PCA，提取公共语义嵌入

    原理：
    - 一个 API 对应多个用户查询，表述方式不同但语义相似
    - SVD 的第一主成分代表这些查询的"共性方向"
    - 用这个共性方向作为 API 的嵌入，理论上对齐度更高

    Args:
        queryshot_examples: {docid: [{"query": "..."}, ...]}
        model: SentenceTransformer 模型
        n_components: SVD 保留的主成分数量 (默认1)
        batch_size: 编码批大小
        verbose: 是否打印进度

    Returns:
        {docid: embedding} 映射
    """
    from sklearn.decomposition import TruncatedSVD

    if verbose:
        print(f"[Query-shot SVD] Processing {len(queryshot_examples)} docs...")

    # 1. 收集所有查询文本用于批量编码
    all_queries = []
    doc_query_indices = {}  # {docid: (start_idx, end_idx)}

    current_idx = 0
    for docid, examples in queryshot_examples.items():
        queries = [ex["query"] for ex in examples if ex.get("query")]
        if not queries:
            continue
        doc_query_indices[docid] = (current_idx, current_idx + len(queries))
        all_queries.extend(queries)
        current_idx += len(queries)

    if not all_queries:
        if verbose:
            print("[Query-shot SVD] No queries found!")
        return {}

    # 2. 批量编码所有查询
    if verbose:
        print(f"[Query-shot SVD] Encoding {len(all_queries)} queries...")
    all_embeddings = model.encode(
        all_queries,
        batch_size=batch_size,
        show_progress_bar=verbose,
        normalize_embeddings=True,
    )

    # 3. 对每个 API 的查询嵌入进行 SVD
    if verbose:
        print(f"[Query-shot SVD] Computing SVD (n_components={n_components})...")

    doc_embeddings = {}
    svd = TruncatedSVD(n_components=n_components, random_state=42)

    for docid, (start, end) in tqdm(doc_query_indices.items(), desc="SVD", disable=not verbose):
        query_embs = all_embeddings[start:end]

        if len(query_embs) == 1:
            # 只有一个查询，直接使用
            doc_embeddings[docid] = query_embs[0]
        else:
            # 多个查询，用 SVD 提取主成分
            try:
                # SVD 提取主成分
                svd.fit(query_embs)
                # 第一主成分作为共性方向
                common_direction = svd.components_[0]

                # 修正 SVD 符号不确定性：确保主成分与均值方向一致
                mean_emb = np.mean(query_embs, axis=0)
                if np.dot(common_direction, mean_emb) < 0:
                    common_direction = -common_direction

                # 归一化
                common_direction = common_direction / np.linalg.norm(common_direction)
                doc_embeddings[docid] = common_direction
            except Exception as e:
                # SVD 失败，回退到均值
                if verbose:
                    print(f"\n[Query-shot SVD] SVD failed for doc {docid}, using mean: {e}")
                mean_emb = np.mean(query_embs, axis=0)
                doc_embeddings[docid] = mean_emb / np.linalg.norm(mean_emb)

    if verbose:
        print(f"[Query-shot SVD] Computed embeddings for {len(doc_embeddings)} docs")

    return doc_embeddings


def compute_queryshot_mean_embeddings(
    queryshot_examples: Dict[int, List[Dict[str, str]]],
    model,
    batch_size: int = 256,
    verbose: bool = True,
) -> Dict[int, np.ndarray]:
    """
    对每个 API 的 query-shot 查询取均值作为嵌入（作为 SVD 的 baseline 对比）

    Args:
        queryshot_examples: {docid: [{"query": "..."}, ...]}
        model: SentenceTransformer 模型
        batch_size: 编码批大小
        verbose: 是否打印进度

    Returns:
        {docid: embedding} 映射
    """
    if verbose:
        print(f"[Query-shot Mean] Processing {len(queryshot_examples)} docs...")

    # 收集所有查询
    all_queries = []
    doc_query_indices = {}

    current_idx = 0
    for docid, examples in queryshot_examples.items():
        queries = [ex["query"] for ex in examples if ex.get("query")]
        if not queries:
            continue
        doc_query_indices[docid] = (current_idx, current_idx + len(queries))
        all_queries.extend(queries)
        current_idx += len(queries)

    if not all_queries:
        return {}

    # 批量编码
    if verbose:
        print(f"[Query-shot Mean] Encoding {len(all_queries)} queries...")
    all_embeddings = model.encode(
        all_queries,
        batch_size=batch_size,
        show_progress_bar=verbose,
        normalize_embeddings=True,
    )

    # 计算均值
    doc_embeddings = {}
    for docid, (start, end) in doc_query_indices.items():
        query_embs = all_embeddings[start:end]
        mean_emb = np.mean(query_embs, axis=0)
        # 归一化
        mean_emb = mean_emb / np.linalg.norm(mean_emb)
        doc_embeddings[docid] = mean_emb

    if verbose:
        print(f"[Query-shot Mean] Computed embeddings for {len(doc_embeddings)} docs")

    return doc_embeddings


def compute_queryshot_weighted_embeddings(
    queryshot_examples: Dict[int, List[Dict[str, str]]],
    model,
    desc_embeddings: Dict[int, np.ndarray],
    temperature: float = 10.0,
    batch_size: int = 256,
    verbose: bool = True,
) -> Dict[int, np.ndarray]:
    """
    对每个 API 的 query-shot 查询做相似度加权池化

    与描述嵌入更相似的查询获得更高权重，过滤掉 LLM 生成的低质量/跑偏查询。

    Args:
        queryshot_examples: {docid: [{"query": "..."}, ...]}
        model: SentenceTransformer 模型
        desc_embeddings: {docid: description_embedding} 描述嵌入（用于计算权重）
        temperature: softmax 温度，越大权重差异越明显（默认10）
        batch_size: 编码批大小
        verbose: 是否打印进度

    Returns:
        {docid: embedding} 映射
    """
    if verbose:
        print(f"[Query-shot Weighted] Processing {len(queryshot_examples)} docs (temp={temperature})...")

    # 收集所有查询
    all_queries = []
    doc_query_indices = {}

    current_idx = 0
    for docid, examples in queryshot_examples.items():
        queries = [ex["query"] for ex in examples if ex.get("query")]
        if not queries:
            continue
        doc_query_indices[docid] = (current_idx, current_idx + len(queries))
        all_queries.extend(queries)
        current_idx += len(queries)

    if not all_queries:
        return {}

    # 批量编码
    if verbose:
        print(f"[Query-shot Weighted] Encoding {len(all_queries)} queries...")
    all_embeddings = model.encode(
        all_queries,
        batch_size=batch_size,
        show_progress_bar=verbose,
        normalize_embeddings=True,
    )

    # 加权池化
    doc_embeddings = {}
    for docid, (start, end) in doc_query_indices.items():
        query_embs = all_embeddings[start:end]

        if docid in desc_embeddings:
            desc_emb = desc_embeddings[docid]
            # 计算每条查询与描述的余弦相似度
            similarities = query_embs @ desc_emb  # (K,)
            # softmax 加权
            logits = similarities * temperature
            logits = logits - np.max(logits)  # 数值稳定
            weights = np.exp(logits) / np.sum(np.exp(logits))
            # 加权求和
            weighted_emb = np.sum(query_embs * weights[:, None], axis=0)
        else:
            # 没有描述嵌入，退化为均值
            weighted_emb = np.mean(query_embs, axis=0)

        # 归一化
        weighted_emb = weighted_emb / np.linalg.norm(weighted_emb)
        doc_embeddings[docid] = weighted_emb

    if verbose:
        print(f"[Query-shot Weighted] Computed embeddings for {len(doc_embeddings)} docs")

    return doc_embeddings


def fuse_doc_query_embeddings(
    query_emb_dict: Dict[int, np.ndarray],
    desc_embeddings: Dict[int, np.ndarray],
    alpha: float = 0.5,
) -> Dict[int, np.ndarray]:
    """
    将描述嵌入与查询嵌入加权融合

    final = alpha * desc_emb + (1 - alpha) * query_emb

    Args:
        query_emb_dict: {docid: query_embedding} 查询池化后的嵌入
        desc_embeddings: {docid: description_embedding} 描述嵌入
        alpha: 描述嵌入的权重（0=纯查询，1=纯描述）

    Returns:
        {docid: fused_embedding} 融合后的嵌入
    """
    fused = {}
    for docid, query_emb in query_emb_dict.items():
        if docid in desc_embeddings:
            desc_emb = desc_embeddings[docid]
            blended = alpha * desc_emb + (1 - alpha) * query_emb
            blended = blended / np.linalg.norm(blended)
            fused[docid] = blended
        else:
            fused[docid] = query_emb
    return fused


# 增强文档文本构建


def augmented_doc_to_text(
    doc: Document,
    examples: Optional[List[Dict[str, str]]] = None,
    max_shot_per_doc: int = 3,
) -> str:
    """
    将文档转换为增强后的可检索文本

    Args:
        doc: 文档对象
        examples: query-shot 示例列表
        max_shot_per_doc: 每个文档最多保留的示例数

    Returns:
        增强后的文本
    """
    parts = [
        f"Tool: {doc.tool_name}",
        f"API: {doc.api_name}",
        f"Category: {doc.category_name}",
        f"Description: {doc.api_description}",
    ]

    if doc.required_parameters:
        params = [p.get("name", "") for p in doc.required_parameters if p.get("name")]
        if params:
            parts.append(f"Required parameters: {', '.join(params)}")

    if doc.optional_parameters:
        params = [p.get("name", "") for p in doc.optional_parameters if p.get("name")]
        if params:
            parts.append(f"Optional parameters: {', '.join(params)}")

    parts.append(f"Method: {doc.method}")

    # 添加 query-shot 示例
    if examples:
        for i, ex in enumerate(examples[:max_shot_per_doc], 1):
            query = ex.get("query", "")
            if query:
                parts.append(f"Example {i} query: {query}")

    return " ".join(parts)
