"""
增强稠密检索基线 (Dense Retrieval with Query-shot Augmentation)

增强策略：
- Query-shot 使用示例: 从训练集加载真实查询 或 使用 LLM 生成，丰富文档语义
- 支持三种模式: text (文本拼接), mean (查询均值), svd (SVD主成分)
"""

from __future__ import annotations

from pathlib import Path

import warnings

warnings.filterwarnings("ignore", category=FutureWarning, module="deepspeed")
warnings.filterwarnings("ignore", category=UserWarning, module="accelerate")

import json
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
    print_banner,
    preprocess_text,
    cache_embeddings,
)

from tool_retrieval.evaluator.eval_metrics import compute_all_metrics, print_metrics
from baseline.dense_plus.query_shot import (
    compute_queryshot_mean_embeddings,
    compute_queryshot_svd_embeddings,
    compute_queryshot_weighted_embeddings,
    fuse_doc_query_embeddings,
    augmented_doc_to_text,
)

# 检索器


class AugmentedDenseRetriever:
    """增强稠密检索器"""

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
        self.docids = []
        self.doc_embeddings = None

    @cache_embeddings
    def encode_documents(self, docids: List[int], texts: List[str], batch_size: int = exconfig.batch_size):
        """编码文档"""
        print(f"Encoding {len(texts)} documents...")
        emb = self.model.encode(texts, batch_size=batch_size, show_progress_bar=True, normalize_embeddings=True)
        return emb

    @cache_embeddings
    def encode_queries(self, queries: List[str], batch_size: int = exconfig.batch_size) -> np.ndarray:
        """编码查询"""
        print(f"Encoding {len(queries)} queries...")
        return self.model.encode(queries, batch_size=batch_size, show_progress_bar=True, normalize_embeddings=True)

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


# 增强嵌入构建 (供其他模块复用)


@cache_embeddings(exclude={"corpus", "model"})
def build_queryshot_embeddings(
    docids: List[int],
    corpus: dict,
    model,
    queryshot_examples: dict,
    queryshot_mode: str = "mean",
    doc_alpha: float = 0.5,
    weighted_temperature: float = 10.0,
    batch_size: int = 256,
) -> np.ndarray:
    """
    构建 query-shot 增强文档嵌入矩阵 (mean/svd/weighted + Doc 融合)

    Args:
        docids: 文档 ID 列表
        corpus: docid -> Document 映射
        model: SentenceTransformer 模型
        queryshot_examples: {docid: [query_dict, ...]} query-shot 示例
        queryshot_mode: 'mean' | 'svd' | 'weighted'
        doc_alpha: 描述嵌入融合权重 (0=纯query-shot, 1=纯描述)
        weighted_temperature: weighted 模式的 softmax 温度
        batch_size: 编码批大小

    Returns:
        doc_embeddings: (len(docids), emb_dim) 归一化嵌入矩阵
    """
    # 描述嵌入 (weighted 模式或需要融合时)
    need_desc = (queryshot_mode == "weighted") or (doc_alpha > 0)
    desc_emb_dict = {}
    if need_desc:
        desc_texts = [corpus[d].to_text() for d in docids]
        desc_embs = model.encode(desc_texts, batch_size=batch_size, show_progress_bar=True, normalize_embeddings=True)
        desc_emb_dict = {d: desc_embs[i] for i, d in enumerate(docids)}

    # query-shot 嵌入
    if queryshot_mode == "mean":
        qs_emb_dict = compute_queryshot_mean_embeddings(queryshot_examples, model, batch_size=batch_size)
    elif queryshot_mode == "weighted":
        qs_emb_dict = compute_queryshot_weighted_embeddings(
            queryshot_examples, model, desc_emb_dict, temperature=weighted_temperature, batch_size=batch_size)
    else:  # svd
        qs_emb_dict = compute_queryshot_svd_embeddings(queryshot_examples, model, batch_size=batch_size)

    # 融合
    if doc_alpha > 0:
        qs_emb_dict = fuse_doc_query_embeddings(qs_emb_dict, desc_emb_dict, alpha=doc_alpha)

    # 构建矩阵
    emb_dim = model.get_embedding_dimension()
    doc_embeddings = np.zeros((len(docids), emb_dim), dtype=np.float32)
    docs_without, docs_without_idx = [], []
    for i, d in enumerate(docids):
        if d in qs_emb_dict:
            doc_embeddings[i] = qs_emb_dict[d]
        else:
            docs_without.append(corpus[d].to_text())
            docs_without_idx.append(i)
    if docs_without:
        other_embs = model.encode(docs_without, batch_size=batch_size, show_progress_bar=True, normalize_embeddings=True)
        for idx, emb in zip(docs_without_idx, other_embs):
            doc_embeddings[idx] = emb

    norms = np.linalg.norm(doc_embeddings, axis=1, keepdims=True)
    doc_embeddings = doc_embeddings / np.maximum(norms, 1e-10)
    return doc_embeddings


def load_queryshot_examples(queryshot_source: str = "Synth", max_shot_per_doc: int = 3) -> dict:
    """加载 query-shot 示例数据"""
    if queryshot_source == "Train":
        queryshot_path = exconfig.data_dir / "toolbench" / "query_shot_from_sampled.jsonl"
    elif queryshot_source == "Clean":
        queryshot_path = exconfig.data_dir / "toolbench" / "query_shot_from_sampled_cleaned.jsonl"
    else:
        queryshot_path = exconfig.data_dir / "toolbench" / "query_shot_from_synth.jsonl"

    queryshot_examples = {}
    with open(queryshot_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                item = json.loads(line)
                queryshot_examples[int(item["docid"])] = item["queries"]
    return {d: exs[:max_shot_per_doc] for d, exs in queryshot_examples.items() if exs[:max_shot_per_doc]}




def run_augmented_dense_baseline(
    data_dir: str,
    output_dir: str,
    model_name: str = exconfig.model_name,
    device: str = "cuda",
    batch_size: int = exconfig.batch_size,
    top_k: int = exconfig.dense_cfg.top_k,
    use_queryshot: bool = True,
    queryshot_mode: str = "text",  # 'text' | 'mean' | 'svd' | 'weighted'
    queryshot_source: str = "Train",  # 'Train' | 'Synth'
    max_shot_per_doc: int = 3,  # 每个文档最多保留的示例数
    llm_temperature: float = 1.0,  # LLM 生成温度
    doc_alpha: float = 0.5,
    weighted_temperature: float = 10.0,  # 加权池化的 softmax 温度
    candidate_scope: str = "corpus",  # 'corpus' | 'testset'
) -> Dict[str, float]:
    """
    运行增强稠密检索基线

    Args:
        data_dir: 数据目录
        output_dir: 输出目录
        model_name: 预训练模型名称
        device: 计算设备
        batch_size: 批处理大小
        top_k: 检索前k个结果
        use_queryshot: 是否使用 query-shot 增强
        queryshot_mode: query-shot 嵌入模式
            - 'text': 将查询作为文本拼接到文档中（默认）
            - 'mean': 对多个查询嵌入取均值
            - 'svd': 用 SVD 提取查询嵌入的主成分
            - 'weighted': 按与描述的相似度加权池化
        queryshot_source: query-shot 数据来源
            - 'Train': 从训练集加载真实查询（默认）
            - 'Synth': 使用 LLM 生成查询（冷启动）
        max_shot_per_doc: 每个文档最多保留的 query-shot 示例数（默认3）
        llm_temperature: LLM 生成温度 (0-1)，仅 queryshot_source='Synth' 时有效
        doc_alpha: 描述嵌入融合权重 (0=纯查询嵌入, 1=纯描述嵌入)
        weighted_temperature: 加权池化的 softmax 温度，越大权重差异越明显
        candidate_scope: 候选池范围，'corpus'=全量语料，'testset'=仅测试集出现的文档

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
        print(f"Candidate pool filtered to test set: {len(docids)} documents (from full corpus)")

    retriever = AugmentedDenseRetriever(model_name=model_name, device=device)

    # 构建增强后的文档文本
    enhanced_doc_texts = doc_texts.copy()

    if use_queryshot:
        print("\n" + "=" * 60)
        print(f"Phase 1: Loading Query-shot Examples (mode={queryshot_mode}, source={queryshot_source})")
        print("=" * 60)

        queryshot_examples = load_queryshot_examples(queryshot_source, max_shot_per_doc)
        print(f"Loaded query-shot for {len(queryshot_examples)} documents")

        if queryshot_mode == "text":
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
            print(f"Enhanced {sum(1 for v in queryshot_examples.values() if v)} documents with query-shot examples (text mode)")
        else:
            print(f"Will use {queryshot_mode} embeddings for documents with query-shot examples")

    if use_queryshot and queryshot_mode in ["mean", "svd", "weighted"]:
        print(f"\nComputing {queryshot_mode} embeddings for documents...")
        doc_embeddings = build_queryshot_embeddings(
            docids, corpus, retriever.model,
            queryshot_examples, queryshot_mode, doc_alpha, weighted_temperature, batch_size,
        )
        retriever.docids = docids
        retriever.doc_embeddings = doc_embeddings
        print(f"Document embeddings shape: {doc_embeddings.shape}")
    else:
        retriever.encode_documents(docids, enhanced_doc_texts, batch_size=batch_size)

    print("\n" + "=" * 60)
    print("Phase 2: Encoding Queries")
    print("=" * 60)
    query_embeddings = retriever.encode_queries(query_texts, batch_size=batch_size)

    print("\n" + "=" * 60)
    print("Phase 3: Retrieval")
    print("=" * 60)
    start_time = time.time()
    search_results = retriever.batch_search(query_embeddings, top_k=top_k)
    retrieval_time = time.time() - start_time
    print(f"Retrieval completed in {retrieval_time:.2f} seconds")

    rankings = results_to_rankings(query_ids, search_results)

    if use_queryshot:
        method_name = f"Dense+query-shot({queryshot_mode})[{queryshot_source}]"
        if doc_alpha > 0:
            if queryshot_mode == "text":
                method_name += "+Desc"
            elif queryshot_mode in ["mean", "svd", "weighted"]:
                method_name += f"+Doc({doc_alpha})"
        # if queryshot_mode == "weighted":
        #     method_name += f"(t={wght_t})"
    else:
        method_name = "Dense"

    if candidate_scope != "corpus":
        method_name += f" (scope={candidate_scope})"

    metrics = compute_all_metrics(rankings, qrels)
    print_metrics(metrics, method_name=method_name)

    save_baseline_results(metrics, rankings, output_dir, method_name=method_name, top_k=top_k)

    return metrics


def main():
    parser = create_base_parser(description="Augmented Dense Retrieval Baseline (Query-shot)")
    parser.add_argument("--output_dir", type=str, default=str(exconfig.result_dir))
    parser.add_argument("--model_name", type=str, default=exconfig.model_name)
    parser.add_argument("--batch_size", type=int, default=exconfig.batch_size)
    parser.add_argument("--no_queryshot", action="store_true", help="Disable query-shot augmentation")
    parser.add_argument(
        "--queryshot_mode",
        default="mean",
        type=str,
        choices=["text", "mean", "svd", "weighted"],
        help="Query-shot embedding mode: 'text' (concat), 'mean' (avg queries), 'svd' (PCA), 'weighted' (similarity-weighted)",
    )
    parser.add_argument(
        "--queryshot_source",
        type=str,
        default="Synth",
        choices=["Synth", "Train", "Clean"],
        help="Query-shot data source: 'Synth' (LLM generated), 'Train' (from train set), 'Clean' (train cleaned by LLM)",
    )
    parser.add_argument(
        "--max_shot_per_doc",
        default=3,
        type=int,
        help="Max number of query-shot examples per document (default: 3)",
    )
    parser.add_argument(
        "--doc_alpha",
        default=0.5,
        type=float,
        help="Description-query doc weight (0=pure query shot, 1=pure desc, default 0.5)",
    )
    parser.add_argument(
        "--candidate_scope",
        type=str,
        default="corpus",
        choices=["corpus", "testset"],
        help="候选池范围: corpus=全量语料, testset=仅测试集文档",
    )
    parser.add_argument(
        "--llm_temperature",
        default=1.0,
        type=float,
        help="LLM generation temperature (0-1), only used when --queryshot_source=synth",
    )
    parser.add_argument(
        "--weighted_temperature",
        default=10.0,
        type=float,
        help="Softmax temperature for weighted pooling (higher = sharper weights)",
    )

    args = parser.parse_args()

    queryshot_status = (
        "OFF"
        if args.no_queryshot
        else f"ON (mode={args.queryshot_mode}, source={args.queryshot_source}, max_shot={args.max_shot_per_doc})"
    )
    llm_temp_status = f"LLM temp: {args.llm_temperature}" if args.queryshot_source == "Synth" else ""
    doc_status = f"Doc alpha: {args.doc_alpha}" if args.doc_alpha > 0 else ""
    weighted_temp_status = f"Weighted temp: {args.weighted_temperature}" if args.queryshot_mode == "weighted" else ""
    print_banner(
        "Augmented Dense",
        args,
        extra_lines=[
            f"Model: {args.model_name}",
            f"Batch size: {args.batch_size}",
            f"Query-shot: {queryshot_status}",
            llm_temp_status if llm_temp_status else None,
            doc_status if doc_status else None,
            weighted_temp_status if weighted_temp_status else None,
            f"Candidate scope: {args.candidate_scope}",
        ],
    )

    metrics = run_augmented_dense_baseline(
        data_dir=args.data_dir,
        output_dir=args.output_dir,
        model_name=args.model_name,
        device=args.device,
        batch_size=args.batch_size,
        top_k=args.top_k,
        use_queryshot=not args.no_queryshot,
        queryshot_mode=args.queryshot_mode,
        queryshot_source=args.queryshot_source,
        max_shot_per_doc=args.max_shot_per_doc,
        llm_temperature=args.llm_temperature,
        doc_alpha=args.doc_alpha,
        weighted_temperature=args.weighted_temperature,
        candidate_scope=args.candidate_scope,
    )

    print("\nAugmented Dense Baseline completed!")


if __name__ == "__main__":
    main()
