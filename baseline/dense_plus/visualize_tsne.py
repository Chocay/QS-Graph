"""
t-SNE 可视化: 针对单个 query，画出增强后 vs 原始的检索召回结果

颜色: 增强后向量（圆形）
  - Query:          绿色
  - Top-k Positive: 绿色
  - Top-k Negative: 橙色
  - Missed Positive: 红色

形状: 原始向量（小三角形，同色）
  - Positive (original):  绿色三角
  - Negative (original):  橙色三角
  - Missed Positive (original): 红色三角

背景: Corpus 其余文档（灰色小点）
"""

from __future__ import annotations

import warnings
from pathlib import Path
from typing import Dict, List

import matplotlib.pyplot as plt
import numpy as np
from sklearn.manifold import TSNE

from tool_retrieval.config import exconfig
from tool_retrieval.utils.utils import load_and_prepare_data, preprocess_text
from baseline.dense_plus.dense_doc2query import (
    AugmentedDenseRetriever,
    build_queryshot_embeddings,
    load_queryshot_examples,
)

warnings.filterwarnings("ignore", category=FutureWarning, module="deepspeed")
warnings.filterwarnings("ignore", category=UserWarning, module="accelerate")


def run_tsne_per_query(
    data_dir: str | None = None,
    model_name: str = exconfig.model_name,
    device: str = "cuda",
    batch_size: int = 64,
    query_idx: int = 0,
    top_k: int = 20,
    perplexity: float = 15.0,
    output_path: str | None = None,
    queryshot_source: str = "Synth",
    queryshot_mode: str = "mean",
    doc_alpha: float = 0.5,
    weighted_temperature: float = 10.0,
    max_shot_per_doc: int = 3,
) -> None:
    if data_dir is None:
        data_dir = str(exconfig.toolbench_dir)

    # 加载模型
    retriever = AugmentedDenseRetriever(model_name=model_name, device=device)
    model = retriever.model

    # 加载数据
    print("Loading data...")
    docids, doc_texts, query_ids, query_texts, qrels, corpus = load_and_prepare_data(data_dir)

    # query-shot
    queryshot_examples = load_queryshot_examples(queryshot_source, max_shot_per_doc)
    print(f"Loaded query-shot for {len(queryshot_examples)} docs")

    # 选择 query
    if query_idx >= len(query_ids):
        query_idx = 0
    target_qid = query_ids[query_idx]
    target_query = query_texts[query_idx]
    positive_docids = set(qrels.get(target_qid, []))
    print(f"\n{'='*60}")
    print(f"Query #{query_idx} (id={target_qid})")
    print(f"{target_query}")
    print(f"Relevant docs: {len(positive_docids)}")
    print(f"{'='*60}")

    # 构建增强嵌入（全部文档）
    print(f"\nComputing query-shot enhanced embeddings (mode={queryshot_mode}, alpha={doc_alpha})...")
    enhanced_embs = build_queryshot_embeddings(
        docids, corpus, model,
        queryshot_examples, queryshot_mode, doc_alpha,
        weighted_temperature, batch_size,
    )
    docid_to_idx = {d: i for i, d in enumerate(docids)}
    print(f"Document embeddings shape: {enhanced_embs.shape}")

    # 编码原始文档嵌入
    print("Computing original document embeddings...")
    original_texts = [preprocess_text(corpus[d].to_text()) for d in docids if d in corpus]
    original_embs = model.encode(
        original_texts, batch_size=batch_size, show_progress_bar=True, normalize_embeddings=True,
    )
    original_emb_dict = {}
    j = 0
    for d in docids:
        if d in corpus:
            original_emb_dict[d] = original_embs[j]
            j += 1

    # 编码 query
    print("Encoding query...")
    query_emb = model.encode(
        [preprocess_text(target_query)], normalize_embeddings=True,
    )[0]

    # 检索 top-k
    scores = enhanced_embs @ query_emb
    top_indices = np.argsort(scores)[-top_k:][::-1]
    top_docids = [docids[i] for i in top_indices]

    top_pos = [d for d in top_docids if d in positive_docids]
    top_neg = [d for d in top_docids if d not in positive_docids]
    missed_pos = [d for d in positive_docids if d not in top_docids]
    rest_docids = [d for d in docids if d not in top_docids and d not in missed_pos]

    print(f"\nTop-{top_k}: {len(top_pos)} positive, {len(top_neg)} negative")
    print(f"Missed positives: {len(missed_pos)}")

    # 构建绘图嵌入
    all_embs_list = []
    all_labels = []  # (category, enhanced_or_original)

    # Corpus 背景
    if len(rest_docids) > 200:
        rng = np.random.RandomState(42)
        rest_indices = rng.choice(len(rest_docids), 200, replace=False)
        rest_docids = [rest_docids[i] for i in rest_indices]
    for d in rest_docids:
        all_embs_list.append(enhanced_embs[docid_to_idx[d]])
        all_labels.append(("Corpus", "enhanced"))

    # Top-k Negative: enhanced + original
    for d in top_neg:
        all_embs_list.append(enhanced_embs[docid_to_idx[d]])
        all_labels.append(("Top-k Negative", "enhanced"))
        if d in original_emb_dict:
            all_embs_list.append(original_emb_dict[d])
            all_labels.append(("Top-k Negative", "original"))

    # Missed Positive: enhanced + original
    for d in missed_pos:
        all_embs_list.append(enhanced_embs[docid_to_idx[d]])
        all_labels.append(("Missed Positive", "enhanced"))
        if d in original_emb_dict:
            all_embs_list.append(original_emb_dict[d])
            all_labels.append(("Missed Positive", "original"))

    # Top-k Positive: enhanced + original
    for d in top_pos:
        all_embs_list.append(enhanced_embs[docid_to_idx[d]])
        all_labels.append(("Top-k Positive", "enhanced"))
        if d in original_emb_dict:
            all_embs_list.append(original_emb_dict[d])
            all_labels.append(("Top-k Positive", "original"))

    # Query
    all_embs_list.append(query_emb)
    all_labels.append(("Query", "enhanced"))

    all_embs = np.vstack(all_embs_list)

    # t-SNE
    actual_perplexity = min(perplexity, all_embs.shape[0] - 1)
    print(f"\nRunning t-SNE on {all_embs.shape[0]} items (perplexity={actual_perplexity})...")
    tsne = TSNE(
        n_components=2, perplexity=actual_perplexity,
        random_state=42, init="pca", learning_rate="auto", max_iter=1000,
    )
    emb_2d = tsne.fit_transform(all_embs)

    # 按 (category, type) 分组坐标
    groups: Dict[tuple, List[np.ndarray]] = {}
    for i, (cat, etype) in enumerate(all_labels):
        key = (cat, etype)
        groups.setdefault(key, []).append(emb_2d[i])

    # 绘图
    fig, ax = plt.subplots(figsize=(12, 10))

    # 颜色方案: 增强后=圆形, 原始=三角形, 同色
    COLORS = {
        "Corpus":          "#D5D8DC",
        "Top-k Negative":  "#E67E22",  # 橙色
        "Top-k Positive":  "#27AE60",  # 绿色
        "Missed Positive": "#E74C3C",  # 红色
        "Query":           "#27AE60",  # 绿色
    }

    # 绘制顺序: 从大到小
    draw_order = [
        # (category, type, marker, size, alpha, zorder, edgecolors, linewidths)
        ("Corpus",          "enhanced", ".",  15, 0.3, 1, "#BDC3C7", 0),
        ("Top-k Negative",  "original", "^",  50, 0.7, 2, "white",    0.5),
        ("Top-k Negative",  "enhanced", "o",  80, 0.8, 3, "white",    0.5),
        ("Missed Positive", "original", "^",  50, 0.7, 2, "white",    0.5),
        ("Missed Positive", "enhanced", "o",  90, 0.9, 4, "white",    0.8),
        ("Top-k Positive",  "original", "^",  50, 0.7, 2, "white",    0.5),
        ("Top-k Positive",  "enhanced", "o",  80, 0.9, 4, "white",    0.5),
        ("Query",           "enhanced", "o", 250, 1.0, 5, "#1E8449",  1),
    ]

    for cat, etype, marker, size, alpha, zorder, ec, lw in draw_order:
        key = (cat, etype)
        if key not in groups:
            continue
        pts = np.array(groups[key])
        label_suffix = "(enhanced)" if etype == "enhanced" else "(original)"
        display_label = f"{cat} {label_suffix} ({len(pts)})"
        ax.scatter(
            pts[:, 0], pts[:, 1],
            c=COLORS[cat], marker=marker, s=size,
            alpha=alpha, zorder=zorder,
            label=display_label,
            edgecolors=ec, linewidths=lw,
        )

    # 标注 top-k rank
    tp_counter = 0
    tn_counter = 0
    for i, d in enumerate(top_docids):
        if d in positive_docids:
            xy = groups[("Top-k Positive", "enhanced")][tp_counter]
            color, tp_counter = "#1B7A3D", tp_counter + 1
        else:
            xy = groups[("Top-k Negative", "enhanced")][tn_counter]
            color, tn_counter = "#CA6F1E", tn_counter + 1
        ax.annotate(f"#{i+1}", xy, fontsize=7, fontweight="bold", color=color,
                    xytext=(5, 5), textcoords="offset points")

    recall_at_k = len(top_pos) / max(len(positive_docids), 1) * 100
    ax.set_title(
        f"t-SNE — Enhanced vs Original Embeddings (Top-{top_k} Retrieval)\n"
        f"Query #{query_idx} (id={target_qid})  |  Recall@{top_k}={recall_at_k:.0f}%\n"
        f"{target_query[:90]}{'...' if len(target_query)>90 else ''}",
        fontsize=10, fontweight="bold",
    )
    ax.set_xlabel("t-SNE Dimension 1", fontsize=11)
    ax.set_ylabel("t-SNE Dimension 2", fontsize=11)
    ax.legend(fontsize=9, loc="best", framealpha=0.9)
    ax.grid(True, alpha=0.3)
    plt.tight_layout()

    if output_path is None:
        output_path = str(exconfig.result_dir / "tsne_per_query.png")
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(output_path, dpi=200, bbox_inches="tight")
    print(f"\nFigure saved to {output_path}")
    plt.close()


def main():
    import argparse
    parser = argparse.ArgumentParser(description="t-SNE per-query retrieval visualization")
    parser.add_argument("--data_dir", type=str, default=str(exconfig.toolbench_dir))
    parser.add_argument("--model_name", type=str, default=exconfig.model_name)
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--query_idx", type=int, default=0)
    parser.add_argument("--top_k", type=int, default=20)
    parser.add_argument("--perplexity", type=float, default=15.0)
    parser.add_argument("--output_path", type=str, default=None)
    parser.add_argument("--queryshot_source", type=str, default="Synth",
                        choices=["Synth", "Train", "Clean"])
    parser.add_argument("--queryshot_mode", type=str, default="mean",
                        choices=["mean", "svd", "weighted"])
    parser.add_argument("--doc_alpha", type=float, default=0.5)
    parser.add_argument("--weighted_temperature", type=float, default=10.0)
    parser.add_argument("--max_shot_per_doc", type=int, default=3,
                        help="Max query-shot examples per document (default: 3)")
    args = parser.parse_args()

    run_tsne_per_query(
        data_dir=args.data_dir,
        model_name=args.model_name,
        device=args.device,
        batch_size=args.batch_size,
        query_idx=args.query_idx,
        top_k=args.top_k,
        perplexity=args.perplexity,
        output_path=args.output_path,
        queryshot_source=args.queryshot_source,
        queryshot_mode=args.queryshot_mode,
        doc_alpha=args.doc_alpha,
        weighted_temperature=args.weighted_temperature,
        max_shot_per_doc=args.max_shot_per_doc,
    )


if __name__ == "__main__":
    main()
