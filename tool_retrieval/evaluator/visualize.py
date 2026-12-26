"""
检索结果可视化 — 展示 top-k 中的命中情况与图关系

用法:
    # 传入已构建索引的检索器和对应的数据集。
    from tool_retrieval.evaluator.visualize import visualize_retrieval
    visualize_retrieval(retriever, dataset, top_k=20)
"""

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.colors import ListedColormap, Normalize

from tool_retrieval.retriever.base import BaseRetriever
from tool_retrieval.dataset import BaseDataset


def _get_adj(retriever):
    """从检索器获取图邻接表（兼容有/无图结构的检索器）"""
    graph = getattr(retriever, "_graph", None)
    if graph is None:
        return {}
    return {node: list(neigh) for node, neigh in graph.neighbors.items()}


def visualize_retrieval(
    retriever: BaseRetriever,
    dataset: BaseDataset,
    top_k: int = 20,
    max_queries: int | None = None,
    save_path: str = "retrieval_vis.png",
):
    """可视化检索结果。

    Args:
        retriever: 已 build_index 的检索器
        dataset: 已加载的数据集
        top_k: 展示的 top-k 个结果
        max_queries: 最多展示多少条 query（None=全部）
        save_path: 图片保存路径
    """
    adj = _get_adj(retriever)
    test_labels = dataset.test_labels

    # 按 query_id 去重，每组只保留第一条
    seen = set()
    deduped = []
    for q in dataset.test_queries:
        if q.query_id not in seen:
            seen.add(q.query_id)
            deduped.append(q)
    queries = deduped if max_queries is None else deduped[:max_queries]

    # 检索
    results = retriever.batch_search(
        [q.query_text for q in queries], top_k=top_k, show_progress=True,
    )

    # 构建可视化矩阵
    # 0=不相关, 1=相关, 2=相关且图连接到未召回的相关工具
    n_queries = len(queries)
    matrix = np.zeros((n_queries, top_k), dtype=int)
    letters = [[None] * top_k for _ in range(n_queries)]
    missed_info = []  # (query_idx, missed_docid, connected_topk_idx)
    missed_counts = np.zeros(n_queries, dtype=int)  # 每条 query 未召回的相关工具数

    for i, (q, res) in enumerate(zip(queries, results)):
        relevant = set(test_labels.get(q.query_id, []))
        retrieved = res.docids[:top_k]
        retrieved_set = set(retrieved)

        # 标记 top-k 中的相关工具
        for j, did in enumerate(retrieved):
            if did in relevant:
                matrix[i, j] = 1

        missed_relevant = relevant - retrieved_set
        missed_counts[i] = len(missed_relevant)

        # 为 top-k 中的相关工具分配字母（图连接分组）
        relevant_in_topk = [(j, did) for j, did in enumerate(retrieved) if did in relevant]
        group_id = 0
        visited = set()

        for j, did in relevant_in_topk:
            if j in visited:
                continue
            neighbors_in_topk = [
                j2 for j2, did2 in relevant_in_topk
                if j2 != j and did2 in adj.get(did, [])
            ]
            if neighbors_in_topk:
                label = chr(65 + group_id % 26)
                letters[i][j] = label
                visited.add(j)
                for j2 in neighbors_in_topk:
                    letters[i][j2] = label
                    visited.add(j2)
                group_id += 1

            # 检查是否连接到未召回的相关工具
            for missed_did in missed_relevant:
                if missed_did in adj.get(did, []):
                    matrix[i, j] = 2
                    missed_info.append((i, missed_did, j))

    # 绘图
    # 主矩阵：top_k 列（命中情况） + 1 列（未召回数，红色）
    cell_h = 0.22
    fig_w = max(16, (top_k + 1) * 0.5)
    fig_h = max(8, min(n_queries * cell_h, 400))
    fig, (ax, ax_miss) = plt.subplots(
        1, 2, figsize=(fig_w, fig_h),
        gridspec_kw={"width_ratios": [top_k, 1], "wspace": 0.02},
    )

    # 左图：命中矩阵
    cmap_hit = ListedColormap(["#f0f0f0", "#4CAF50", "#1B5E20"])
    ax.imshow(matrix[:, :top_k], cmap=cmap_hit, aspect="auto", interpolation="nearest")

    # 字号随行数自适应
    letter_fs = max(5, min(9, 5000 / max(n_queries, 1)))
    for i in range(n_queries):
        for j in range(top_k):
            if letters[i][j]:
                ax.text(j, i, letters[i][j], ha="center", va="center",
                        fontsize=letter_fs, color="white", fontweight="bold")

    method_name = getattr(retriever, "method_name", retriever.name)
    ax.set_xlabel(f"Top-{top_k} Retrieved Tools", fontsize=11)
    ax.set_ylabel("Query Index", fontsize=11)
    ax.set_title(f"Retrieval Visualization — {method_name}", fontsize=13)
    ax.set_xticks(range(0, top_k, max(1, top_k // 10)))
    y_step = max(1, n_queries // 40)
    ax.set_yticks(range(0, n_queries, y_step))
    ax.set_yticklabels([])  # 右图共享 y 轴标签

    # 右图：未召回相关工具数（红色深浅）
    max_missed = max(int(missed_counts.max()), 1)
    cmap_miss = plt.cm.Reds
    norm = Normalize(vmin=0, vmax=max_missed)
    ax_miss.imshow(missed_counts.reshape(-1, 1), cmap=cmap_miss, aspect="auto",
                   interpolation="nearest", norm=norm)

    # 标注数字
    num_fs = max(5, min(8, 4000 / max(n_queries, 1)))
    for i in range(n_queries):
        if missed_counts[i] > 0:
            ax_miss.text(0, i, str(int(missed_counts[i])),
                         ha="center", va="center", fontsize=num_fs,
                         color="white" if missed_counts[i] > max_missed * 0.5 else "black",
                         fontweight="bold")

    ax_miss.set_xlabel("Missed", fontsize=9)
    ax_miss.set_xticks([])
    ax_miss.set_yticks([])
    ax_miss.set_title(f"max={max_missed}", fontsize=9)

    legend_elements = [
        mpatches.Patch(facecolor="#4CAF50", label="Relevant (in top-k)"),
        mpatches.Patch(facecolor="#1B5E20", label="Relevant + graph→missed"),
        mpatches.Patch(facecolor="#f0f0f0", edgecolor="#ccc", label="Not relevant"),
        mpatches.Patch(facecolor="white", label="A/B = graph-connected pair"),
        mpatches.Patch(facecolor=cmap_miss(norm(0)), edgecolor="#ccc", label="Missed=0"),
        mpatches.Patch(facecolor=cmap_miss(norm(max_missed)), label=f"Missed={max_missed} (max)"),
    ]
    ax.legend(handles=legend_elements, loc="upper right", fontsize=7)

    plt.tight_layout()
    plt.savefig(save_path, dpi=100, bbox_inches="tight")
    print(f"Saved to {save_path}")

    # 统计
    total_relevant = sum(len(test_labels.get(q.query_id, [])) for q in queries)
    total_hit = int(np.sum(matrix >= 1))
    total_deep = int(np.sum(matrix == 2))

    print(f"\n=== Statistics ({n_queries} queries, top-{top_k}) ===")
    print(f"Total relevant tools:    {total_relevant}")
    print(f"Hit in top-{top_k}:       {total_hit}")
    print(f"Deep green (graph→miss): {total_deep}")
    print(f"Missed but graph-linked: {len(missed_info)}")

    plt.close(fig)
    return matrix, missed_info


if __name__ == "__main__":
    from tool_retrieval.config import EModel
    from tool_retrieval.dataset import get_dataset
    from tool_retrieval.retriever.beam_search import GraphBeamSearchRetriever

    dataset = get_dataset("toolbench.G1")
    retriever = GraphBeamSearchRetriever(
        model_name=EModel.BGE_BASE.value,
        qsrc="synth", max_shot=3,
        seed_k=5, beam_width=10, max_hops=3, recall_k=50,
    )
    retriever.build_index(dataset)
    visualize_retrieval(retriever, dataset, top_k=20)
