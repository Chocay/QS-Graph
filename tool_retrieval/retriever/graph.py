"""
图增强检索器 — GraphExpansionRetriever + GraphAttentionRetriever
"""

from collections import defaultdict

import numpy as np
from tqdm import tqdm

from tool_retrieval.config import GraphExpandConfig, GraphAttnConfig
from tool_retrieval.retriever.base import SearchResult
from tool_retrieval.retriever.dense import BaseDataset
from tool_retrieval.retriever.doc2query import QueryShotRetriever


class _ToolGraph:
    """轻量图结构 (三元组: src, relation, dst)"""

    def __init__(self, edges: list[tuple[str, str, str]], docid_to_category):
        self.neighbors: dict[str, set[str]] = defaultdict(set)
        self.edge_relations: dict[tuple[str, str], str] = {}
        self.docid_to_category = docid_to_category

        for src, rel, dst in edges:
            self.neighbors[src].add(dst)
            self.neighbors[dst].add(src)
            self.edge_relations[(src, dst)] = rel

    def get_neighbors(self, docid):
        return self.neighbors.get(docid, set())

    def get_relation(self, src, dst):
        return self.edge_relations.get((src, dst))


def _load_graph(data: BaseDataset):
    """加载工具图谱 (三元组格式: src, relation, dst)"""
    edges = data.load_toolgraph()
    if not edges:
        return None
    d2c = {d.docid: d.category for d in data.corpus.values()}
    return _ToolGraph(edges, d2c)


def _expand(seeds, graph, depth):
    """从种子出发 depth-hop 图扩展"""
    expanded = set(seeds)
    frontier = set(seeds)

    for _ in range(depth):
        next_frontier = set()
        for docid in frontier:
            for neighbor in graph.get_neighbors(docid):
                if neighbor not in expanded:
                    next_frontier.add(neighbor)
                    expanded.add(neighbor)
        frontier = next_frontier

    return expanded


def _graph_expand_rerank(
    q_emb,
    doc_embs,
    docids,
    graph,
    seed_k,
    depth,
    alpha,
    recall_k,
    final_k,
):
    """图扩展 + 重排序"""
    idx = {d: i for i, d in enumerate(docids)}
    scores = doc_embs @ q_emb
    top = np.argsort(scores)[-recall_k:][::-1]

    dense_map = {docids[i]: float(scores[i]) for i in top if scores[i] > 0}
    seeds = {docids[i] for i in top[:seed_k] if scores[i] > 0}
    expanded = _expand(seeds, graph, depth)
    dense_set = set(dense_map)

    scored = []
    for did in dense_set | expanded:
        if did not in idx:
            continue

        ds = dense_map.get(did)
        if ds is None:
            ds = float(doc_embs[idx[did]] @ q_emb)

        overlap = len(graph.get_neighbors(did) & dense_set)
        gs = 0.5 * (1.0 if did in expanded else 0.0) + 0.5 * min(overlap / 3.0, 1.0)
        fs = alpha * max(ds, 0) + (1 - alpha) * gs
        scored.append((did, fs))

    scored.sort(key=lambda x: -x[1])
    return scored[:final_k]


def _graph_attn_rerank(
    q_emb,
    doc_embs,
    docids,
    graph,
    seed_k,
    depth,
    alpha,
    beta,
    temperature,
    recall_k,
    final_k,
):
    """查询感知的图注意力扩展 + 重排序"""
    idx = {d: i for i, d in enumerate(docids)}
    scores = doc_embs @ q_emb
    top = np.argsort(scores)[-recall_k:][::-1]

    dense_map = {docids[i]: float(scores[i]) for i in top if scores[i] > 0}
    seeds = {docids[i] for i in top[:seed_k] if scores[i] > 0}

    # 单跳注意力扩展
    expanded_scores: dict[str, float] = {}

    for seed in seeds:
        if seed not in idx:
            continue

        seed_score = dense_map.get(seed, 0.0)
        neighbors = [n for n in graph.get_neighbors(seed) if n in idx]
        if not neighbors:
            continue

        neighbor_embs = doc_embs[[idx[n] for n in neighbors]]
        attn_scores = (neighbor_embs @ q_emb) / temperature
        attn_weights = np.exp(attn_scores - attn_scores.max())
        attn_weights = attn_weights / attn_weights.sum()

        for j, neighbor in enumerate(neighbors):
            propagated = seed_score * attn_weights[j]
            expanded_scores[neighbor] = expanded_scores.get(neighbor, 0.0) + propagated

    # 多跳扩展
    if depth > 1:
        frontier = set(seeds)
        all_expanded = set(seeds)

        for hop in range(1, depth):
            next_frontier = set()
            for node in frontier:
                for neighbor in graph.get_neighbors(node):
                    if neighbor not in all_expanded and neighbor in idx:
                        next_frontier.add(neighbor)
                        all_expanded.add(neighbor)

            if next_frontier:
                nl = list(next_frontier)
                ne = doc_embs[[idx[n] for n in nl]]
                attn_scores = (ne @ q_emb) / temperature
                attn_weights = np.exp(attn_scores - attn_scores.max())
                attn_weights = attn_weights / attn_weights.sum()

                for j, neighbor in enumerate(nl):
                    expanded_scores[neighbor] = expanded_scores.get(neighbor, 0.0) * attn_weights[j] * (beta**hop)

            frontier = next_frontier

    # 融合分数
    all_candidates = set(dense_map) | set(expanded_scores)
    scored = []

    for did in all_candidates:
        if did not in idx:
            continue

        ds = dense_map.get(did)
        if ds is None:
            ds = float(doc_embs[idx[did]] @ q_emb)

        gs = expanded_scores.get(did, 0.0)
        fs = alpha * max(ds, 0) + beta * gs
        scored.append((did, fs))

    scored.sort(key=lambda x: -x[1])
    return scored[:final_k]


class _GraphBase(QueryShotRetriever):
    """图增强检索器基类"""

    cfg_cls = GraphExpandConfig

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.retriever_cfg: GraphExpandConfig
        self._graph = None

    @property
    def settings(self):
        return self.config_tostr(self.retriever_cfg)

    def build_index(self, data):
        # 复用 QueryShotRetriever 的 encode + qs fusion 逻辑
        super().build_index(data)

        # 加载图
        self._graph = _load_graph(data)
        if self._graph:
            print(f"Graph loaded: {len(self._graph.neighbors)} nodes")
        else:
            print("Warning: No graph data loaded")

    def batch_search(self, queries, top_k, show_progress=True):
        q_embs = self.encode_texts(queries, show_progress=show_progress)

        results = []
        iterator = tqdm(range(len(queries)), desc=f"[{self.name}]") if show_progress else range(len(queries))

        for i in iterator:
            results.append(self._search_one(q_embs[i], top_k))

        return results

    def _search_one(self, q_emb, top_k):
        raise NotImplementedError


class GraphExpansionRetriever(_GraphBase):
    """Dense + 图扩展检索器"""

    name = "Graph-Expn"
    cfg_cls = GraphExpandConfig

    def _search_one(self, q_emb, top_k):
        if not self._graph:
            return SearchResult(docids=[], scores=[])

        scored = _graph_expand_rerank(
            q_emb,
            self._doc_embeddings,
            self._docids,
            self._graph,
            self.retriever_cfg.seed_k,
            self.retriever_cfg.depth,
            self.retriever_cfg.alpha,
            self.retriever_cfg.recall_k,
            top_k,
        )
        return SearchResult(
            docids=[d for d, _ in scored],
            scores=[s for _, s in scored],
        )


class GraphAttentionRetriever(_GraphBase):
    """Dense + 查询感知图注意力检索器"""

    name = "Graph-Attn"
    cfg_cls = GraphAttnConfig

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.retriever_cfg: GraphAttnConfig

    def _search_one(self, q_emb, top_k):
        if not self._graph:
            return SearchResult(docids=[], scores=[])

        scored = _graph_attn_rerank(
            q_emb,
            self._doc_embeddings,
            self._docids,
            self._graph,
            self.retriever_cfg.seed_k,
            self.retriever_cfg.depth,
            self.retriever_cfg.alpha,
            self.retriever_cfg.beta,
            self.retriever_cfg.temperature,
            self.retriever_cfg.recall_k,
            top_k,
        )
        return SearchResult(
            docids=[d for d, _ in scored],
            scores=[s for _, s in scored],
        )


if __name__ == "__main__":
    from tool_retrieval.config import EModel
    from tool_retrieval.dataset import get_dataset
    from tool_retrieval.evaluator.experiment import Experiment

    dataset = get_dataset("toolrex.web")

    # GraphAttn
    retriever = GraphAttentionRetriever(
        model_name=EModel.QWEN_EMBED.value,
        qsrc="synth",
        max_shot=3,
        seed_k=5,
        depth=2,
        alpha=0.9,
        beta=0.5,
    )
    Experiment(dataset, retriever).run()

    # GraphExpand
    retriever = GraphExpansionRetriever(
        model_name=EModel.QWEN_EMBED.value,
        qsrc="synth",
        max_shot=3,
        seed_k=5,
        depth=2,
        alpha=0.9,
    )
    Experiment(dataset, retriever).run()
