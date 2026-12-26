"""
QS-Graph：融合 Query-shot 意图原型与工具图传播结果。
"""

import json
from base64 import b32encode
from dataclasses import dataclass, fields
from functools import cache
from pathlib import Path

import numpy as np
from scipy import sparse, __version__ as scipy_version

from tool_retrieval.config import QSGraphConfig, exconfig
from tool_retrieval.dataset import BaseDataset, ToolHierarchy
from tool_retrieval.retriever.base import SearchResult
from tool_retrieval.retriever.qs_intent import (
    QSIntentRetriever,
    _ClusteredPrototypes,
    _PrototypeIndex,
    anchor_intent_prototypes,
)
from tool_retrieval.utils.array_cache import ArrayCache, artifact_digest, cache_key
from tool_retrieval.utils.encoder_identity import compute_identity, encoder_identity, resolve_model


def load_graph_files(paths: list[str]) -> list[tuple[str, str, str]]:
    """Merge grouped or flat triple lists. Propagation symmetrizes tool edges."""
    edges = set()
    for path in paths:
        graph = json.loads(Path(path).expanduser().read_text(encoding="utf-8"))
        groups = graph.values() if isinstance(graph, dict) else [graph]
        for group in groups:
            if not isinstance(group, list):
                raise ValueError(f"{path}: expected a list of graph triples")
            for i, edge in enumerate(group):
                if (not isinstance(edge, list) or len(edge) != 3
                        or not isinstance(edge[1], str) or not edge[1].strip()
                        or any(type(v) not in (str, int) for v in (edge[0], edge[2]))):
                    raise ValueError(f"{path}: invalid graph triple at index {i}")
                a, relation, b = map(str, edge)
                if a != b and relation.strip().lower().replace("_", "-") != "no-relation":
                    edges.add((a, relation, b))
    return sorted(edges)


_CLUSTER_ARRAYS = tuple(field.name for field in fields(_ClusteredPrototypes))
_CLUSTER_CODE = artifact_digest(Path(QSIntentRetriever._cluster_prototypes.__code__.co_filename))
_GRAPH_CODE = artifact_digest(Path(__file__))


@dataclass(frozen=True)
class _GraphPropagationInputs:
    normalized_adjacency: sparse.csr_matrix
    initial_features: np.ndarray
    tool_node_indices: np.ndarray
    hierarchy_tool_count: int
    category_count: int
    domain_count: int


@dataclass(frozen=True)
class _HierarchyRerankIndex:
    category_embeddings: np.ndarray
    tool_categories: np.ndarray
    tool_to_category: dict[str, int]


def _normalize_rows(values: np.ndarray, epsilon: float = 1e-10) -> np.ndarray:
    norms = np.linalg.norm(values, axis=1, keepdims=True)
    return np.divide(
        values,
        norms,
        out=np.zeros_like(values),
        where=norms > epsilon,
    )


def _normalize_adjacency(
    adjacency: sparse.csr_matrix,
    epsilon: float = 1e-10,
) -> sparse.csr_matrix:
    degrees = np.asarray(adjacency.sum(axis=1)).reshape(-1)
    regularized_degrees = np.maximum(degrees, epsilon)
    inverse_sqrt_degrees = 1.0 / np.sqrt(regularized_degrees)
    degree_matrix = sparse.diags(
        inverse_sqrt_degrees,
        format="csr",
    )
    return (degree_matrix @ adjacency @ degree_matrix).tocsr()


def aggregate_tool_features(
    prototypes: np.ndarray,
    cluster_support: np.ndarray,
    epsilon: float = 1e-10,
) -> np.ndarray:
    """按 cluster support 聚合意图原型，得到工具节点初始表示。"""
    tool_features = np.einsum(
        "nk,nkd->nd",
        cluster_support,
        prototypes,
    )
    return _normalize_rows(tool_features, epsilon=epsilon).astype(np.float32)


def _valid_hierarchy_node_ids(
    docids: list[str],
    hierarchy: ToolHierarchy,
) -> tuple[list[str], list[str]]:
    corpus_ids = set(docids)
    categories = sorted(
        {
            category_id
            for docid, category_id in hierarchy.tool_to_category.items()
            if docid in corpus_ids and category_id in hierarchy.category_to_domain
        }
    )
    domains = sorted(
        {
            hierarchy.category_to_domain[category_id]
            for category_id in categories
        }
    )
    return categories, domains


def build_heterogeneous_graph_inputs(
    docids: list[str],
    collaborative_edges: list[tuple[str, str, str]],
    tool_features: np.ndarray,
    hierarchy: ToolHierarchy,
    hierarchy_semantics: dict[str, np.ndarray],
    epsilon: float = 1e-10,
    hierarchy_edge_threshold: float = 0.0,
) -> _GraphPropagationInputs | None:
    """构建 domain-category-tool 节点特征与对称归一化加权邻接矩阵。"""
    category_ids, domain_ids = _valid_hierarchy_node_ids(docids, hierarchy)
    if not category_ids or not domain_ids:
        return None

    docid_to_index = {docid: index for index, docid in enumerate(docids)}
    category_to_index = {
        category_id: len(docids) + offset
        for offset, category_id in enumerate(category_ids)
    }
    domain_to_index = {
        domain_id: len(docids) + len(category_ids) + offset
        for offset, domain_id in enumerate(domain_ids)
    }

    category_tools: dict[str, list[int]] = {
        category_id: [] for category_id in category_ids
    }
    for docid, category_id in hierarchy.tool_to_category.items():
        if docid in docid_to_index and category_id in category_to_index:
            category_tools[category_id].append(docid_to_index[docid])

    domain_tools: dict[str, list[int]] = {
        domain_id: [] for domain_id in domain_ids
    }
    for category_id, tool_indices in category_tools.items():
        domain_id = hierarchy.category_to_domain[category_id]
        domain_tools[domain_id].extend(tool_indices)

    embedding_dim = tool_features.shape[1]
    category_features = np.zeros(
        (len(category_ids), embedding_dim),
        dtype=np.float32,
    )
    for offset, category_id in enumerate(category_ids):
        tool_indices = category_tools[category_id]
        semantics = np.asarray(
            hierarchy_semantics[category_id],
            dtype=np.float32,
        )
        combined = semantics + tool_features[tool_indices].mean(axis=0)
        category_features[offset] = _normalize_rows(
            combined[None, :],
            epsilon=epsilon,
        )[0]

    domain_features = np.zeros(
        (len(domain_ids), embedding_dim),
        dtype=np.float32,
    )
    for offset, domain_id in enumerate(domain_ids):
        tool_indices = domain_tools[domain_id]
        semantics = np.asarray(
            hierarchy_semantics[domain_id],
            dtype=np.float32,
        )
        combined = semantics + tool_features[tool_indices].mean(axis=0)
        domain_features[offset] = _normalize_rows(
            combined[None, :],
            epsilon=epsilon,
        )[0]

    initial_features = np.vstack(
        (tool_features, category_features, domain_features)
    ).astype(np.float32)

    # 对称边只保留一份，多种来源重合时取最大权重。
    undirected_weights: dict[tuple[int, int], float] = {}

    def add_edge(left: int, right: int, weight: float) -> None:
        if left == right or weight <= 0:
            return
        key = tuple(sorted((left, right)))
        undirected_weights[key] = max(undirected_weights.get(key, 0.0), weight)

    for source, relation, target in collaborative_edges:
        if relation.strip().lower() == "no-relation":
            continue
        if source not in docid_to_index or target not in docid_to_index:
            continue
        add_edge(docid_to_index[source], docid_to_index[target], 1.0)

    for docid, category_id in hierarchy.tool_to_category.items():
        if docid not in docid_to_index or category_id not in category_to_index:
            continue
        tool_index = docid_to_index[docid]
        category_index = category_to_index[category_id]
        weight = max(
            float(initial_features[tool_index] @ initial_features[category_index]),
            0.0,
        )
        if weight >= hierarchy_edge_threshold:
            add_edge(tool_index, category_index, weight)

    for category_id in category_ids:
        domain_id = hierarchy.category_to_domain[category_id]
        category_index = category_to_index[category_id]
        domain_index = domain_to_index[domain_id]
        weight = max(
            float(initial_features[category_index] @ initial_features[domain_index]),
            0.0,
        )
        if weight >= hierarchy_edge_threshold:
            add_edge(category_index, domain_index, weight)

    num_nodes = len(initial_features)
    rows: list[int] = []
    columns: list[int] = []
    values: list[float] = []
    for (left, right), weight in undirected_weights.items():
        rows.extend((left, right))
        columns.extend((right, left))
        values.extend((weight, weight))

    adjacency = sparse.csr_matrix(
        (
            np.asarray(values, dtype=np.float32),
            (rows, columns),
        ),
        shape=(num_nodes, num_nodes),
        dtype=np.float32,
    )
    covered_tools = sum(bool(indices) for indices in category_tools.values())
    hierarchy_tool_count = sum(len(indices) for indices in category_tools.values())
    if covered_tools == 0:
        return None

    return _GraphPropagationInputs(
        normalized_adjacency=_normalize_adjacency(
            adjacency,
            epsilon=epsilon,
        ),
        initial_features=initial_features,
        tool_node_indices=np.arange(len(docids), dtype=np.int64),
        hierarchy_tool_count=hierarchy_tool_count,
        category_count=len(category_ids),
        domain_count=len(domain_ids),
    )


def build_normalized_tool_adjacency(
    docids: list[str],
    edges: list[tuple[str, str, str]],
) -> sparse.csr_matrix:
    """构建仅含工具节点的对称归一化邻接矩阵。"""
    docid_to_index = {docid: index for index, docid in enumerate(docids)}
    undirected_edges: set[tuple[int, int]] = set()

    for source, relation, target in edges:
        if relation.strip().lower() == "no-relation":
            continue
        if source not in docid_to_index or target not in docid_to_index:
            continue

        source_index = docid_to_index[source]
        target_index = docid_to_index[target]
        if source_index == target_index:
            continue
        undirected_edges.add(tuple(sorted((source_index, target_index))))

    num_tools = len(docids)
    if not undirected_edges:
        return sparse.csr_matrix(
            (num_tools, num_tools),
            dtype=np.float32,
        )

    rows: list[int] = []
    columns: list[int] = []
    for source_index, target_index in undirected_edges:
        rows.extend((source_index, target_index))
        columns.extend((target_index, source_index))

    adjacency = sparse.csr_matrix(
        (
            np.ones(len(rows), dtype=np.float32),
            (rows, columns),
        ),
        shape=(num_tools, num_tools),
    )
    return _normalize_adjacency(adjacency)


def apply_graph_hyperlink_expansion(
    prototypes: np.ndarray,
    prototype_mask: np.ndarray,
    cluster_support: np.ndarray,
    normalized_adjacency: sparse.csr_matrix,
    graph_lambda: float,
    beta: float,
    layers: int,
    epsilon: float = 1e-10,
    initial_node_features: np.ndarray | None = None,
    tool_node_indices: np.ndarray | None = None,
) -> np.ndarray:
    """执行残差图传播，并将工具节点残差回注到意图原型。"""
    if initial_node_features is None:
        initial_node_features = aggregate_tool_features(prototypes, cluster_support, epsilon=epsilon)
    if tool_node_indices is None:
        tool_node_indices = np.arange(len(prototypes), dtype=np.int64)
    if normalized_adjacency.shape[0] != len(initial_node_features):
        raise ValueError("adjacency and initial_node_features have incompatible shapes")
    if len(tool_node_indices) != len(prototypes):
        raise ValueError("tool_node_indices must align with the prototype tools")

    residual = _structural_residual(
        normalized_adjacency, initial_node_features, tool_node_indices, graph_lambda, layers,
    )
    return _inject_residual(prototypes, prototype_mask, residual, beta, epsilon)


def _structural_residual(normalized_adjacency, initial_node_features, tool_node_indices, graph_lambda, layers):
    propagated = np.asarray(initial_node_features, dtype=np.float32).copy()
    for _ in range(layers):
        propagated = propagated + graph_lambda * (normalized_adjacency @ propagated)

    initial_tool_features = initial_node_features[tool_node_indices]
    return propagated[tool_node_indices] - initial_tool_features


def _inject_residual(prototypes, prototype_mask, residual, beta, epsilon):
    enhanced = np.empty_like(prototypes, dtype=np.float32)
    dtype = np.result_type(prototypes.dtype, residual.dtype)
    for start in range(0, len(prototypes), 256):
        rows = slice(start, start + 256)
        original = prototypes[rows]
        block = enhanced[rows] if dtype == enhanced.dtype else np.empty_like(original, dtype=dtype)
        np.add(original, beta * residual[rows, None, :], out=block)
        norms = np.linalg.norm(block, axis=2, keepdims=True)
        valid = norms > epsilon
        np.divide(block, norms, out=block, where=valid)
        np.copyto(block, original, where=~valid)
        block[~prototype_mask[rows]] = 0
        if block.dtype != enhanced.dtype:
            enhanced[rows] = block
    return enhanced


class QSGraphRetriever(QSIntentRetriever):
    """支持工具图和层级异构图传播，可选用层级信息重排。"""

    name = "QS-Graph"
    cfg_cls = QSGraphConfig

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.retriever_cfg: QSGraphConfig
        self._graph_index_active = False
        self._hierarchy_rerank_index: _HierarchyRerankIndex | None = None
        self._cache = None
        self._encoder_key = None
        self._model_path = None
        self._model_name = None
        self._encoder_device = None

    def _validate_config(self) -> None:
        super()._validate_config()
        cfg = self.retriever_cfg
        if cfg.graph_lambda < 0:
            raise ValueError("graph_lambda must be non-negative")
        if not 0 <= cfg.beta <= 1:
            raise ValueError("beta must be in [0, 1]")
        if cfg.layers <= 0:
            raise ValueError("layers must be positive")
        if cfg.graph_mode not in {"hierarchy", "tool_edges"}:
            raise ValueError("graph_mode must be 'hierarchy' or 'tool_edges'")
        if not 0 <= cfg.hierarchy_edge_threshold <= 1:
            raise ValueError("hierarchy_edge_threshold must be in [0, 1]")
        if cfg.hierarchy_seed_k <= 0:
            raise ValueError("hierarchy_seed_k must be positive")
        if not -1 <= cfg.hierarchy_gate_threshold <= 1:
            raise ValueError("hierarchy_gate_threshold must be in [-1, 1]")
        if not np.isfinite(cfg.hierarchy_residual_scale) or cfg.hierarchy_residual_scale < 0:
            raise ValueError("hierarchy_residual_scale must be finite and non-negative")

    @property
    def encoder(self):
        if self._model_path is None:
            return super().encoder
        from tool_retrieval.utils.model_pool import get_encoder

        if self._model is None:
            self._model = get_encoder(
                self._model_name,
                self._encoder_device,
                auto_gpu=False,
                model_identity=self._encoder_key,
                max_seq_length=self.retriever_cfg.max_seq_length,
                model_path=str(self._model_path),
            )
        return self._model

    def _cache_arrays(self, stage, key, names, build):
        if self._cache is None:
            return build()
        return self._cache.get_or_build(stage, key, names, build)

    def _text_vectors(self, stage, texts, data_name=None, show_progress=True):
        key = cache_key(self._encoder_key, texts) if self._cache is not None else None

        def encode():
            if self._cache is None or data_name is None:
                vectors = self.encode_texts(texts, show_progress=show_progress)
            else:
                from tool_retrieval.utils.embedding_cache import get_embedding_cache

                encoder_tag = b32encode(bytes.fromhex(self._encoder_key)).decode().rstrip("=").lower()
                collection = get_embedding_cache().get_collection("qsg", encoder_tag)
                keys = [f"{self._encoder_key}:{stage}:{cache_key(text)}" for text in texts]
                vectors = self.encode_with_cache(collection, keys, texts, data_name)
            return {"vectors": vectors}

        return self._cache_arrays(stage, key, ("vectors",), encode)["vectors"]

    def _encode_search_queries(self, queries, show_progress):
        return self._text_vectors("queries", queries, show_progress=show_progress)

    def build_index(self, data: BaseDataset) -> None:
        self._validate_config()
        self._prototype_index = None
        self._doc_embeddings = None
        self._graph_index_active = False
        self._hierarchy_rerank_index = None
        self._cache = ArrayCache(exconfig.cache_dir / "qs_graph") if self.retriever_cfg.enable_cache else None
        self._model = None
        cfg = self.retriever_cfg
        self._model_name = cfg.model_name
        self._model_path = resolve_model(cfg.model_name)
        self._encoder_device = cfg.device
        if cfg.auto_gpu and cfg.device in ("cuda", "cuda:0"):
            from tool_retrieval.utils.model_pool import _resolve_auto_gpu

            self._encoder_device = _resolve_auto_gpu(cfg.device)
        self._encoder_key = encoder_identity(
            self._model_path, cfg.model_name, cfg.max_seq_length, cfg.batch_size,
            self._encoder_device, self._preprocess, self.encode_texts,
        )
        queryshots = self._load_queryshots(data)
        self._docids = [doc.docid for doc in data.corpus.values()]
        doc_texts = [doc.to_text() for doc in data.corpus.values()]
        if not queryshots:
            self._doc_embeddings = self._text_vectors("documents", doc_texts, data.name)
            print("Warning: No query-shot data; using dense document index")
            return

        edges = load_graph_files(cfg.graph_files) if cfg.graph_files else (data.load_toolgraph() or [])
        hierarchy = data.load_tool_hierarchy() if cfg.graph_mode == "hierarchy" else None
        cluster_device = self._resolve_intent_cluster_device()
        cluster_key = anchor_key = residual_key = index_key = None
        if self._cache is not None:
            cluster_key = cache_key(
                self._encoder_key, self._docids, doc_texts, list(queryshots.items()),
                cfg.max_intent_prototypes, cfg.intent_coverage_threshold,
                compute_identity(str(cluster_device) if cluster_device is not None else None),
                cfg.intent_cluster_batch_size, np.__version__,
                _CLUSTER_CODE,
            )
            anchor_key = cache_key(cluster_key, _GRAPH_CODE, cfg.intent_fusion_mode, cfg.alpha,
                                   cfg.low_evidence_doc_weight)
            hierarchy_inputs = (
                [list(values.items()) for values in vars(hierarchy).values()]
                if hierarchy is not None else None
            )
            residual_key = cache_key(
                anchor_key, edges, hierarchy_inputs,
                cfg.graph_mode, cfg.hierarchy_edge_threshold,
                cfg.graph_lambda, cfg.layers, scipy_version,
            )
            index_key = cache_key(residual_key, cfg.beta)

        def cluster():
            self._doc_embeddings = self._text_vectors("documents", doc_texts, data.name)
            texts = list(dict.fromkeys(text for shots in queryshots.values() for text in shots))
            vectors = self._text_vectors("query_shots", texts, data.name)
            by_text = dict(zip(texts, vectors))
            by_tool = {
                docid: [by_text[text] for text in shots] for docid, shots in queryshots.items()
            }
            return vars(self._cluster_prototypes(by_tool, cluster_device))

        @cache
        def clustered():
            return _ClusteredPrototypes(**self._cache_arrays(
                "clusters", cluster_key, _CLUSTER_ARRAYS, cluster,
            ))

        def anchor():
            prototypes = clustered()
            return {
                "prototypes": self._anchor_prototypes(prototypes),
                "mask": prototypes.mask,
                "support": prototypes.support,
            }

        def build_graph_index():
            anchors = self._cache_arrays(
                "anchors", anchor_key, ("prototypes", "mask", "support"), anchor,
            )
            prototypes, mask, support = (anchors[name] for name in ("prototypes", "mask", "support"))
            residual = self._cache_arrays(
                "residual", residual_key, ("residual",),
                lambda: self._graph_residual(edges, hierarchy, prototypes, support),
            )
            if residual is None:
                self._set_intent_index(clustered())
                return None
            enhanced = _inject_residual(prototypes, mask, residual["residual"], cfg.beta, self._EPSILON)
            return {"embeddings": enhanced, "mask": mask, "support": support}

        index = self._cache_arrays("index", index_key, ("embeddings", "mask", "support"), build_graph_index)
        if index is not None:
            self._prototype_index = _PrototypeIndex(counts=index["mask"].sum(axis=1), **index)
            self._graph_index_active = True
            if cfg.hierarchy_rerank:
                if cfg.graph_mode == "tool_edges":
                    hierarchy = data.load_tool_hierarchy()
                if hierarchy is not None:
                    self._hierarchy_rerank_index = self._build_hierarchy_rerank_index(hierarchy)

    def _build_hierarchy_rerank_index(self, hierarchy: ToolHierarchy) -> _HierarchyRerankIndex | None:
        category_ids, _ = _valid_hierarchy_node_ids(self._docids, hierarchy)
        if not category_ids:
            return None

        category_indices = {category_id: index for index, category_id in enumerate(category_ids)}
        unknown_category = len(category_ids)
        tool_to_category = {
            docid: category_indices.get(hierarchy.tool_to_category.get(docid), unknown_category)
            for docid in self._docids
        }
        texts = [hierarchy.category_texts.get(category_id, category_id) for category_id in category_ids]
        category_embeddings = self._text_vectors(
            "factorial_hierarchy_categories", texts, show_progress=False,
        )
        return _HierarchyRerankIndex(
            category_embeddings=category_embeddings,
            tool_categories=np.asarray(list(tool_to_category.values()), dtype=np.intp),
            tool_to_category=tool_to_category,
        )

    def _add_hierarchy_residual(self, query_embeddings: np.ndarray, scores: np.ndarray, top_k: int) -> None:
        index = self._hierarchy_rerank_index
        cfg = self.retriever_cfg
        gates = np.maximum(query_embeddings @ index.category_embeddings.T - cfg.hierarchy_gate_threshold, 0.0)
        gates = np.pad(gates, ((0, 0), (0, 1)))
        seed_k = cfg.hierarchy_seed_k
        for row, gate in zip(scores, gates):
            if not gate.any():
                continue
            seeds = self._top_k_from_scores(row, max(top_k, seed_k))
            anchors = np.zeros(len(gate), dtype=row.dtype)
            for docid, score in zip(seeds.docids[:seed_k], seeds.scores[:seed_k]):
                category = index.tool_to_category[docid]
                anchors[category] = max(anchors[category], score)
            gap = np.maximum(anchors[index.tool_categories] - row, 0.0)
            row += cfg.hierarchy_residual_scale * gate[index.tool_categories] * gap

    def _anchor_prototypes(self, clustered):
        cfg = self.retriever_cfg
        if cfg.intent_fusion_mode == "fixed_anchor":
            weight = cfg.alpha
        else:
            weight = np.asarray(
                [self._dynamic_doc_weight(int(count)) for count in clustered.evidence_counts],
                dtype=np.float32,
            )[:, None, None]
        output = np.empty_like(clustered.embeddings)
        for start in range(0, len(output), 256):
            rows = slice(start, start + 256)
            output[rows] = anchor_intent_prototypes(
                clustered.documents[rows], clustered.embeddings[rows], clustered.mask[rows],
                weight[rows] if isinstance(weight, np.ndarray) else weight,
                self._EPSILON,
            )
        return output

    def _graph_residual(self, edges, hierarchy, anchored_prototypes, support):
        tool_features = aggregate_tool_features(
            anchored_prototypes,
            support,
            epsilon=self._EPSILON,
        )
        graph_inputs: _GraphPropagationInputs | None = None
        if hierarchy is not None:
            category_ids, domain_ids = _valid_hierarchy_node_ids(
                self._docids,
                hierarchy,
            )
            hierarchy_ids = category_ids + domain_ids
            if hierarchy_ids:
                hierarchy_texts = [
                    hierarchy.category_texts.get(node_id, node_id)
                    if node_id in hierarchy.category_texts
                    else hierarchy.domain_texts.get(node_id, node_id)
                    for node_id in hierarchy_ids
                ]
                hierarchy_embeddings = self.encode_texts(
                    hierarchy_texts,
                    show_progress=False,
                )
                graph_inputs = build_heterogeneous_graph_inputs(
                    docids=self._docids,
                    collaborative_edges=edges,
                    tool_features=tool_features,
                    hierarchy=hierarchy,
                    hierarchy_semantics=dict(
                        zip(hierarchy_ids, hierarchy_embeddings)
                    ),
                    epsilon=self._EPSILON,
                    hierarchy_edge_threshold=self.retriever_cfg.hierarchy_edge_threshold,
                )
                if graph_inputs is not None and graph_inputs.normalized_adjacency.nnz == 0:
                    graph_inputs = None

        if graph_inputs is None:
            if self.retriever_cfg.graph_mode == "tool_edges":
                print("Using tool-to-tool edges")
            elif hierarchy is None:
                print("Warning: No hierarchy metadata; falling back to tool-to-tool edges")
            else:
                print("Warning: Hierarchy graph unavailable; falling back to tool-to-tool edges")
            normalized_adjacency = build_normalized_tool_adjacency(
                self._docids,
                edges,
            )
            if normalized_adjacency.nnz == 0:
                print("Warning: No valid graph edges; using QS-Intent index")
                return
            graph_inputs = _GraphPropagationInputs(
                normalized_adjacency=normalized_adjacency,
                initial_features=tool_features,
                tool_node_indices=np.arange(len(self._docids), dtype=np.int64),
                hierarchy_tool_count=0,
                category_count=0,
                domain_count=0,
            )
            graph_description = "tool-to-tool edges"
        else:
            graph_description = (
                f"hierarchy tools={graph_inputs.hierarchy_tool_count}/{len(self._docids)}, "
                f"categories={graph_inputs.category_count}, "
                f"domains={graph_inputs.domain_count}"
            )

        print(
            "Applying Graph Hyperlink Expansion "
            f"(graph_lambda={self.retriever_cfg.graph_lambda}, "
            f"beta={self.retriever_cfg.beta}, "
            f"layers={self.retriever_cfg.layers}, "
            f"{graph_description})..."
        )

        return {"residual": _structural_residual(
            graph_inputs.normalized_adjacency, graph_inputs.initial_features,
            graph_inputs.tool_node_indices, self.retriever_cfg.graph_lambda, self.retriever_cfg.layers,
        )}

    def batch_search(
        self,
        queries: list[str],
        top_k: int,
        show_progress: bool = True,
    ) -> list[SearchResult]:
        index = self._prototype_index
        if not self._graph_index_active or index is None:
            return super().batch_search(
                queries,
                top_k,
                show_progress=show_progress,
            )

        rerank = None
        if self.retriever_cfg.hierarchy_rerank and self._hierarchy_rerank_index is not None:
            rerank = self._add_hierarchy_residual
        return self._batch_search_prototypes(
            queries,
            top_k,
            show_progress=show_progress,
            rerank=rerank,
        )


