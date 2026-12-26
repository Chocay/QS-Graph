"""
Query-Shot Intent Fusion — 自适应意图原型增强检索
"""

from collections.abc import Callable
from dataclasses import dataclass, replace

import numpy as np
from tqdm import tqdm

from tool_retrieval.config import QSIConfig
from tool_retrieval.dataset import BaseDataset
from tool_retrieval.retriever.base import SearchResult
from tool_retrieval.retriever.dense import DenseRetriever
from tool_retrieval.utils.utils import hash_for_cache


_INTENT_FUSION_MODES = {"fixed_anchor", "adaptive_evidence"}


def anchor_intent_prototypes(
    documents: np.ndarray,
    prototypes: np.ndarray,
    prototype_mask: np.ndarray,
    alpha: float,
    epsilon: float = 1e-10,
) -> np.ndarray:
    """使用统一 alpha 将每个意图原型锚定到工具文档。"""
    anchored = alpha * documents[:, None, :] + (1 - alpha) * prototypes
    norms = np.linalg.norm(anchored, axis=2, keepdims=True)
    anchored = np.divide(
        anchored,
        norms,
        out=np.zeros_like(anchored),
        where=norms > epsilon,
    )
    anchored[~prototype_mask] = 0
    return anchored.astype(np.float32)


@dataclass(frozen=True)
class _PrototypeIndex:
    embeddings: np.ndarray
    mask: np.ndarray
    counts: np.ndarray
    support: np.ndarray


@dataclass(frozen=True)
class _ClusteredPrototypes:
    documents: np.ndarray
    embeddings: np.ndarray
    mask: np.ndarray
    support: np.ndarray
    mean_evidence: np.ndarray
    evidence_counts: np.ndarray


@dataclass(frozen=True)
class _IntentPrototypeIndex(_PrototypeIndex):
    mean_evidence: np.ndarray
    reliability: np.ndarray
    doc_weights: np.ndarray
    doc_mean: np.ndarray
    doc_proto: np.ndarray
    mean_proto: np.ndarray
    mean_norm_sq: np.ndarray
    proto_gram: np.ndarray


class QSIntentRetriever(DenseRetriever):
    name = "QS-Intent"
    cfg_cls = QSIConfig
    _EPSILON = 1e-10

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.retriever_cfg: QSIConfig
        self._prototype_index: _PrototypeIndex | None = None

    @property
    def method_name(self) -> str:
        source = self.retriever_cfg.qsrc
        max_shot = self.retriever_cfg.max_shot
        shot_tag = "MX" if max_shot is None else f"{max_shot:02d}"
        return f"{self.name}[{source}{shot_tag}]"

    def _validate_config(self) -> None:
        cfg = self.retriever_cfg
        if not 0 <= cfg.alpha <= 1:
            raise ValueError("alpha must be in [0, 1]")
        if cfg.intent_fusion_mode not in _INTENT_FUSION_MODES:
            raise ValueError(
                "intent_fusion_mode must be one of "
                f"{sorted(_INTENT_FUSION_MODES)}"
            )
        if cfg.attention_temperature <= 0:
            raise ValueError("attention_temperature must be positive")
        if not 0 <= cfg.low_evidence_doc_weight <= 1:
            raise ValueError("low_evidence_doc_weight must be in [0, 1]")
        if cfg.max_intent_prototypes <= 0:
            raise ValueError("max_intent_prototypes must be positive")
        if not 0 <= cfg.intent_coverage_threshold <= 1:
            raise ValueError("intent_coverage_threshold must be in [0, 1]")
        if cfg.intent_cluster_device != "auto" and cfg.intent_cluster_device != "cpu" and not cfg.intent_cluster_device.startswith("cuda"):
            raise ValueError("intent_cluster_device must be 'auto', 'cpu', or a CUDA device")
        if cfg.intent_cluster_batch_size <= 0:
            raise ValueError("intent_cluster_batch_size must be positive")

    def _evidence_reliability(self, evidence_count: int) -> float:
        """用超出原型预算的样本数占比估计证据可靠度。"""
        if evidence_count <= 0:
            return 0.0

        prototype_budget = self.retriever_cfg.max_intent_prototypes
        repeated_evidence = max(
            evidence_count - prototype_budget,
            0,
        )
        return repeated_evidence / (repeated_evidence + prototype_budget)

    def _dynamic_doc_weight(self, evidence_count: int) -> float:
        """固定模式返回 alpha，自适应模式根据样本量调整文档权重。"""
        if self.retriever_cfg.intent_fusion_mode == "fixed_anchor":
            return self.retriever_cfg.alpha
        if evidence_count <= 0:
            return 1.0

        reliability = self._evidence_reliability(evidence_count)
        return (1 - reliability) * self.retriever_cfg.low_evidence_doc_weight + reliability * self.retriever_cfg.alpha

    def _load_queryshots(self, data: BaseDataset) -> dict[str, list[str]]:
        queryshots = data.load_queryshot(self.retriever_cfg.qsrc)
        if not queryshots:
            return {}

        corpus_ids = set(data.corpus)
        queryshots = {docid: texts for docid, texts in queryshots.items() if docid in corpus_ids}

        max_shot = self.retriever_cfg.max_shot
        if max_shot is not None and max_shot >= 0:
            queryshots = {docid: texts[:max_shot] for docid, texts in queryshots.items()}

        return {docid: texts for docid, texts in queryshots.items() if texts}

    def encode_queryshots(
        self,
        data: BaseDataset,
        queryshots: dict[str, list[str]],
    ) -> dict[str, list[np.ndarray]]:
        """去重编码 query-shot，并按工具重新分组。"""
        unique_texts = list(dict.fromkeys(text for texts in queryshots.values() for text in texts))
        if not unique_texts:
            return {}

        print(f"[{self.model_tag}] Encoding query-shot texts...")
        if self.retriever_cfg.enable_cache:
            from tool_retrieval.utils.embedding_cache import get_embedding_cache

            cache = get_embedding_cache()
            collection = cache.get_collection(data.name, self.model_tag)
            cache_keys = [f"qs:{hash_for_cache(text)}" for text in unique_texts]
            embeddings = self.encode_with_cache(
                collection,
                cache_keys,
                unique_texts,
                data.name,
            )
        else:
            embeddings = self.encode_texts(unique_texts)

        text_to_embedding = dict(zip(unique_texts, embeddings))
        return {docid: [text_to_embedding[text] for text in texts] for docid, texts in queryshots.items()}

    @classmethod
    def _spherical_kmeans(
        cls,
        shots: np.ndarray,
        num_clusters: int,
        max_iter: int = 30,
    ) -> np.ndarray:
        """确定性 spherical K-means，返回归一化的非空聚类中心。"""
        num_clusters = min(num_clusters, len(shots))
        mean = shots.mean(axis=0)
        first = int(np.argmax(shots @ mean)) if np.linalg.norm(mean) > cls._EPSILON else 0
        seed_indices = [first]

        while len(seed_indices) < num_clusters:
            similarities = shots @ shots[seed_indices].T
            nearest = np.max(similarities, axis=1)
            nearest[seed_indices] = np.inf
            seed_indices.append(int(np.argmin(nearest)))

        centers = shots[seed_indices].copy()
        previous_assignments = None
        for _ in range(max_iter):
            assignments = np.argmax(shots @ centers.T, axis=1)
            if previous_assignments is not None and np.array_equal(
                assignments,
                previous_assignments,
            ):
                break
            previous_assignments = assignments

            for cluster_id in range(num_clusters):
                members = shots[assignments == cluster_id]
                if not len(members):
                    continue
                center = members.mean(axis=0)
                norm = np.linalg.norm(center)
                if norm > cls._EPSILON:
                    centers[cluster_id] = center / norm

        assignments = np.argmax(shots @ centers.T, axis=1)
        supported = (
            np.bincount(
                assignments,
                minlength=num_clusters,
            )
            > 0
        )
        return centers[supported]

    def _select_intent_prototypes(
        self,
        embeddings: list[np.ndarray],
    ) -> np.ndarray:
        """选择满足覆盖率要求的最小原型数，未达标时使用最大可用数量。"""
        shots = np.asarray(np.stack(embeddings), dtype=np.float32)
        norms = np.linalg.norm(shots, axis=1, keepdims=True)
        valid = norms[:, 0] > self._EPSILON
        shots = shots[valid]
        norms = norms[valid]
        if not len(shots):
            return np.empty(
                (0, embeddings[0].shape[0]),
                dtype=np.float32,
            )
        shots = shots / norms

        selected = shots[:1]
        max_clusters = min(
            self.retriever_cfg.max_intent_prototypes,
            len(shots),
        )
        for num_clusters in range(1, max_clusters + 1):
            selected = self._spherical_kmeans(shots, num_clusters)
            coverage = np.max(shots @ selected.T, axis=1).mean()
            if coverage >= self.retriever_cfg.intent_coverage_threshold:
                break
        return selected.astype(np.float32)

    def _resolve_intent_cluster_device(self):
        requested = self.retriever_cfg.intent_cluster_device
        if requested == "cpu":
            return None

        try:
            import torch
        except ImportError:
            if requested != "auto":
                raise RuntimeError("PyTorch is required for GPU intent clustering")
            return None

        if not torch.cuda.is_available():
            if requested != "auto":
                raise RuntimeError("CUDA intent clustering was requested, but CUDA is unavailable")
            return None

        if requested.startswith("cuda"):
            return torch.device(requested)

        if self.retriever_cfg.device == "cpu":
            return None
        if self.retriever_cfg.auto_gpu:
            from tool_retrieval.utils.gpu import auto_select_device

            try:
                selected = auto_select_device(fallback="cpu", verbose=False)
            except RuntimeError:
                return None
            return torch.device(selected) if selected.startswith("cuda") else None
        return torch.device(self.retriever_cfg.device)

    @staticmethod
    def _batched_spherical_kmeans_gpu(
        torch,
        shots,
        num_clusters: int,
        epsilon: float,
        max_iter: int = 30,
    ):
        batch_size, num_shots, _ = shots.shape
        batch_indices = torch.arange(batch_size, device=shots.device)

        means = shots.mean(dim=1)
        first_scores = torch.sum(shots * means[:, None, :], dim=2)
        first_indices = torch.argmax(first_scores, dim=1)
        mean_norms = torch.linalg.vector_norm(means, dim=1)
        first_indices = torch.where(
            mean_norms > epsilon,
            first_indices,
            torch.zeros_like(first_indices),
        )
        seed_indices = [first_indices]
        centers = [shots[batch_indices, first_indices]]

        while len(seed_indices) < num_clusters:
            center_matrix = torch.stack(centers, dim=1)
            similarities = torch.bmm(shots, center_matrix.transpose(1, 2))
            nearest = similarities.max(dim=2).values
            selected = torch.stack(seed_indices, dim=1)
            nearest.scatter_(1, selected, float("inf"))
            next_indices = torch.argmin(nearest, dim=1)
            seed_indices.append(next_indices)
            centers.append(shots[batch_indices, next_indices])

        centers = torch.stack(centers, dim=1)
        previous_assignments = None
        for _ in range(max_iter):
            assignments = torch.bmm(shots, centers.transpose(1, 2)).argmax(dim=2)
            if previous_assignments is not None and torch.equal(
                assignments,
                previous_assignments,
            ):
                break
            previous_assignments = assignments

            one_hot = torch.nn.functional.one_hot(
                assignments,
                num_classes=num_clusters,
            ).to(dtype=shots.dtype)
            sums = torch.bmm(one_hot.transpose(1, 2), shots)
            counts = one_hot.sum(dim=1, keepdim=False).unsqueeze(-1)
            norms = torch.linalg.vector_norm(sums, dim=2, keepdim=True)
            updated = sums / norms.clamp_min(epsilon)
            replace_mask = (counts > 0) & (norms > epsilon)
            centers = torch.where(replace_mask, updated, centers)

        assignments = torch.bmm(shots, centers.transpose(1, 2)).argmax(dim=2)
        counts = torch.nn.functional.one_hot(
            assignments,
            num_classes=num_clusters,
        ).sum(dim=1)
        supported = counts > 0
        coverage = torch.bmm(shots, centers.transpose(1, 2))
        coverage = coverage.masked_fill(~supported[:, None, :], -torch.inf)
        coverage = coverage.max(dim=2).values.mean(dim=1)
        return centers, supported, coverage

    def _select_intent_prototypes_batch_gpu(
        self,
        embeddings: list[np.ndarray],
        device,
    ) -> list[np.ndarray]:
        import torch

        shots = torch.as_tensor(
            np.stack(embeddings),
            dtype=torch.float32,
            device=device,
        )
        batch_size, num_shots, _ = shots.shape
        max_clusters = min(self.retriever_cfg.max_intent_prototypes, num_shots)
        chosen: list[np.ndarray | None] = [None] * batch_size
        completed = np.zeros(batch_size, dtype=bool)

        for num_clusters in range(1, max_clusters + 1):
            centers, supported, coverage = self._batched_spherical_kmeans_gpu(
                torch,
                shots,
                num_clusters,
                self._EPSILON,
            )
            centers = centers.detach().cpu().numpy()
            supported = supported.detach().cpu().numpy()
            coverage = coverage.detach().cpu().numpy()
            for index in np.flatnonzero(~completed):
                chosen[index] = centers[index, supported[index]].copy()
                if coverage[index] >= self.retriever_cfg.intent_coverage_threshold:
                    completed[index] = True
            if completed.all():
                break

        return [item for item in chosen if item is not None]

    def _cluster_prototypes(
        self,
        queryshot_embeddings: dict[str, list[np.ndarray]],
        cluster_device,
    ) -> _ClusteredPrototypes:
        """构建文档、均值证据和意图原型相互独立的检索索引。"""
        doc_embeddings = np.asarray(
            self._doc_embeddings,
            dtype=np.float32,
        )
        doc_norms = np.linalg.norm(
            doc_embeddings,
            axis=1,
            keepdims=True,
        )
        docs = np.divide(
            doc_embeddings,
            doc_norms,
            out=np.zeros_like(doc_embeddings),
            where=doc_norms > self._EPSILON,
        )

        prototypes_per_doc: list[np.ndarray] = []
        support_per_doc: list[np.ndarray] = []
        mean_evidence_per_doc: list[np.ndarray] = []
        evidence_counts: list[int] = []
        shot_matrices: list[np.ndarray] = []

        for docid in self._docids:
            shots = queryshot_embeddings.get(docid, [])
            if shots:
                shot_matrix = np.asarray(
                    np.stack(shots),
                    dtype=np.float32,
                )
                shot_norms = np.linalg.norm(
                    shot_matrix,
                    axis=1,
                    keepdims=True,
                )
                valid = shot_norms[:, 0] > self._EPSILON
                shot_matrix = shot_matrix[valid]
                shot_norms = shot_norms[valid]
            else:
                shot_matrix = np.empty(
                    (0, docs.shape[1]),
                    dtype=np.float32,
                )
                shot_norms = np.empty((0, 1), dtype=np.float32)

            if len(shot_matrix):
                shot_matrix = shot_matrix / shot_norms
            shot_matrices.append(shot_matrix)

        intent_prototypes_per_doc: list[np.ndarray | None] = [
            None
        ] * len(self._docids)
        if cluster_device is None:
            for doc_index, shot_matrix in enumerate(shot_matrices):
                if len(shot_matrix):
                    intent_prototypes_per_doc[doc_index] = self._select_intent_prototypes(
                        list(shot_matrix)
                    )
        else:
            import torch

            print(
                f"[QS-Intent] Batched spherical K-means on {cluster_device} "
                f"(batch_size={self.retriever_cfg.intent_cluster_batch_size})"
            )
            indices_by_shot_count: dict[int, list[int]] = {}
            for doc_index, shot_matrix in enumerate(shot_matrices):
                if len(shot_matrix):
                    indices_by_shot_count.setdefault(len(shot_matrix), []).append(doc_index)
            with torch.no_grad():
                for shot_count, doc_indices in indices_by_shot_count.items():
                    batch_size = self.retriever_cfg.intent_cluster_batch_size
                    for start in range(0, len(doc_indices), batch_size):
                        batch_indices = doc_indices[start : start + batch_size]
                        batch_prototypes = self._select_intent_prototypes_batch_gpu(
                            [shot_matrices[index] for index in batch_indices],
                            cluster_device,
                        )
                        for doc_index, prototypes in zip(batch_indices, batch_prototypes):
                            intent_prototypes_per_doc[doc_index] = prototypes
            torch.cuda.empty_cache()

        for doc_index, (docid, doc_embedding, shot_matrix) in enumerate(
            zip(self._docids, docs, shot_matrices)
        ):
            if len(shot_matrix):
                intent_prototypes = intent_prototypes_per_doc[doc_index]
                if intent_prototypes is None:
                    raise RuntimeError(f"Missing intent prototypes for document {docid}")
                assignments = np.argmax(
                    shot_matrix @ intent_prototypes.T,
                    axis=1,
                )
                cluster_sizes = np.bincount(
                    assignments,
                    minlength=len(intent_prototypes),
                ).astype(np.float32)
                support = cluster_sizes / cluster_sizes.sum()
                mean_evidence = shot_matrix.mean(axis=0)
                evidence_count = len(shot_matrix)
            else:
                intent_prototypes = doc_embedding[None, :]
                support = np.ones(1, dtype=np.float32)
                mean_evidence = np.zeros_like(doc_embedding)
                evidence_count = 0

            prototypes_per_doc.append(intent_prototypes.astype(np.float32))
            support_per_doc.append(support)
            mean_evidence_per_doc.append(mean_evidence.astype(np.float32))
            evidence_counts.append(evidence_count)

        max_count = max(map(len, prototypes_per_doc))
        embedding_dim = self._doc_embeddings.shape[1]
        prototype_embeddings = np.zeros(
            (len(self._docids), max_count, embedding_dim),
            dtype=np.float32,
        )
        prototype_mask = np.zeros(
            (len(self._docids), max_count),
            dtype=bool,
        )
        prototype_support = np.zeros(
            (len(self._docids), max_count),
            dtype=np.float32,
        )

        for doc_index, (prototypes, support) in enumerate(zip(prototypes_per_doc, support_per_doc)):
            count = len(prototypes)
            prototype_embeddings[doc_index, :count] = prototypes
            prototype_mask[doc_index, :count] = True
            prototype_support[doc_index, :count] = support

        return _ClusteredPrototypes(
            documents=docs,
            embeddings=prototype_embeddings,
            mask=prototype_mask,
            support=prototype_support,
            mean_evidence=np.asarray(mean_evidence_per_doc, dtype=np.float32),
            evidence_counts=np.asarray(evidence_counts, dtype=np.int64),
        )

    def _build_prototype_index(self, queryshot_embeddings: dict[str, list[np.ndarray]]) -> None:
        clustered = self._cluster_prototypes(queryshot_embeddings, self._resolve_intent_cluster_device())
        self._set_intent_index(clustered)

    def _set_intent_index(self, clustered: _ClusteredPrototypes) -> None:
        docs = self._doc_embeddings = clustered.documents
        prototype_embeddings = clustered.embeddings
        prototype_mask = clustered.mask
        if self.retriever_cfg.intent_fusion_mode == "fixed_anchor":
            prototype_embeddings = anchor_intent_prototypes(
                documents=docs,
                prototypes=prototype_embeddings,
                prototype_mask=prototype_mask,
                alpha=self.retriever_cfg.alpha,
                epsilon=self._EPSILON,
            )

        mean_evidence = clustered.mean_evidence
        reliability = np.asarray(
            [self._evidence_reliability(int(count)) for count in clustered.evidence_counts],
            dtype=np.float32,
        )
        doc_weights = np.asarray(
            [self._dynamic_doc_weight(int(count)) for count in clustered.evidence_counts],
            dtype=np.float32,
        )
        self._prototype_index = _IntentPrototypeIndex(
            embeddings=prototype_embeddings,
            mask=prototype_mask,
            counts=prototype_mask.sum(axis=1),
            support=clustered.support,
            mean_evidence=mean_evidence,
            reliability=reliability,
            doc_weights=doc_weights,
            doc_mean=np.einsum(
                "nd,nd->n",
                docs,
                mean_evidence,
            ).astype(np.float32),
            doc_proto=np.einsum(
                "nd,nkd->nk",
                docs,
                prototype_embeddings,
            ).astype(np.float32),
            mean_proto=np.einsum(
                "nd,nkd->nk",
                mean_evidence,
                prototype_embeddings,
            ).astype(np.float32),
            mean_norm_sq=np.einsum(
                "nd,nd->n",
                mean_evidence,
                mean_evidence,
            ).astype(np.float32),
            proto_gram=np.einsum(
                "nkd,nld->nkl",
                prototype_embeddings,
                prototype_embeddings,
            ).astype(np.float32),
        )

    def _replace_prototype_embeddings(self, prototypes: np.ndarray) -> None:
        index = self._prototype_index
        if index is None:
            raise RuntimeError("Prototype index has not been built")
        prototypes = np.asarray(prototypes, dtype=np.float32)
        changes = {"embeddings": prototypes}
        if isinstance(index, _IntentPrototypeIndex):
            changes.update(
                doc_proto=np.einsum("nd,nkd->nk", self._doc_embeddings, prototypes).astype(np.float32),
                mean_proto=np.einsum("nd,nkd->nk", index.mean_evidence, prototypes).astype(np.float32),
                proto_gram=np.einsum("nkd,nld->nkl", prototypes, prototypes).astype(np.float32),
            )
        self._prototype_index = replace(index, **changes)

    def build_index(self, data: BaseDataset) -> None:
        self._prototype_index = None
        self._validate_config()
        self.encode_docs(data)

        queryshots = self._load_queryshots(data)
        if not queryshots:
            print("Warning: No query-shot data; using dense document index")
            return

        hit = sum(docid in queryshots for docid in self._docids)
        print(f"[QS-Intent] Shots coverage corpus: {hit}/{len(self._docids)} " f"({hit / len(self._docids) * 100:.1f}%)")
        queryshot_embeddings = self.encode_queryshots(data, queryshots)
        self._build_prototype_index(queryshot_embeddings)

    def batch_search(
        self,
        queries: list[str],
        top_k: int,
        show_progress: bool = True,
    ) -> list[SearchResult]:
        """按证据可靠度聚合原型，并与文档表示做精确归一化融合。"""
        index = self._prototype_index
        if index is None:
            return super().batch_search(
                queries,
                top_k,
                show_progress=show_progress,
            )

        if self.retriever_cfg.intent_fusion_mode == "fixed_anchor":
            return self._batch_search_prototypes(
                queries,
                top_k,
                show_progress=show_progress,
            )

        query_embeddings = self._encode_search_queries(
            queries,
            show_progress=show_progress,
        )
        num_docs, max_count, embedding_dim = index.embeddings.shape
        flat_prototypes = index.embeddings.reshape(-1, embedding_dim)
        log_priors = np.full(
            index.support.shape,
            -np.inf,
            dtype=np.float32,
        )
        valid_priors = index.mask & (index.support > 0)
        log_priors[valid_priors] = np.log(index.support[valid_priors])
        results: list[SearchResult] = []

        starts = range(
            0,
            len(query_embeddings),
            self.retriever_cfg.batch_size,
        )
        if show_progress:
            starts = tqdm(
                starts,
                desc=f"[{self.name}] Scoring",
            )

        for start in starts:
            query_batch = query_embeddings[start : start + self.retriever_cfg.batch_size]
            doc_scores = query_batch @ self._doc_embeddings.T
            mean_scores = query_batch @ index.mean_evidence.T
            prototype_scores = (query_batch @ flat_prototypes.T).reshape(
                len(query_batch),
                num_docs,
                max_count,
            )
            masked_prototype_scores = np.where(
                index.mask[None, :, :],
                prototype_scores,
                0.0,
            )

            logits = self.retriever_cfg.attention_temperature * prototype_scores + log_priors[None, :, :]
            logits -= np.max(logits, axis=2, keepdims=True)
            weights = np.where(
                index.mask[None, :, :],
                np.exp(logits),
                0.0,
            )
            weights /= np.sum(
                weights,
                axis=2,
                keepdims=True,
            )
            adaptive_scores = np.sum(
                weights * masked_prototype_scores,
                axis=2,
            )
            adaptive_doc = np.sum(
                weights * index.doc_proto[None, :, :],
                axis=2,
            )
            adaptive_mean = np.sum(
                weights * index.mean_proto[None, :, :],
                axis=2,
            )
            proto_norm_sq = np.einsum(
                "bnk,nkl,bnl->bn",
                weights,
                index.proto_gram,
                weights,
                optimize=True,
            )

            reliability = index.reliability[None, :]
            doc_weights = index.doc_weights[None, :]
            evidence_scores = (1 - reliability) * mean_scores + reliability * adaptive_scores
            evidence_norm_sq = (
                (1 - reliability) ** 2 * index.mean_norm_sq[None, :]
                + reliability**2 * proto_norm_sq
                + 2 * reliability * (1 - reliability) * adaptive_mean
            )
            doc_evidence = (1 - reliability) * index.doc_mean[None, :] + reliability * adaptive_doc
            fused_norm = np.sqrt(
                np.maximum(
                    doc_weights**2
                    + (1 - doc_weights) ** 2 * evidence_norm_sq
                    + 2 * doc_weights * (1 - doc_weights) * doc_evidence,
                    self._EPSILON,
                )
            )
            scores = (doc_weights * doc_scores + (1 - doc_weights) * evidence_scores) / fused_norm
            results.extend(self._top_k_from_scores(row, top_k) for row in scores)

        return results

    def _batch_search_prototypes(
        self,
        queries: list[str],
        top_k: int,
        show_progress: bool = True,
        rerank: Callable[[np.ndarray, np.ndarray, int], None] | None = None,
    ) -> list[SearchResult]:
        """使用 cluster support 聚合已锚定（可选图增强）的意图原型。"""
        index = self._prototype_index
        if index is None:
            return super().batch_search(
                queries,
                top_k,
                show_progress=show_progress,
            )

        query_embeddings = self._encode_search_queries(
            queries,
            show_progress=show_progress,
        )
        if len(query_embeddings) == 0:
            return []
        num_docs, max_count, embedding_dim = index.embeddings.shape
        flat_prototypes = index.embeddings.reshape(-1, embedding_dim)
        log_priors = np.full(
            index.support.shape,
            -np.inf,
            dtype=np.float32,
        )
        valid_priors = index.mask & (index.support > 0)
        log_priors[valid_priors] = np.log(index.support[valid_priors])
        padding = ~index.mask
        results: list[SearchResult] = []

        batch_size = self.retriever_cfg.batch_size
        temperature = self.retriever_cfg.attention_temperature
        capacity = min(batch_size, len(query_embeddings))
        similarity_dtype = np.result_type(query_embeddings, flat_prototypes)
        weight_dtype = np.result_type(similarity_dtype, temperature, log_priors.dtype)
        similarity_buffer = np.empty((capacity, num_docs, max_count), dtype=similarity_dtype)
        weight_buffer = np.empty(similarity_buffer.shape, dtype=weight_dtype)
        reduction_buffer = np.empty((capacity, num_docs, 1), dtype=weight_dtype)
        score_buffer = np.empty((capacity, num_docs), dtype=weight_dtype)

        starts = range(0, len(query_embeddings), batch_size)
        if show_progress:
            starts = tqdm(
                starts,
                desc=f"[{self.name}] Scoring",
            )

        for start in starts:
            query_batch = query_embeddings[start : start + batch_size]
            size = len(query_batch)
            similarities = similarity_buffer[:size]
            weights = weight_buffer[:size]
            reductions = reduction_buffer[:size]
            scores = score_buffer[:size]

            np.matmul(query_batch, flat_prototypes.T, out=similarities.reshape(size, num_docs * max_count))
            np.multiply(similarities, temperature, out=weights)
            np.add(weights, log_priors, out=weights)
            np.max(weights, axis=2, keepdims=True, out=reductions)
            np.subtract(weights, reductions, out=weights)
            np.exp(weights, out=weights)
            np.copyto(weights, 0, where=padding)
            np.sum(weights, axis=2, keepdims=True, out=reductions)
            valid_sums = reductions > self._EPSILON
            np.divide(weights, reductions, out=weights, where=valid_sums)
            np.copyto(weights, 0, where=~valid_sums)

            np.copyto(similarities, 0, where=padding)
            np.multiply(weights, similarities, out=weights)
            np.sum(weights, axis=2, out=scores)
            if rerank is not None:
                rerank(query_batch, scores, top_k)
            results.extend(self._top_k_from_scores(row, top_k) for row in scores)

        return results


if __name__ == "__main__":
    from tool_retrieval.config import EModel, exconfig
    from tool_retrieval.dataset import get_dataset
    from tool_retrieval.evaluator.experiment import Experiment

    dataset = get_dataset("toolbench.G1")

    retriever = QSIntentRetriever(
        model_name=EModel.BGE_BASE.value,
        qsrc="synth",
        alpha=0.7,
        max_intent_prototypes=1,
        attention_temperature=12.5,
    )

    Experiment(dataset, retriever).run()

    dataset = get_dataset("toolbench.G1")

    retriever = QSIntentRetriever(
        model_name=EModel.BGE_BASE.value,
        qsrc="sampled",
        max_shot=None,
        alpha=0.5,
        max_intent_prototypes=8,
        attention_temperature=12.5,
    )

    Experiment(dataset, retriever).run()
