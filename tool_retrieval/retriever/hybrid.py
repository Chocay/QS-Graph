"""
混合检索器 — BM25 + Dense 融合
"""

from tqdm import tqdm

from tool_retrieval.config import HybridConfig
from tool_retrieval.dataset import BaseDataset
from tool_retrieval.retriever.base import SearchResult
from tool_retrieval.retriever.dense import DenseRetriever
from tool_retrieval.retriever.sparse import BM25Retriever, tokenize


def _minmax(scores: dict):
    if not scores:
        return scores
    vals = list(scores.values())
    lo, hi = min(vals), max(vals)
    rng = hi - lo if hi > lo else 1.0
    return {k: (v - lo) / rng for k, v in scores.items()}


def _rank_norm(scores: dict, n: int):
    sorted_items = sorted(scores.items(), key=lambda x: x[1], reverse=True)
    return {d: (n - r) / n for r, (d, _) in enumerate(sorted_items, 1)}


class HybridRetriever(DenseRetriever):
    """混合检索器 — BM25 + Dense"""

    name = "Hybrid"
    cfg_cls = HybridConfig

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.retriever_cfg: HybridConfig

        self._bm25 = BM25Retriever(k1=self.retriever_cfg.bm25_k1, b=self.retriever_cfg.bm25_b)

    @property
    def method_name(self) -> str:
        return f"{self.name}(α={self.retriever_cfg.alpha})"

    @property
    def settings(self):
        return self.config_tostr(self.retriever_cfg)

    def build_index(self, data: BaseDataset):
        self._bm25.build_index(data)
        self.encode_docs(data)

    def batch_search(self, queries, top_k, show_progress=True):
        q_embs = self.encode_texts(queries, show_progress=show_progress)
        all_dense = q_embs @ self._doc_embeddings.T

        results = []
        iterator = tqdm(range(len(queries)), desc=f"[{self.name}]") if show_progress else range(len(queries))

        for i in iterator:
            bm25_raw = self._bm25._engine.get_scores(tokenize(queries[i]))
            bm25_scores = {self._docids[j]: float(bm25_raw[j]) for j in range(len(bm25_raw)) if bm25_raw[j] > 0}
            dense_scores = {self._docids[j]: float(all_dense[i][j]) for j in range(len(all_dense[i])) if all_dense[i][j] > 0}

            fused = self._fuse(bm25_scores, dense_scores)
            sorted_items = sorted(fused.items(), key=lambda x: -x[1])[:top_k]
            results.append(
                SearchResult(
                    docids=[d for d, _ in sorted_items],
                    scores=[s for _, s in sorted_items],
                )
            )

        return results

    def _fuse(self, bm25: dict, dense: dict):
        all_ids = set(bm25) | set(dense)

        if self.retriever_cfg.fusion_strategy == "rrf":
            bm25_ranked = {d: r for r, (d, _) in enumerate(sorted(bm25.items(), key=lambda x: -x[1]), 1)}
            dense_ranked = {d: r for r, (d, _) in enumerate(sorted(dense.items(), key=lambda x: -x[1]), 1)}
            return {d: 1 / (60 + bm25_ranked.get(d, 1000)) + 1 / (60 + dense_ranked.get(d, 1000)) for d in all_ids}

        if self.retriever_cfg.fusion_strategy == "rank":
            bn = _rank_norm(bm25, len(self._docids))
            dn = _rank_norm(dense, len(self._docids))
            return {d: self.retriever_cfg.alpha * bn.get(d, 0) + (1 - self.retriever_cfg.alpha) * dn.get(d, 0) for d in all_ids}

        # score_minmax (default)
        bn = _minmax(bm25)
        dn = _minmax(dense)
        return {d: self.retriever_cfg.alpha * bn.get(d, 0) + (1 - self.retriever_cfg.alpha) * dn.get(d, 0) for d in all_ids}


if __name__ == "__main__":
    from tool_retrieval.dataset import get_dataset
    from tool_retrieval.evaluator.experiment import Experiment

    dataset = get_dataset("toolbench.G1")
    retriever = HybridRetriever(alpha=0.5, fusion_strategy="score_minmax")

    Experiment(dataset, retriever).run()
