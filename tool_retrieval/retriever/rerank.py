"""
RerankRetriever — Dense 粗排 + Cross-Encoder 精排
"""

from tool_retrieval.config import RerankConfig
from tool_retrieval.retriever.base import SearchResult
from tool_retrieval.retriever.dense import DenseRetriever


class RerankRetriever(DenseRetriever):
    """Dense + Cross-Encoder 重排序检索器"""

    name = "Dense+Rerank"
    cfg_cls = RerankConfig

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.retriever_cfg: RerankConfig

        self._reranker = None
        self._docid_to_text = {}

    @property
    def method_name(self) -> str:
        return f"{self.name}(reranker={self.retriever_cfg.reranker_name})"

    @property
    def settings(self):
        return self.config_tostr(self.retriever_cfg)

    @property
    def reranker(self):
        if self._reranker is None:
            print(f"Loading cross-encoder: {self.retriever_cfg.reranker_name}")
            from sentence_transformers import CrossEncoder

            self._reranker = CrossEncoder(self.retriever_cfg.reranker_name, device=self.retriever_cfg.device, max_length=512)
        return self._reranker

    def build_index(self, data):
        self._docid_to_text = {d.docid: d.to_text() for d in data.corpus.values()}
        self.encode_docs(data)

    def batch_search(self, queries, top_k, show_progress=True):
        recall = super().batch_search(queries, self.retriever_cfg.recall_k, show_progress)

        all_pairs = []
        counts = []

        for i, r in enumerate(recall):
            counts.append(len(r.docids))
            for d in r.docids:
                all_pairs.append((queries[i], self._docid_to_text.get(d, "")))

        print(f"Stage 2: Cross-encoder scoring {len(all_pairs)} pairs...")
        all_scores = self.reranker.predict(all_pairs, batch_size=64, show_progress_bar=show_progress)

        results = []
        offset = 0
        for i, r in enumerate(recall):
            n = counts[i]
            sc = all_scores[offset : offset + n]
            offset += n

            scored = sorted(
                zip(r.docids, sc.tolist()),
                key=lambda x: x[1],
                reverse=True,
            )[:top_k]

            results.append(
                SearchResult(
                    docids=[d for d, _ in scored],
                    scores=[s for _, s in scored],
                )
            )

        return results


if __name__ == "__main__":
    from tool_retrieval.dataset import get_dataset
    from tool_retrieval.evaluator.experiment import Experiment

    dataset = get_dataset("toolbench.G1")
    retriever = RerankRetriever(
        model_name="BAAI/bge-base-en-v1.5",
        reranker_name="BAAI/bge-reranker-base",
        recall_k=50,
    )
    Experiment(dataset, retriever).run()
