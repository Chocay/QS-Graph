"""
DenseDecomposeRetriever — Dense + 查询分解增强
"""

import json

import numpy as np
from tqdm import tqdm

from tool_retrieval.config import DecomposeConfig
from tool_retrieval.retriever.base import BatchSearchResult
from tool_retrieval.retriever.dense import DenseRetriever


def load_decomposed(path):
    """加载分解后的查询 JSONL"""
    result = {}
    with open(path) as f:
        for line in f:
            item = json.loads(line.strip())
            qid = str(item.get("query_id", item.get("id", "")))
            steps = item.get("steps", [])
            if steps:
                result[qid] = steps
    return result


class DenseDecomposeRetriever(DenseRetriever):
    """Dense + 查询分解增强检索器"""

    name = "Dense QueryDecompose"
    cfg_cls = DecomposeConfig

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.retriever_cfg: DecomposeConfig

        self._decomposed: dict[str, list[str]] = {}
        self._query_ids: list[str] = []

    @property
    def method_name(self) -> str:
        return self.name

    @property
    def settings(self):
        return self.config_tostr(self.retriever_cfg)

    def build_index(self, data):
        self.encode_docs(data)

        result = data.load_decomposed()
        if result:
            self._decomposed = result

        if self._decomposed:
            hit = sum(1 for q in data.test_queries if q.query_id in self._decomposed)
            print(f"Decomposed: {hit}/{len(data.test_queries)} matched")

    def _enhance(self, query, qid, orig_emb):
        """增强单个查询嵌入"""
        if qid not in self._decomposed or not self._decomposed[qid]:
            return orig_emb

        steps = self._decomposed[qid]
        step_embs = self.encode_texts([f"{query} [SEP] {s}" for s in steps], show_progress=False)
        sims = step_embs @ orig_emb
        weights = np.exp(sims * 10)
        weights = weights / weights.sum()
        agg = (weights[:, None] * step_embs).sum(axis=0)
        fused = self.retriever_cfg.orig_weight * orig_emb + (1 - self.retriever_cfg.orig_weight) * agg
        return fused / np.linalg.norm(fused)

    def batch_search(self, queries, top_k, show_progress=True):
        orig = self.encode_texts(queries)
        enhanced = orig.copy()

        iterator = tqdm(range(len(queries)), desc="Enhancing") if show_progress else range(len(queries))
        for i in iterator:
            qid = self._query_ids[i] if i < len(self._query_ids) else str(i)
            enhanced[i] = self._enhance(queries[i], qid, orig[i])

        scores = enhanced @ self._doc_embeddings.T
        return [self._top_k_from_scores(scores[i], top_k) for i in range(len(queries))]

    def retrieve(self, data, top_k, show_progress=True):
        self.build_index(data)

        self._query_ids = [q.query_id for q in data.test_queries]
        query_texts = [q.query_text for q in data.test_queries]

        top_k = top_k if top_k is not None else self.retriever_cfg.top_k
        results = self.batch_search(query_texts, top_k, show_progress)

        return BatchSearchResult(query_ids=self._query_ids, results=results)


if __name__ == "__main__":
    from tool_retrieval.dataset import get_dataset
    from tool_retrieval.evaluator.experiment import Experiment

    dataset = get_dataset()
    retriever = DenseDecomposeRetriever(
        model_name="BAAI/bge-base-en-v1.5",
        orig_weight=0.6,
    )
    Experiment(dataset, retriever).run()
