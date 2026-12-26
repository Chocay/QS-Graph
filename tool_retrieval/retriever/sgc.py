"""
SGCRetriever — Dense + QueryShot + SGC 图平滑
"""

import numpy as np
from scipy import sparse

from tool_retrieval.config import SGCConfig
from tool_retrieval.retriever.doc2query import QueryShotRetriever


def build_normalized_adj(edges, node_ids):
    id2local = {d: i for i, d in enumerate(node_ids)}
    n = len(node_ids)
    rows, cols = [], []

    for src, rel, dst in edges:
        if src in id2local and dst in id2local:
            rows.append(id2local[dst])
            cols.append(id2local[src])
            rows.append(id2local[src])
            cols.append(id2local[dst])

    if not rows:
        return sparse.csr_matrix((n, n), dtype=np.float32)

    A = sparse.csr_matrix((np.ones(len(rows), np.float32), (rows, cols)), shape=(n, n))
    degrees = np.maximum(np.array(A.sum(axis=1)).flatten(), 1e-10)
    D_inv_sqrt = sparse.diags(1.0 / np.sqrt(degrees), format="csr")

    return D_inv_sqrt @ A @ D_inv_sqrt


def apply_sgc(embeddings: np.ndarray, docids: list, edges: list, beta=0.5, num_layers=1):
    """全局 SGC 图平滑"""
    A = build_normalized_adj(edges, docids)

    updated = embeddings.copy()
    for _ in range(num_layers):
        updated = updated + beta * (A @ updated)

    norms = np.linalg.norm(updated, axis=1, keepdims=True)
    return updated / np.maximum(norms, 1e-10)


class SGCRetriever(QueryShotRetriever):
    """Graph + SGC 图平滑检索器"""

    name = "Graph+SGC"
    cfg_cls = SGCConfig

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.retriever_cfg: SGCConfig

    @property
    def settings(self):
        return self.config_tostr(self.retriever_cfg)

    def build_index(self, data):
        # 复用 QueryShotRetriever 的 encode_docs + QS 融合
        super().build_index(data)

        # SGC 全局图平滑
        edges = data.load_toolgraph()

        if not edges:
            print("Warning: No graph edges")
            return

        print(f"Applying SGC (beta={self.retriever_cfg.beta}, layers={self.retriever_cfg.num_layers}, global graph)...")
        self._doc_embeddings = apply_sgc(
            self._doc_embeddings,
            self._docids,
            edges,
            self.retriever_cfg.beta,
            self.retriever_cfg.num_layers,
        )


if __name__ == "__main__":
    from tool_retrieval.dataset import get_dataset
    from tool_retrieval.config import EModel
    from tool_retrieval.evaluator.experiment import Experiment

    dataset = get_dataset("toolbench.G1")

    # SGC (无 QS)
    # retriever = SGCRetriever(beta=0.5, num_layers=1)
    # Experiment(dataset, retriever).run()

    # SGC + QueryShot
    retriever = SGCRetriever(
        model_name=EModel.BGE_BASE.value,
        qsrc="synth",
        mode="mean",
        doc_alpha=0.5,
        beta=0.8,
        num_layers=1,
    )
    Experiment(dataset, retriever).run()

    # SGC + QueryShot
    retriever = SGCRetriever(
        model_name=EModel.BGE_BASE.value,
        qsrc="sampled",
        mode="mean",
        doc_alpha=0.3,
        beta=0.1,
        num_layers=1,
    )
    Experiment(dataset, retriever).run()
