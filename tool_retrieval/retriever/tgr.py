"""
TGRRetriever — Dense + GCN 图平滑
"""

from collections import defaultdict

import numpy as np
from scipy import sparse

from tool_retrieval.config import EModel
from tool_retrieval.dataset import BaseDataset
from tool_retrieval.retriever.dense import DenseRetriever


def apply_gcn(embeddings: np.ndarray, docids: list, edges: list, d2c: dict):
    idx = {d: i for i, d in enumerate(docids)}
    cat_docids = defaultdict(list)
    for d, c in d2c.items():
        cat_docids[c].append(d)

    cat_edges = defaultdict(list)
    for src, rel, dst in edges:
        cat = d2c.get(src, "")
        if cat == d2c.get(dst, "") and cat:
            cat_edges[cat].append((src, dst))

    updated = embeddings.copy()
    for cat, cat_edge_list in cat_edges.items():
        cids = cat_docids.get(cat, [])
        if not cids:
            continue

        id2local = {d: i for i, d in enumerate(cids)}
        m = len(cids)
        rows, cols = [], []

        for src, dst in cat_edge_list:
            if src in id2local and dst in id2local:
                rows.append(id2local[dst])
                cols.append(id2local[src])

        if not rows:
            continue

        A = sparse.csr_matrix((np.ones(len(rows), np.float32), (rows, cols)), shape=(m, m))
        A_hat = A + sparse.eye(m, format="csr", dtype=np.float32)
        degrees = np.maximum(np.array(A_hat.sum(axis=1)).flatten(), 1e-10)
        D_inv_sqrt = sparse.diags(1.0 / np.sqrt(degrees), format="csr")
        A_norm = D_inv_sqrt @ A_hat @ D_inv_sqrt

        ci = [idx[d] for d in cids if d in idx]
        if not ci:
            continue

        smoothed = A_norm @ updated[ci]
        smoothed = smoothed / np.maximum(np.linalg.norm(smoothed, axis=1, keepdims=True), 1e-10)

        for i, j in enumerate(ci):
            updated[j] = smoothed[i]

    return updated


class TGRRetriever(DenseRetriever):
    """Graph + GCN 图平滑检索器"""

    name = "Graph+TGR"

    def __init__(self, **kwargs):
        super().__init__(**kwargs)

    @property
    def method_name(self) -> str:
        return self.name

    @property
    def settings(self) -> str:
        return ""

    def build_index(self, data):
        self.encode_docs(data)
        edges, d2c = self._load_graph(data)

        if not edges:
            print("Warning: No graph edges")
            return

        print("Applying GCN...")
        self._doc_embeddings = apply_gcn(self._doc_embeddings, self._docids, edges, d2c)

    def _load_graph(self, data: BaseDataset):
        edges = data.load_toolgraph()
        if not edges:
            return [], {}
        d2c = {d.docid: d.category for d in data.corpus.values()}
        return edges, d2c


if __name__ == "__main__":
    from tool_retrieval.config import EModel
    from tool_retrieval.dataset import get_dataset
    from tool_retrieval.evaluator.experiment import Experiment

    dataset = get_dataset("toolbench.G1")
    retriever = TGRRetriever(model_name=EModel.BGE_BASE.value)

    Experiment(dataset, retriever).run()
