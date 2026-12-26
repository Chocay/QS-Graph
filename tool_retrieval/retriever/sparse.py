"""
稀疏检索器 — BM25, TF-IDF
"""

import re

import numpy as np
from tqdm import tqdm

from tool_retrieval.config import BM25Config, exconfig
from tool_retrieval.retriever.base import BaseRetriever, BaseRetrieverConfig, SearchResult

_TOKEN_PATTERN = re.compile(r"\b\w+\b")


def tokenize(text: str) -> list[str]:
    """词边界分词"""
    return _TOKEN_PATTERN.findall(text.lower())


class _BM25Engine:
    """BM25 检索引擎（numpy 向量化实现）"""

    def __init__(self, k1=None, b=None, epsilon=0.25):
        cfg = exconfig.retriever_cfg
        self.k1 = k1 if k1 is not None else cfg.k1
        self.b = b if b is not None else cfg.b

        self.epsilon = epsilon
        self.docids: list[str] = []
        self.doc_len: np.ndarray = np.array([])
        self.avgdl: float = 0.0

        self.N: int = 0
        self.inv_index: dict[str, dict[int, int]] = {}
        self.idf: dict[str, float] = {}

    def build_index(self, docids, texts):
        """构建 BM25 倒排索引"""
        self.docids = docids
        self.N = len(docids)
        doc_lens = []
        inv_index: dict[str, dict[int, int]] = {}

        for i, text in enumerate(tqdm(texts, desc="BM25: tokenizing")):
            tokens = tokenize(text)
            doc_lens.append(len(tokens))

            tf_map = {}
            for t in tokens:
                tf_map[t] = tf_map.get(t, 0) + 1

            for t, tf in tf_map.items():
                inv_index.setdefault(t, {})[i] = tf

        self.doc_len = np.array(doc_lens, dtype=np.float64)
        self.avgdl = float(self.doc_len.mean())
        self.inv_index = inv_index

        # 预计算 IDF
        idf_sum = 0.0
        negative_idfs = []
        for term, posting in inv_index.items():
            n_t = len(posting)
            idf = np.log(self.N - n_t + 0.5) - np.log(n_t + 0.5)
            self.idf[term] = idf
            idf_sum += idf
            if idf < 0:
                negative_idfs.append(term)

        avg_idf = idf_sum / len(self.idf) if self.idf else 0.0
        eps = self.epsilon * avg_idf
        for term in negative_idfs:
            self.idf[term] = eps

        print(f"BM25 index: {self.N} docs, {len(inv_index)} terms")

    def get_scores(self, query_tokens):
        """计算查询对所有文档的 BM25 得分"""
        scores = np.zeros(self.N, dtype=np.float64)
        k1, b = self.k1, self.b

        for t in query_tokens:
            idf = self.idf.get(t)
            if idf is None:
                continue

            posting = self.inv_index[t]
            indices = np.fromiter(posting.keys(), dtype=np.intp)
            tfs = np.fromiter(posting.values(), dtype=np.float64)

            tf_norm = (tfs * (k1 + 1)) / (tfs + k1 * (1 - b + b * self.doc_len[indices] / self.avgdl))
            scores[indices] += idf * tf_norm

        return scores

    def search(self, query, top_k):
        """单条检索，返回 (docid, score) 列表"""
        scores = self.get_scores(tokenize(query))

        if len(scores) > top_k:
            top_indices = np.argpartition(scores, -top_k)[-top_k:]
        else:
            top_indices = np.arange(len(scores))

        top_indices = top_indices[np.argsort(scores[top_indices])[::-1]]
        return [(self.docids[i], float(scores[i])) for i in top_indices if scores[i] > 0]


class BM25Retriever(BaseRetriever):
    """BM25 稀疏检索器"""

    name = "BM25"
    cfg_cls = BM25Config

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.retriever_cfg: BM25Config
        self._engine = _BM25Engine(k1=self.retriever_cfg.k1, b=self.retriever_cfg.b)

    @property
    def method_name(self) -> str:
        return self.name

    @property
    def settings(self):
        return f"k1={self._engine.k1} b={self._engine.b}"

    def build_index(self, data):
        docids = [d.docid for d in data.corpus.values()]
        doc_texts = [d.to_text() for d in data.corpus.values()]
        self._engine.build_index(docids, doc_texts)

    def batch_search(self, queries, top_k, show_progress=True):
        iterator = tqdm(queries, desc=f"[{self.name}] searching") if show_progress else queries
        results = [self._engine.search(q, top_k) for q in iterator]
        return [
            SearchResult(docids=[d for d, _ in r], scores=[s for _, s in r])
            for r in results
        ]


class TFIDFRetriever(BaseRetriever):
    """TF-IDF 稀疏检索器"""

    name = "TF-IDF"
    cfg_cls = BaseRetrieverConfig

    def __init__(self, **kwargs):
        super().__init__(**kwargs)

        self._vectorizer = None
        self._doc_matrix = None
        self._docids: list[str] = []

    def build_index(self, data):
        from sklearn.feature_extraction.text import TfidfVectorizer

        print("Building TF-IDF index...")
        self._docids = [d.docid for d in data.corpus.values()]
        doc_texts = [d.to_text() for d in data.corpus.values()]
        self._vectorizer = TfidfVectorizer(
            lowercase=True,
            token_pattern=r"\b\w+\b",
            max_features=50000,
        )
        self._doc_matrix = self._vectorizer.fit_transform(doc_texts)
        print(f"TF-IDF index: {self._doc_matrix.shape[0]} docs, " f"{self._doc_matrix.shape[1]} features")

    def batch_search(self, queries, top_k, show_progress=True):
        query_vecs = self._vectorizer.transform(queries)
        all_scores = (self._doc_matrix @ query_vecs.T).T.toarray()

        results = []
        iterator = tqdm(range(len(queries)), desc=f"[{self.name}] searching") if show_progress else range(len(queries))

        for i in iterator:
            scores = all_scores[i]
            if len(scores) > top_k:
                top_idx = np.argpartition(scores, -top_k)[-top_k:]
            else:
                top_idx = np.arange(len(scores))
            top_idx = top_idx[np.argsort(scores[top_idx])[::-1]]

            docids, s_list = [], []
            for idx in top_idx:
                if scores[idx] > 0:
                    docids.append(self._docids[idx])
                    s_list.append(float(scores[idx]))
            results.append(SearchResult(docids=docids, scores=s_list))

        return results


if __name__ == "__main__":
    from tool_retrieval.dataset import get_dataset
    from tool_retrieval.evaluator.experiment import Experiment

    dataset = get_dataset()
    retriever = BM25Retriever(k1=1.5, b=0.75)

    Experiment(dataset, retriever).run()

    retriever = TFIDFRetriever()
    Experiment(dataset, retriever).run()

