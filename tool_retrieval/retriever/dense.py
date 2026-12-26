"""
稠密检索器 — 标准双塔语义检索

所有基于稠密检索的方法（SGC、TGR、Hybrid 等）继承此类
"""

import numpy as np
from tqdm import tqdm

from tool_retrieval.config import DenseConfig
from tool_retrieval.dataset import BaseDataset
from tool_retrieval.retriever.base import BaseRetriever, SearchResult
from tool_retrieval.utils.utils import hash_for_cache


class DenseRetriever(BaseRetriever):
    """稠密语义检索器 — 所有 Dense 类方法的基类"""

    name = "Dense"
    cfg_cls = DenseConfig

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.retriever_cfg: DenseConfig

        self._model = None
        self._docids: list[str] = []
        self._doc_embeddings: np.ndarray = None

    @property
    def method_name(self) -> str:
        return f"{self.name}({self.short_tag})"

    @property
    def settings(self):
        return self.config_tostr(self.retriever_cfg)

    @property
    def model_tag(self):
        model_tag = self.retriever_cfg.model_name.split("/")[-1]
        model_tag = model_tag.lower().replace("-", "_")
        return model_tag

    @property
    def short_tag(self):
        tag = self.model_tag
        tag = tag.split("_")[:2]
        return "_".join(tag)

    @staticmethod
    def _preprocess(text: str) -> str:
        """可配置文本预处理，如小写 + 空白归一化"""
        return text

    @property
    def encoder(self):
        if self._model is None:
            from tool_retrieval.utils.model_pool import get_encoder

            self._model = get_encoder(
                self.retriever_cfg.model_name,
                device=self.retriever_cfg.device,
                auto_gpu=self.retriever_cfg.auto_gpu,
            )

            model_max = self._model.get_max_seq_length()
            max_seqlen = self.retriever_cfg.max_seq_length

            if max_seqlen > model_max:
                print(f"[{self.model_tag}] max_seq_length {max_seqlen} > model limit {model_max}, clamped.")
                max_seqlen = model_max

            self._model.max_seq_length = max_seqlen

        return self._model

    def encode_texts(self, texts: list[str], show_progress=True, pooling_mode: str | None = None) -> np.ndarray:
        """编码文本 pooling_mode 为 None 时使用模型默认池化，否则临时切换
        支持: cls / mean / max / weightedmean / lasttoken / mean_sqrt_len_tokens
        """
        texts = [self._preprocess(t) for t in texts]

        # SentenceTransformer 的 Pooling 层
        pooling = self.encoder[1]  
        original = pooling.pooling_mode

        try:
            if pooling_mode is not None and pooling_mode != original:
                pooling.pooling_mode = pooling_mode

            return self.encoder.encode(
                texts,
                batch_size=self.retriever_cfg.batch_size,
                show_progress_bar=show_progress,
                normalize_embeddings=True,
            )
        finally:
            pooling.pooling_mode = original

    def encode_with_cache(
        self,
        collection,
        cache_keys: list[str],
        texts: list[str],
        data_name: str | None = None,
    ) -> np.ndarray:
        """缓存编码的核心逻辑：查缓存 → 编码缺失 → 写回 → 按原始顺序组装。

        Parameters
        ----------
        collection : ChromaDB collection
        cache_keys : 每条文本对应的缓存 key，与 texts 一一对应
        texts : 待编码的文本列表
        data_name : 可选，写入 metadata 用于按子集管理

        Returns
        -------
        np.ndarray : shape (len(texts), dim)，与 texts 顺序一致的嵌入矩阵
        """
        from tool_retrieval.utils.embedding_cache import get_embedding_cache

        cache = get_embedding_cache()
        cached = cache.batch_get(collection, cache_keys)

        hit_idx = [i for i, k in enumerate(cache_keys) if k in cached]
        miss_idx = [i for i, k in enumerate(cache_keys) if k not in cached]

        print(f"[Cache] hit={len(hit_idx)}, miss={len(miss_idx)}, total={len(cache_keys)}")

        miss_embs = None
        if miss_idx:
            miss_embs = self.encode_texts([texts[i] for i in miss_idx], show_progress=True)

            print(f"[Cache] Saving {len(miss_idx)} new embeddings...")
            cache.batch_put(
                collection,
                [cache_keys[i] for i in miss_idx],
                miss_embs,
                data_name=data_name,
            )

        # 按原始顺序组装
        dim = next(iter(cached.values())).shape[0] if hit_idx else miss_embs.shape[1]
        result = np.empty((len(texts), dim), dtype=np.float32)

        for i in hit_idx:
            result[i] = cached[cache_keys[i]]

        for j, i in enumerate(miss_idx):
            result[i] = miss_embs[j]

        return result

    def encode_docs(self, data: BaseDataset) -> None:
        """编码文档，支持向量数据库缓存（ChromaDB）"""
        self._docids = [d.docid for d in data.corpus.values()]
        doc_texts = [d.to_text() for d in data.corpus.values()]

        print(f"[{self.model_tag}] Encoding document texts...")

        if self.retriever_cfg.enable_cache:
            from tool_retrieval.utils.embedding_cache import get_embedding_cache

            cache = get_embedding_cache()
            collection = cache.get_collection(data.name, self.model_tag)
            cache_keys = [f"doc:{hash_for_cache(t)}" for t in doc_texts]
            self._doc_embeddings = self.encode_with_cache(collection, cache_keys, doc_texts, data.name)

        else:
            self._doc_embeddings = self.encode_texts(doc_texts)

    def build_index(self, data: BaseDataset) -> None:
        self.encode_docs(data)

    def _encode_search_queries(self, queries: list[str], show_progress: bool) -> np.ndarray:
        return self.encode_texts(queries, show_progress=show_progress)

    def batch_search(self, queries: list[str], top_k: int, show_progress: bool = True) -> list[SearchResult]:
        q_embs = self._encode_search_queries(queries, show_progress)
        all_scores = q_embs @ self._doc_embeddings.T
        results = []
        iterator = range(len(queries))

        if show_progress:
            iterator = tqdm(iterator, desc=f"[{self.name}] Scoring")

        for i in iterator:
            results.append(self._top_k_from_scores(all_scores[i], top_k))

        return results

    def _top_k_from_scores(self, scores: np.ndarray, top_k: int) -> SearchResult:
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

        return SearchResult(docids=docids, scores=s_list)


if __name__ == "__main__":
    from tool_retrieval.config import EModel
    from tool_retrieval.dataset import get_dataset
    from tool_retrieval.evaluator.experiment import Experiment

    dataset = get_dataset("toolbench.G1")
    retriever = DenseRetriever(model_name=EModel.BGE_BASE.value)
    Experiment(dataset, retriever).run()
