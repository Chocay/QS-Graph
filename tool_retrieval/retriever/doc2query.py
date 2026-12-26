"""
QueryShotRetriever — Dense + Query-shot 增强
"""

import numpy as np

from tool_retrieval.config import EModel, QueryShotConfig
from tool_retrieval.dataset import BaseDataset
from tool_retrieval.retriever.dense import DenseRetriever
from tool_retrieval.utils.utils import hash_for_cache


def fuse_doc_qs(doc_embs: np.ndarray, docids, qs_embs, alpha=0.5):
    """融合文档嵌入和 query-shot 嵌入"""
    fused = doc_embs.copy()
    for i, did in enumerate(docids):
        if did in qs_embs:
            fused[i] = alpha * doc_embs[i] + (1 - alpha) * qs_embs[did]
            fused[i] /= np.linalg.norm(fused[i])
    return fused


class QueryShotRetriever(DenseRetriever):
    """Dense + Query-shot 增强检索器"""

    name = "Query-shot"
    cfg_cls = QueryShotConfig

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.retriever_cfg: QueryShotConfig

    @property
    def method_name(self) -> str:
        _qsrc = self.retriever_cfg.qsrc
        _shot = self.retriever_cfg.max_shot

        if _qsrc and _shot is None:
            tag = f"[{_qsrc}MX]"
        elif _qsrc and _shot > 0:
            tag = f"[{_qsrc}{_shot:02d}]"
        else:
            tag = "[none-qs]"

        return f"{self.name}{tag}"

    @property
    def settings(self):
        return self.config_tostr(self.retriever_cfg)

    def encode_queryshot(
        self,
        data: BaseDataset,
        qshot: dict[str, list[str]],
    ) -> dict[str, list[np.ndarray]]:
        """带缓存的 query-shot 编码，返回 {docid: [shot_emb, ...]}。

        去重后按 shot 文本哈希缓存，同一 shot 出现在不同 doc 下只编码一次。
        聚合（mean/svd/wght）在调用方完成，不缓存聚合结果。
        """
        # 展平去重
        seen: set[str] = set()
        unique_texts: list[str] = []
        unique_keys: list[str] = []

        for texts in qshot.values():
            for t in texts[: self.retriever_cfg.max_shot]:
                if t not in seen:
                    seen.add(t)
                    unique_texts.append(t)
                    unique_keys.append(f"qs:{hash_for_cache(t)}")

        if not unique_texts:
            return {}

        print(f"[{self.model_tag}] Encoding query-shot texts...")

        if self.retriever_cfg.enable_cache:
            from tool_retrieval.utils.embedding_cache import get_embedding_cache

            cache = get_embedding_cache()
            collection = cache.get_collection(data.name, self.model_tag)
            embs = self.encode_with_cache(collection, unique_keys, unique_texts, data.name)
        else:
            embs = self.encode_texts(unique_texts, pooling_mode=self.retriever_cfg.pooling_mode)

        # text → embedding 映射，按 doc 组装
        text_to_emb = dict(zip(unique_texts, embs))
        return {did: [text_to_emb[t] for t in texts[: self.retriever_cfg.max_shot]] for did, texts in qshot.items()}

    def _aggregate_queryshot(
        self,
        qs_per_doc: dict[str, list[np.ndarray]],
        mode: str,
    ) -> dict[str, np.ndarray]:
        """对每个 doc 的 shot 嵌入做聚合（mean/svd/wght），返回 {docid: aggregated_emb}。"""
        result: dict[str, np.ndarray] = {}

        if mode == "mean":
            for did, embs in qs_per_doc.items():
                mat = np.stack(embs)
                mean = mat.mean(axis=0)
                result[did] = mean / np.linalg.norm(mean)

        elif mode == "svd":
            from sklearn.decomposition import TruncatedSVD

            svd = TruncatedSVD(n_components=1, random_state=42)
            for did, embs in qs_per_doc.items():
                mat = np.stack(embs)
                if len(mat) == 1:
                    result[did] = mat[0]
                else:
                    try:
                        svd.fit(mat)
                        direction = svd.components_[0]
                        mean_emb = mat.mean(axis=0)
                        if np.dot(direction, mean_emb) < 0:
                            direction = -direction
                        result[did] = direction / np.linalg.norm(direction)
                    except Exception:
                        mean_emb = mat.mean(axis=0)
                        result[did] = mean_emb / np.linalg.norm(mean_emb)

        elif mode == "wght":
            # 构建 docid → 文档描述嵌入映射
            desc_map = {did: self._doc_embeddings[i] for i, did in enumerate(self._docids)}
            temperature = 10.0
            for did, embs in qs_per_doc.items():
                mat = np.stack(embs)
                if did in desc_map:
                    desc_emb = desc_map[did]
                    similarities = mat @ desc_emb
                    logits = similarities * temperature
                    logits = logits - np.max(logits)
                    weights = np.exp(logits) / np.sum(np.exp(logits))
                    weighted = np.sum(mat * weights[:, None], axis=0)
                else:
                    weighted = mat.mean(axis=0)
                result[did] = weighted / np.linalg.norm(weighted)

        else:
            raise ValueError(f"Unknown query-shot mode: {mode!r}, expected one of: text, mean, svd, wght")

        return result

    def build_index(self, data: BaseDataset) -> None:
        self.encode_docs(data)

        qshot = self._load_queryshot(data)
        if not qshot:
            self.retriever_cfg.qsrc = ""
            print("Warning: No query-shot data")
            return

        hit = sum(1 for d in data.corpus.values() if d.docid in qshot)
        print(f"[Queryshot] Shots coverage corpus: {hit}/{len(data.corpus)} " f"({hit / len(data.corpus) * 100:.1f}%)")

        mode = self.retriever_cfg.mode
        if mode == "text":
            augmented = [
                f"{doc.to_text()} Example queries: {' | '.join(qshot.get(doc.docid, [])[:self.retriever_cfg.max_shot])}"
                for doc in data.corpus.values()
            ]
            self._doc_embeddings = self.encode_texts(augmented)
        else:
            qs_per_doc = self.encode_queryshot(data, qshot)
            qs_embs = self._aggregate_queryshot(qs_per_doc, mode)
            self._doc_embeddings = fuse_doc_qs(self._doc_embeddings, self._docids, qs_embs, self.retriever_cfg.doc_alpha)

    def _load_queryshot(self, data: BaseDataset):
        qshot = data.load_queryshot(self.retriever_cfg.qsrc)
        if not qshot:
            return {}

        # 按 corpus docid 过滤，避免编码无关文本
        corpus_ids = set(data.corpus.keys())
        qshot = {did: texts for did, texts in qshot.items() if did in corpus_ids}

        # 限制每个工具最多 max_shot 条 query
        max_shot = self.retriever_cfg.max_shot
        if max_shot is not None and max_shot >= 0:
            qshot = {did: texts[:max_shot] for did, texts in qshot.items()}

        if qshot:
            print(
                f'[QueryShot] Loaded {len(qshot)} docs from data.load_queryshot("{self.retriever_cfg.qsrc}"), '
                + f"aggregate mode is {self.retriever_cfg.mode}, max_shot={max_shot}"
            )

        return qshot


if __name__ == "__main__":
    from tool_retrieval.config import EModel, exconfig
    from tool_retrieval.dataset import get_dataset
    from tool_retrieval.evaluator.experiment import Experiment

    # 实验一
    dataset = get_dataset("toolbench.G1")

    retriever = QueryShotRetriever(
        model_name=EModel.BGE_BASE.value,
        qsrc="synth",
        mode="mean",
        doc_alpha=0.7,
        max_shot=None,
    )
    Experiment(dataset, retriever).run()

    # 实验二
    dataset = get_dataset("toolbench.G1")

    retriever = QueryShotRetriever(
        model_name=EModel.BGE_BASE.value,
        qsrc="sampled",
        mode="mean",
        doc_alpha=0.3,
        max_shot=None,
    )
    Experiment(dataset, retriever).run()
